#include "MoshCUDA.h"
#include "NvEnc.h"
#include "NvDec.h"

#include <cuda.h>
#include <cuda_runtime.h>
#include <cstdio>
#include <cstring>
#include <vector>
#include <algorithm>

using namespace mosh;

static const int W = 2160, H = 2160;
static int failures = 0;

static void check(bool ok, const char* what)
{
    printf("  %-4s %s\n", ok ? "PASS" : "FAIL", what);
    if (!ok) ++failures;
}

int main()
{
    cuInit(0);
    CUdevice dev; cuDeviceGet(&dev, 0);
    CUcontext ctx = nullptr;
    cuDevicePrimaryCtxRetain(&ctx, dev);
    cuCtxSetCurrent(ctx);

    // A distinct colour in each quadrant, so a corner crop is obvious rather than subtle.
    std::vector<uchar4> in((size_t)W * H);
    for (int y = 0; y < H; ++y)
        for (int x = 0; x < W; ++x)
        {
            const int q = (x < W / 2 ? 0 : 1) + (y < H / 2 ? 0 : 2);
            uchar4 c;
            switch (q)
            {
                case 0: c = make_uchar4(230, 30, 30, 255); break;
                case 1: c = make_uchar4(30, 230, 30, 255); break;
                case 2: c = make_uchar4(30, 30, 230, 255); break;
                default: c = make_uchar4(230, 230, 30, 255); break;
            }
            in[(size_t)y * W + x] = c;
        }

    cudaChannelFormatDesc cd = cudaCreateChannelDesc<uchar4>();
    cudaArray_t aIn, aOut;
    cudaMallocArray(&aIn, &cd, W, H, cudaArraySurfaceLoadStore);
    cudaMallocArray(&aOut, &cd, W, H, cudaArraySurfaceLoadStore);
    cudaMemcpy2DToArray(aIn, 0, 0, in.data(), W * 4, W * 4, H, cudaMemcpyHostToDevice);
    cudaResourceDesc rd; memset(&rd, 0, sizeof(rd)); rd.resType = cudaResourceTypeArray;
    cudaSurfaceObject_t sIn = 0, sOut = 0;
    rd.res.array.array = aIn;  cudaCreateSurfaceObject(&sIn, &rd);
    rd.res.array.array = aOut; cudaCreateSurfaceObject(&sOut, &rd);
    cudaMemset2D(nullptr, 0, 0, 0, 0);

    pixio::Format fmt;
    fmt.prec = pixio::Prec::U8; fmt.sem = pixio::Sem::RGBA; fmt.nch = 4; fmt.bytes = 4;

    const int shift = 2;
    const int encW = (W >> shift) & ~1, encH = (H >> shift) & ~1;
    printf("Encode scale, input %dx%d, Quarter -> encode %dx%d\n\n", W, H, encW, encH);

    EncoderConfig cfg;
    cfg.width = encW; cfg.height = encH; cfg.qp = 12; cfg.cabac = true;
    NvEnc enc; NvDec dec;
    const char* err = nullptr;
    if (!enc.open(ctx, cfg, &err)) { printf("  encoder: %s\n", err); return 1; }
    if (!dec.open(ctx, encW, encH, &err)) { printf("  decoder: %s\n", err); return 1; }

    std::vector<uint8_t> header, bits;
    enc.sequenceHeader(header, &err);
    dec.submit(header.data(), header.size(), &err);

    for (int f = 0; f < 3; ++f)
    {
        mosh::rgbaToNV12(sIn, W, H, enc.inputBuffer(), enc.inputPitch(), encW, encH,
                         fmt, 0, &err);
        cudaStreamSynchronize(0);
        if (!enc.encode(false, bits, &err)) { printf("  encode: %s\n", err); return 1; }
        dec.submit(bits.data(), bits.size(), &err);
        cudaStreamSynchronize(0);
    }
    check(dec.frame() != nullptr, "a frame decodes at quarter scale");
    if (!dec.frame()) return 1;

    mosh::nv12ToRGBA(dec.frame(), dec.framePitch(), encW, encH, sOut, W, H, 0, 1.0f, fmt, 0, &err);
    cudaStreamSynchronize(0);

    std::vector<uchar4> out((size_t)W * H);
    cudaMemcpy2DFromArray(out.data(), W * 4, aOut, 0, 0, W * 4, H, cudaMemcpyDeviceToHost);

    size_t written = 0, opaque = 0;
    double sum = 0.0;
    for (size_t i = 0; i < out.size(); ++i)
    {
        if (out[i].x || out[i].y || out[i].z) ++written;
        if (out[i].w == 255) ++opaque;
        sum += abs((int)out[i].x - (int)in[i].x) + abs((int)out[i].y - (int)in[i].y)
             + abs((int)out[i].z - (int)in[i].z);
    }
    printf("       non-black %zu of %zu, opaque %zu, mean abs error %.2f\n",
           written, out.size(), opaque, sum / (out.size() * 3.0));
    check(written == out.size(), "the whole output texture is written, not just a corner");
    check(opaque == out.size(), "alpha is opaque everywhere");

    struct Probe { const char* name; int x, y; };
    const Probe probes[] = {
        { "top left    ", W / 4,     H / 4     },
        { "top right   ", 3 * W / 4, H / 4     },
        { "bottom left ", W / 4,     3 * H / 4 },
        { "bottom right", 3 * W / 4, 3 * H / 4 },
    };
    bool quadrantsOk = true;
    for (const Probe& pr : probes)
    {
        const uchar4 a = in[(size_t)pr.y * W + pr.x];
        const uchar4 b = out[(size_t)pr.y * W + pr.x];
        const int d = abs((int)a.x - (int)b.x) + abs((int)a.y - (int)b.y)
                    + abs((int)a.z - (int)b.z);
        printf("       %s expected %3d,%3d,%3d got %3d,%3d,%3d\n",
               pr.name, a.x, a.y, a.z, b.x, b.y, b.z);
        if (d > 30) quadrantsOk = false;
    }
    check(quadrantsOk, "every quadrant keeps its own colour: the frame was scaled, not cropped");

    printf("\n%s (%d failure%s)\n", failures ? "SCALE IS BROKEN" : "SCALE SOUND",
           failures, failures == 1 ? "" : "s");
    return failures ? 1 : 0;
}
