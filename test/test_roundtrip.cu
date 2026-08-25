#include "MoshCUDA.h"
#include "NvEnc.h"
#include "NvDec.h"
#include "NalRing.h"

#include <cuda.h>
#include <cuda_runtime.h>
#include <cstdio>
#include <cstring>
#include <vector>
#include <chrono>
#include <algorithm>

using namespace mosh;

static const int W = 1280, H = 720;
static int failures = 0;

static void check(bool ok, const char* what)
{
    printf("  %-4s %s\n", ok ? "PASS" : "FAIL", what);
    if (!ok) ++failures;
}

struct Img
{
    cudaArray_t arr = nullptr;
    cudaSurfaceObject_t s = 0;
    void make()
    {
        cudaChannelFormatDesc cd = cudaCreateChannelDesc<uchar4>();
        cudaMallocArray(&arr, &cd, W, H, cudaArraySurfaceLoadStore);
        cudaResourceDesc rd; memset(&rd, 0, sizeof(rd));
        rd.resType = cudaResourceTypeArray; rd.res.array.array = arr;
        cudaCreateSurfaceObject(&s, &rd);
    }
};

int main()
{
    cuInit(0);
    CUdevice dev; cuDeviceGet(&dev, 0);
    CUcontext ctx = nullptr;
    cuDevicePrimaryCtxRetain(&ctx, dev);
    cuCtxSetCurrent(ctx);

    std::vector<uchar4> in((size_t)W * H);
    for (int y = 0; y < H; ++y)
        for (int x = 0; x < W; ++x)
        {
            const int block = ((x / 64) + (y / 64)) & 1;
            in[(size_t)y * W + x] = make_uchar4(
                (unsigned char)(x * 255 / (W - 1)),
                (unsigned char)(y * 255 / (H - 1)),
                (unsigned char)(block ? 220 : 40),
                255);
        }

    Img src, dst; src.make(); dst.make();
    cudaMemcpy2DToArray(src.arr, 0, 0, in.data(), W * 4, W * 4, H, cudaMemcpyHostToDevice);

    pixio::Format fmt;
    fmt.prec = pixio::Prec::U8; fmt.sem = pixio::Sem::RGBA; fmt.nch = 4; fmt.bytes = 4;

    printf("Encode / decode round trip, %dx%d RGBA8\n\n", W, H);

    EncoderConfig cfg;
    cfg.width = W; cfg.height = H; cfg.qp = 10; cfg.cabac = true;
    NvEnc enc;
    const char* err = nullptr;
    const bool opened = enc.open(ctx, cfg, &err);
    if (!opened) printf("       %s\n", err ? err : "(no message)");
    check(opened, "NVENC session opens with CONSTQP, IPPP, infinite GOP");
    if (!opened) return 1;

    printf("       caps: meOnly %d, cabac %d, max %dx%d\n",
           enc.caps().meOnly, enc.caps().cabac, enc.caps().widthMax, enc.caps().heightMax);

    std::vector<uint8_t> header;
    check(enc.sequenceHeader(header, &err) && !header.empty(),
          "SPS/PPS comes back from nvEncGetSequenceParams");
    {
        std::vector<Nal> hn;
        splitAnnexB(header.data(), header.size(), 0, 0, hn);
        bool sps = false, pps = false;
        for (const Nal& n : hn)
        {
            if (n.kind == NalKind::SPS) sps = true;
            if (n.kind == NalKind::PPS) pps = true;
        }
        printf("       header is %zu bytes in %zu NALs\n", header.size(), hn.size());
        check(sps && pps, "the header holds both an SPS and a PPS");
    }

    NvDec dec;
    const bool decOpen = dec.open(ctx, W, H, &err);
    if (!decOpen) printf("       %s\n", err ? err : "(no message)");
    check(decOpen, "NVDEC parser opens");
    if (!decOpen) return 1;

    NalRing ring;
    ring.setCapacity(60);

    const int frames = 30;
    double encMs = 0.0, decMs = 0.0;
    int idrCount = 0, pCount = 0;
    size_t idrBytes = 0, pBytes = 0;
    using Clk = std::chrono::steady_clock;

    dec.submit(header.data(), header.size(), &err);

    for (int f = 0; f < frames; ++f)
    {
        mosh::rgbaToNV12(src.s, W, H, enc.inputBuffer(), enc.inputPitch(), W, H, fmt, 0, &err);
        cudaStreamSynchronize(0);

        std::vector<uint8_t> bits;
        const auto t0 = Clk::now();
        const bool ok = enc.encode(false, bits, &err);
        const auto t1 = Clk::now();
        if (!ok) { printf("       encode %d: %s\n", f, err ? err : "?"); break; }
        encMs += std::chrono::duration<double, std::milli>(t1 - t0).count();

        std::vector<Nal> nals;
        splitAnnexB(bits.data(), bits.size(), 0, f, nals);
        for (const Nal& n : nals)
        {
            if (n.kind == NalKind::IDR)    { ++idrCount; idrBytes += n.size(); }
            if (n.kind == NalKind::NonIDR) { ++pCount;   pBytes   += n.size(); }
        }
        ring.push(std::move(nals));

        const auto t2 = Clk::now();
        dec.submit(bits.data(), bits.size(), &err);
        cudaStreamSynchronize(0);
        const auto t3 = Clk::now();
        decMs += std::chrono::duration<double, std::milli>(t3 - t2).count();
    }

    printf("       %d IDR (avg %zu bytes), %d P (avg %zu bytes)\n",
           idrCount, idrCount ? idrBytes / idrCount : 0,
           pCount, pCount ? pBytes / pCount : 0);
    check(idrCount == 1, "exactly one IDR: the GOP really is infinite");
    check(pCount == frames - 1, "every other frame is a P-frame");
    check(pCount > 0 && idrCount > 0 && (pBytes / (size_t)pCount) < (idrBytes / (size_t)idrCount),
          "P-frames are smaller than the IDR");

    printf("       ring: %zu frames, %zu bytes\n", ring.frameCount(), ring.byteCount());
    check(ring.frameCount() == (size_t)frames, "every frame landed in the ring buffer");

    printf("       decoded %lld frames, %lld errors\n",
           (long long)dec.framesDecoded(), (long long)dec.errorCount());
    check(dec.framesDecoded() >= frames - 1, "NVDEC produced a frame for nearly every packet");
    check(dec.errorCount() == 0, "no decode errors on a clean stream");
    check(dec.frame() != nullptr, "a decoded NV12 frame is available");

    if (dec.frame())
    {
        mosh::nv12ToRGBA(dec.frame(), dec.framePitch(), W, H, dst.s, W, H, 0, 1.0f, fmt, 0, &err);
        cudaStreamSynchronize(0);

        std::vector<uchar4> out((size_t)W * H);
        cudaMemcpy2DFromArray(out.data(), W * 4, dst.arr, 0, 0, W * 4, H, cudaMemcpyDeviceToHost);

        double sum = 0.0; int worst = 0; size_t opaque = 0;
        for (size_t i = 0; i < out.size(); ++i)
        {
            const int dr = abs((int)out[i].x - (int)in[i].x);
            const int dg = abs((int)out[i].y - (int)in[i].y);
            const int db = abs((int)out[i].z - (int)in[i].z);
            sum += dr + dg + db;
            worst = std::max(worst, std::max(dr, std::max(dg, db)));
            if (out[i].w == 255) ++opaque;
        }
        const double mae = sum / (out.size() * 3.0);
        printf("       mean abs error %.2f / 255, worst channel %d, opaque %zu of %zu\n",
               mae, worst, opaque, out.size());
        check(mae < 6.0, "the round trip returns the picture, not mush");
        check(opaque == out.size(), "alpha comes back opaque");
    }

    printf("\n       encode %.2f ms/frame, decode %.2f ms/frame, %.0f fps end to end\n",
           encMs / frames, decMs / frames, 1000.0 / ((encMs + decMs) / frames));

    printf("\n%s (%d failure%s)\n", failures ? "ROUND TRIP IS BROKEN" : "ROUND TRIP SOUND",
           failures, failures == 1 ? "" : "s");
    return failures ? 1 : 0;
}
