#include "MoshCUDA.h"
#include "NvMotion.h"

#include <cuda.h>
#include <cuda_runtime.h>
#include <cstdio>
#include <cstring>
#include <vector>
#include <cmath>

using namespace mosh;

static const int W = 640, H = 384;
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

// A textured pattern: motion estimation needs detail to lock onto, so a flat ramp would
// leave whole regions with no confident vector.
static void pattern(std::vector<uchar4>& px, int dx, int dy)
{
    for (int y = 0; y < H; ++y)
        for (int x = 0; x < W; ++x)
        {
            const int sx = x - dx, sy = y - dy;
            const int v = (((sx >> 3) * 37 + (sy >> 3) * 91) & 255);
            const int w = ((sx * 7 + sy * 13) & 63);
            px[(size_t)y * W + x] = make_uchar4(
                (unsigned char)v, (unsigned char)(255 - v), (unsigned char)(w * 4), 255);
        }
}

int main()
{
    cuInit(0);
    CUdevice dev; cuDeviceGet(&dev, 0);
    CUcontext ctx = nullptr;
    cuDevicePrimaryCtxRetain(&ctx, dev);
    cuCtxSetCurrent(ctx);

    pixio::Format fmt;
    fmt.prec = pixio::Prec::U8; fmt.sem = pixio::Sem::RGBA; fmt.nch = 4; fmt.bytes = 4;

    Img img; img.make();
    std::vector<uchar4> px((size_t)W * H);

    NvMotion me;
    const char* err = nullptr;
    const bool opened = me.open(ctx, W, H, &err);
    if (!opened) printf("       %s\n", err ? err : "(no message)");
    check(opened, "an ME-only session opens on this GPU");
    if (!opened) return 1;

    printf("       field is %d x %d blocks of 8x8 over %dx%d\n",
           me.blocksX(), me.blocksY(), W, H);

    std::vector<int16_t> host((size_t)me.blocksX() * me.blocksY() * 2);

    auto measure = [&](int dx, int dy, double* mx, double* my, double* frac) {
        pattern(px, 0, 0);
        cudaMemcpy2DToArray(img.arr, 0, 0, px.data(), W * 4, W * 4, H, cudaMemcpyHostToDevice);
        mosh::rgbaToNV12(img.s, W, H, me.referenceBuffer(), me.pitch(), W, H, fmt, 0, &err);

        pattern(px, dx, dy);
        cudaMemcpy2DToArray(img.arr, 0, 0, px.data(), W * 4, W * 4, H, cudaMemcpyHostToDevice);
        mosh::rgbaToNV12(img.s, W, H, me.currentBuffer(), me.pitch(), W, H, fmt, 0, &err);
        cudaStreamSynchronize(0);

        if (!me.estimate(&err)) { printf("       estimate: %s\n", err ? err : "?"); return false; }

        cudaMemcpy(host.data(), me.deviceField(), host.size() * sizeof(int16_t),
                   cudaMemcpyDeviceToHost);

        // Quarter-pel units, and the vector points from the current frame back to where
        // the content came from, so a shift of +dx reads as -dx.
        double sx = 0.0, sy = 0.0;
        int agree = 0, total = 0;
        for (int b = 0; b + 1 < (int)host.size(); b += 2)
        {
            const double vx = host[b] / 4.0, vy = host[b + 1] / 4.0;
            sx += vx; sy += vy;
            ++total;
            if (fabs(vx + dx) < 1.5 && fabs(vy + dy) < 1.5) ++agree;
        }
        *mx = sx / total; *my = sy / total;
        *frac = (double)agree / (double)total;
        return true;
    };

    struct Case { int dx, dy; };
    const Case cases[] = { {0, 0}, {8, 0}, {-8, 0}, {0, 6}, {5, 5} };
    bool allGood = true, staticZero = false;
    for (const Case& c : cases)
    {
        double mx = 0, my = 0, frac = 0;
        if (!measure(c.dx, c.dy, &mx, &my, &frac)) return 1;
        printf("       shift %+3d,%+3d -> mean vector %+6.2f,%+6.2f, %.0f%% of blocks agree\n",
               c.dx, c.dy, mx, my, frac * 100.0);
        if (c.dx == 0 && c.dy == 0)
            staticZero = (fabs(mx) < 0.5 && fabs(my) < 0.5);
        else if (frac < 0.6) allGood = false;
    }

    check(staticZero, "a still frame produces no motion");
    check(allGood, "a known shift produces that shift, in most blocks");

    printf("\n%s (%d failure%s)\n", failures ? "MOTION IS BROKEN" : "MOTION SOUND",
           failures, failures == 1 ? "" : "s");
    return failures ? 1 : 0;
}
