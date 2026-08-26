#include "VectorPath.h"
#include "MoshCUDA.h"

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
    void upload(const std::vector<uchar4>& px)
    {
        cudaMemcpy2DToArray(arr, 0, 0, px.data(), W * 4, W * 4, H, cudaMemcpyHostToDevice);
    }
};

static void pattern(std::vector<uchar4>& px, int dx, int dy, int tint)
{
    for (int y = 0; y < H; ++y)
        for (int x = 0; x < W; ++x)
        {
            const int sx = x - dx, sy = y - dy;
            const int v = (((sx >> 3) * 37 + (sy >> 3) * 91) & 255);
            const int w = ((sx * 7 + sy * 13) & 63);
            px[(size_t)y * W + x] = make_uchar4(
                (unsigned char)v, (unsigned char)(255 - v),
                (unsigned char)((w * 4 + tint) & 255), 255);
        }
}

// Smooth ramps so resampling is close to lossless, plus a coarse checker so motion
// estimation has an edge to lock onto. Measuring tracking needs a pattern whose
// resampling error is small, or the metric only reports resampling.
static void smoothPattern(std::vector<uchar4>& px, int dx, int dy)
{
    for (int y = 0; y < H; ++y)
        for (int x = 0; x < W; ++x)
        {
            const int sx = x - dx, sy = y - dy;
            const int cx = ((sx / 32) + (sy / 32)) & 1;
            px[(size_t)y * W + x] = make_uchar4(
                (unsigned char)(60 + (sx & 511) * 120 / 511),
                (unsigned char)(60 + (sy & 511) * 120 / 511),
                (unsigned char)(cx ? 200 : 60), 255);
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
    cudaStream_t stream; cudaStreamCreate(&stream);

    Img a, b, out; a.make(); b.make(); out.make();
    std::vector<uchar4> pa((size_t)W * H), pb((size_t)W * H);

    printf("Motion Source crossfade, %dx%d\n\n", W, H);
    printf("  input 1 moves +8 across, input 2 moves +6 down\n\n");

    VectorPath vp;
    const char* err = nullptr;
    const bool opened = vp.open(ctx, W, H, &err);
    if (!opened) printf("       %s\n", err ? err : "?");
    check(opened, "the vector path opens");
    if (!opened) return 1;

    std::vector<float2> field((size_t)vp.blocksX() * vp.blocksY());

    auto runAt = [&](float source, double* mx, double* my) {
        VectorParams p;
        p.source = source;
        p.scale = 1.0f;
        p.reset = true;
        // Several cooks with a constant per-frame shift, so the measurement settles and
        // does not read the reference left behind by the previous setting.
        for (int f = 0; f < 5; ++f)
        {
            pattern(pa, f * 8, 0, 0);
            pattern(pb, 0, f * 6, 128);
            a.upload(pa); b.upload(pb);
            p.reset = (f == 0);
            vp.render(a.s, W, H, b.s, W, H, out.s, W, H, fmt, p, stream, &err);
            cudaStreamSynchronize(stream);
            if (!vp.measure(true, p, stream, &err))
            { printf("       measure: %s\n", err ? err : "?"); return false; }
            cudaStreamSynchronize(stream);
        }
        cudaMemcpy(field.data(), vp.field(), field.size() * sizeof(float2),
                   cudaMemcpyDeviceToHost);
        double sx = 0, sy = 0;
        for (const float2& v : field) { sx += v.x; sy += v.y; }
        *mx = sx / field.size();
        *my = sy / field.size();
        return true;
    };

    const float sources[] = { 0.0f, 0.25f, 0.5f, 0.75f, 1.0f };
    double mx[5] = {}, my[5] = {};
    for (int i = 0; i < 5; ++i)
    {
        if (!runAt(sources[i], &mx[i], &my[i])) return 1;
        printf("       source %.2f -> mean field %+6.2f, %+6.2f\n", sources[i], mx[i], my[i]);
    }

    check(fabs(mx[0] + 8.0) < 1.5 && fabs(my[0]) < 1.5,
          "at 0 the field is input 1's motion");
    check(fabs(mx[4]) < 1.5 && fabs(my[4] + 6.0) < 1.5,
          "at 1 the field is input 2's motion");
    check(fabs(mx[2] + 4.0) < 1.5 && fabs(my[2] + 3.0) < 1.5,
          "at 0.5 the field is the average of the two, not one or the other");

    bool monotonic = true;
    for (int i = 1; i < 5; ++i)
        if (mx[i] < mx[i - 1] - 0.5 || my[i] > my[i - 1] + 0.5) monotonic = false;
    check(monotonic, "the field moves smoothly from one input to the other");
    // The two complaints: at Mosh 0 the picture must be the input, and Content Source
    // must actually arrive at input 2 rather than drifting into mush.
    {
        std::vector<uchar4> got((size_t)W * H);
        auto readOut = [&]() {
            cudaMemcpy2DFromArray(got.data(), W * 4, out.arr, 0, 0, W * 4, H,
                                  cudaMemcpyDeviceToHost);
        };
        auto meanDiff = [&](const std::vector<uchar4>& ref) {
            double sum = 0.0;
            for (size_t k = 0; k < got.size(); ++k)
                sum += abs((int)got[k].x - (int)ref[k].x)
                     + abs((int)got[k].y - (int)ref[k].y)
                     + abs((int)got[k].z - (int)ref[k].z);
            return sum / (got.size() * 3.0);
        };

        auto drive = [&](float motion, float content, float mosh, int frames) {
            VectorParams p;
            p.source = motion; p.content = content; p.mosh = mosh; p.scale = 1.0f;
            for (int f = 0; f < frames; ++f)
            {
                pattern(pa, f * 8, 0, 0);
                pattern(pb, 0, f * 6, 128);
                a.upload(pa); b.upload(pb);
                p.reset = (f == 0);
                vp.render(a.s, W, H, b.s, W, H, out.s, W, H, fmt, p, stream, &err);
                cudaStreamSynchronize(stream);
                vp.measure(true, p, stream, &err);
                cudaStreamSynchronize(stream);
            }
        };

        drive(0.0f, 0.0f, 0.0f, 12);
        readOut();
        const double dClean = meanDiff(pa);
        printf("  mosh 0:               %.2f from input 1\n", dClean);
        check(dClean < 2.0, "Mosh at 0 gives the input back, not a drifting picture");

        drive(0.0f, 1.0f, 0.35f, 40);
        readOut();
        const double toB = meanDiff(pb), toA = meanDiff(pa);
        printf("  content 1, mosh 0.35: %.2f from input 2, %.2f from input 1\n", toB, toA);
        check(toB < toA, "Content Source 1 actually arrives at input 2");

        drive(1.0f, 0.0f, 0.35f, 40);
        readOut();
        const double keepA = meanDiff(pa), notB = meanDiff(pb);
        printf("  motion 1, content 0:  %.2f from input 1, %.2f from input 2\n", keepA, notB);
        check(keepA < notB, "input 2's motion moves input 1's pixels without its colour");
    }


    // With Mosh at 1 nothing is fed back, so the canvas is warped for ever with no
    // correction. Block vectors describe pure translation exactly, so a purely
    // translating source should still track closely: if it mushed out here the fault
    // would be ours, not the method's.
    {
        std::vector<uchar4> got((size_t)W * H);
        VectorParams p;
        p.source = 0.0f; p.content = 0.0f; p.mosh = 1.0f; p.scale = 1.0f;

        double first = 0.0, last = 0.0;
        for (int f = 0; f < 40; ++f)
        {
            smoothPattern(pa, f * 4, 0);
            smoothPattern(pb, 0, f * 4);
            a.upload(pa); b.upload(pb);
            p.reset = (f == 0);
            vp.render(a.s, W, H, b.s, W, H, out.s, W, H, fmt, p, stream, &err);
            cudaStreamSynchronize(stream);
            vp.measure(true, p, stream, &err);
            cudaStreamSynchronize(stream);

            if (f == 3 || f == 39)
            {
                cudaMemcpy2DFromArray(got.data(), W * 4, out.arr, 0, 0, W * 4, H,
                                      cudaMemcpyDeviceToHost);
                // Compare 8x8 block averages, not pixels. The pattern carries per-pixel
                // detail that bilinear resampling loses whether or not the motion is
                // tracked, so a pixel metric measures resampling, not tracking.
                double sum = 0.0; int n = 0;
                for (int by = 0; by + 8 <= H; by += 8)
                    for (int bx = 0; bx + 8 <= W; bx += 8)
                    {
                        double gr = 0, gg = 0, gb = 0, ar = 0, ag = 0, ab = 0;
                        for (int y = by; y < by + 8; ++y)
                            for (int x = bx; x < bx + 8; ++x)
                            {
                                const uchar4 g = got[(size_t)y * W + x];
                                const uchar4 r = pa[(size_t)y * W + x];
                                gr += g.x; gg += g.y; gb += g.z;
                                ar += r.x; ag += r.y; ab += r.z;
                            }
                        sum += (fabs(gr - ar) + fabs(gg - ag) + fabs(gb - ab)) / 64.0;
                        n += 3;
                    }
                const double mae = sum / n;
                if (f == 3) first = mae; else last = mae;
            }
        }
        printf("  mosh 1, pure translation: coarse error %.2f at frame 4, %.2f at frame 40\n",
               first, last);
        check(last < 40.0,
              "with no correction a translating source still tracks: the drift is the "
              "method being lossy, not the warp being wrong");
    }



    printf("\n%s (%d failure%s)\n", failures ? "CROSSFADE IS BROKEN" : "CROSSFADE SOUND",
           failures, failures == 1 ? "" : "s");
    return failures ? 1 : 0;
}
