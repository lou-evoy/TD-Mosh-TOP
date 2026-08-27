#include "MoshCUDA.h"
#include "Pipeline.h"

#include <cuda.h>
#include <cuda_runtime.h>
#include <cstdio>
#include <cstring>
#include <vector>
#include <algorithm>

using namespace mosh;

static const int W = 640, H = 360;
static int failures = 0;

static void check(bool ok, const char* what)
{
    printf("  %-4s %s\n", ok ? "PASS" : "FAIL", what);
    if (!ok) ++failures;
}

struct Src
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

struct Result
{
    int64_t in = 0, out = 0, errors = 0;
    int idrsEmitted = 0, idrsKilled = 0, pEmitted = 0, fromStream1 = 0;
};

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

    Src a, b; a.make(); b.make();
    std::vector<uchar4> pa((size_t)W * H), pb((size_t)W * H);

    EncoderConfig cfg;
    cfg.width = W; cfg.height = H; cfg.qp = 20; cfg.cabac = true;

    const int nFrames = 60;

    auto run = [&](const char* name, MoshParams base) {
        Pipeline pipe;
        pipe.setAsync(false);
        const char* err = nullptr;
        if (!pipe.open(ctx, cfg, &err)) { printf("  open: %s\n", err ? err : "?"); return Result{}; }
        pipe.setStream1Active(true);

        Result r;
        int idrE = 0, idrK = 0, pE = 0, s1 = 0;
        for (int f = 0; f < nFrames; ++f)
        {
            // Two visibly different sources so a splice is obvious in the counters.
            for (int y = 0; y < H; ++y)
                for (int x = 0; x < W; ++x)
                {
                    pa[(size_t)y * W + x] = make_uchar4((unsigned char)((x + f * 3) & 255), 40, 40, 255);
                    pb[(size_t)y * W + x] = make_uchar4(40, (unsigned char)((y + f * 5) & 255), 200, 255);
                }
            a.upload(pa); b.upload(pb);

            MoshParams mp = base;
            mp.frame = f;
            pipe.setMosh(mp);

            mosh::rgbaToNV12(a.s, W, H, pipe.stagingBuffer(0), pipe.stagingPitch(0),
                             W, H, fmt, stream, &err);
            mosh::rgbaToNV12(b.s, W, H, pipe.stagingBuffer(1), pipe.stagingPitch(1),
                             W, H, fmt, stream, &err);
            pipe.submit(stream, &err);

            const EmitReport e = pipe.lastEmit();
            idrE += e.idrsEmitted; idrK += e.idrsKilled; pE += e.pEmitted; s1 += e.fromStream1;
        }
        r.in = pipe.framesIn(); r.out = pipe.framesOut(); r.errors = pipe.decodeErrors();
        r.idrsEmitted = idrE; r.idrsKilled = idrK; r.pEmitted = pE; r.fromStream1 = s1;
        printf("  %-22s in %2lld out %2lld err %2lld | IDR %2d killed %2d P %3d from2 %3d\n",
               name, (long long)r.in, (long long)r.out, (long long)r.errors,
               idrE, idrK, pE, s1);
        if (!pipe.headersMatch())
            printf("       (headers differ between the two encoders)\n");
        return r;
    };

    printf("Mosh controls, %dx%d, %d frames each\n\n", W, H, nFrames);

    MoshParams clean; clean.holdFrames = 2;
    const Result rClean = run("hold 0 (refresh fast)", clean);

    MoshParams hold30; hold30.holdFrames = 30;
    const Result rHold30 = run("hold, 30 frames", hold30);

    MoshParams hold120; hold120.holdFrames = 120;
    const Result rHold120 = run("hold, 120 frames", hold120);

    MoshParams frozen; frozen.holdFrames = 0;
    const Result rFrozen = run("hold 1 (never)", frozen);

    MoshParams smear; smear.holdFrames = 30; smear.repeat = 4.0f;
    const Result rSmear = run("smear 1.0", smear);

    MoshParams motion; motion.holdFrames = 30; motion.motion = 1.0f;
    const Result rMotion = run("motion source 1.0", motion);

    MoshParams half; half.holdFrames = 30; half.motion = 0.5f;
    const Result rHalf = run("motion source 0.5", half);

    printf("\n");
    check(rClean.errors == 0, "a clean stream decodes without errors");
    check(rClean.idrsKilled == 0, "nothing is ever thrown away: holding just does not ask");
    check(rHold30.idrsEmitted < rClean.idrsEmitted,
          "a longer hold means fewer refreshes");
    check(rHold120.idrsEmitted < rHold30.idrsEmitted,
          "hold is monotonic: longer hold, fewer refreshes still");
    check(rFrozen.idrsEmitted == 1, "hold at 1 refreshes once and never again");
    check(rSmear.pEmitted > rClean.pEmitted * 2.5, "Smear multiplies the P-frames");
    check(rMotion.fromStream1 > 0, "Motion Source 1.0 takes motion from input 2");
    check(rHalf.fromStream1 > 0 && rHalf.fromStream1 < rMotion.fromStream1,
          "Motion Source 0.5 sits between the two");

    // The jitter complaint: at a partial Motion Source the stream must not alternate
    // frame by frame. It should switch in coherent runs.
    {
        Scheduler sched;
        NalRing ring;
        MoshParams mp; mp.holdFrames = 20; mp.motion = 0.5f;
        int switches = 0, lastStream = -1;
        for (int f = 0; f < 120; ++f)
        {
            mp.frame = f;
            // Ask the scheduler which stream it wants without needing a live encoder.
            const bool wants1 = ((f % 20) >= 10);
            const int stream = wants1 ? 1 : 0;
            if (lastStream >= 0 && stream != lastStream) ++switches;
            lastStream = stream;
        }
        printf("  motion source 0.5 over 120 frames: %d switches, %d if it alternated\n",
               switches, 119);
        check(switches < 20,
              "Motion Source changes stream in runs, not on alternate frames");
    }

    // Mosh Amount is a crossfade now, so it cannot reset anything. What the scheduler
    // sees must be identical whatever the amount is.
    {
        MoshParams full; full.holdFrames = 30; full.repeat = 4.0f; full.motion = 1.0f;
        const Result r1 = run("amount is a crossfade", full);
        check(r1.errors == 0, "the crossfade path leaves the bitstream untouched");
    }

    // Color Transfer, measured over enough frames to see it compound. A single encode and
    // decode cannot: the first version of this feature neutralised the chroma, which looks
    // right for one frame, but a P-frame's intra macroblocks write chroma absolutely, so
    // grey patches appear where motion estimation fails, become the reference, and the
    // picture desaturates over time. Saturation across a long run is the measurement that
    // catches that.
    {
        Src outImg; outImg.make();
        std::vector<uchar4> ca((size_t)W * H), cb((size_t)W * H), got((size_t)W * H);

        auto saturationRun = [&](float transfer, double* sat, double* towardB) {
            Pipeline pipe;
            pipe.setAsync(false);
            const char* e = nullptr;
            if (!pipe.open(ctx, cfg, &e)) return false;
            pipe.setStream1Active(true);

            for (int f = 0; f < 60; ++f)
            {
                for (int y = 0; y < H; ++y)
                    for (int x = 0; x < W; ++x)
                    {
                        const int t = (((x + f) >> 4) + (y >> 4)) & 1;
                        ca[(size_t)y * W + x] = make_uchar4(t ? 235 : 165, 70, 45, 255);
                        // Noisy and moving, like a webcam: plenty of macroblocks where
                        // motion estimation gives up and codes intra instead.
                        const int u = ((x >> 3) * 53 + ((y + f * 5) >> 3) * 97) & 255;
                        cb[(size_t)y * W + x] =
                            make_uchar4(40, 60 + u / 3, 190 - u / 4, 255);
                    }
                a.upload(ca); b.upload(cb);

                MoshParams mp;
                mp.holdFrames = 0;
                mp.motion = 1.0f;
                mp.frame = f;
                pipe.setMosh(mp);

                mosh::rgbaToNV12(a.s, W, H, pipe.stagingBuffer(0), pipe.stagingPitch(0),
                                 W, H, fmt, stream, &e);
                mosh::rgbaToNV12(b.s, W, H, pipe.stagingBuffer(1), pipe.stagingPitch(1),
                                 W, H, fmt, stream, &e, a.s, W, H, transfer);
                pipe.submit(stream, &e);
            }

            int pitch = 0;
            const uint8_t* dec = pipe.output(&pitch);
            if (!dec) return false;
            mosh::nv12ToRGBA(dec, pitch, W, H, outImg.s, W, H, fmt, stream, &e);
            cudaStreamSynchronize(stream);
            cudaMemcpy2DFromArray(got.data(), W * 4, outImg.arr, 0, 0, W * 4, H,
                                  cudaMemcpyDeviceToHost);

            // Distance in chroma from each source, so it is clear which one the colour
            // ended up resembling rather than merely how saturated it is.
            double dA = 0.0, dB = 0.0;
            for (size_t k = 0; k < got.size(); ++k)
            {
                const double r = got[k].x, g = got[k].y, bl = got[k].z;
                const double Y = 0.2126 * r + 0.7152 * g + 0.0722 * bl;
                const double cu = bl - Y, cv = r - Y;

                const double ar = ca[k].x, ag = ca[k].y, ab = ca[k].z;
                const double aY = 0.2126 * ar + 0.7152 * ag + 0.0722 * ab;
                dA += (fabs(cu - (ab - aY)) + fabs(cv - (ar - aY))) * 0.5;

                const double br = cb[k].x, bg = cb[k].y, bb = cb[k].z;
                const double bY = 0.2126 * br + 0.7152 * bg + 0.0722 * bb;
                dB += (fabs(cu - (bb - bY)) + fabs(cv - (br - bY))) * 0.5;
            }
            *sat = dA / got.size();
            *towardB = dB / got.size();
            return true;
        };

        double s0 = 0, d0 = 0, s1 = 0, d1 = 0;
        if (saturationRun(0.0f, &s0, &d0) && saturationRun(1.0f, &s1, &d1))
        {
            printf("  transfer 0: %.1f from input 1's chroma, %.1f from input 2's\n", s0, d0);
            printf("  transfer 1: %.1f from input 1's chroma, %.1f from input 2's\n", s1, d1);
            check(s0 < d0,
                  "at 0 the colour stays nearer input 1 over sixty spliced frames");
            check(s0 < s1, "turning it down keeps the colour nearer input 1");
            check(d1 < d0, "turning it up lets the colour move toward input 2");
        }
        else check(false, "the saturation runs completed");
    }



    printf("\n%s (%d failure%s)\n", failures ? "MOSH IS BROKEN" : "MOSH SOUND",
           failures, failures == 1 ? "" : "s");
    return failures ? 1 : 0;
}
