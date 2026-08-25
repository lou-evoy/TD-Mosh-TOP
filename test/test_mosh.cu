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

    MoshParams clean; clean.idrInterval = 8;
    const Result rClean = run("all sliders at 0", clean);

    MoshParams hold25; hold25.idrInterval = 8; hold25.skip = 0.25f;
    const Result rHold25 = run("hold 0.25", hold25);

    MoshParams hold100; hold100.idrInterval = 8; hold100.skip = 1.0f;
    const Result rFrozen = run("hold 1.0 (frozen)", hold100);

    MoshParams smear; smear.idrInterval = 8; smear.repeat = 4.0f;
    const Result rSmear = run("smear 1.0", smear);

    MoshParams motion; motion.idrInterval = 8; motion.motion = 1.0f;
    const Result rMotion = run("motion source 1.0", motion);

    MoshParams half; half.idrInterval = 8; half.motion = 0.5f;
    const Result rHalf = run("motion source 0.5", half);

    MoshParams fast; fast.idrInterval = 2; fast.skip = 0.5f;
    const Result rFast = run("rhythm fast, hold 0.5", fast);

    MoshParams slow; slow.idrInterval = 120; slow.skip = 0.5f;
    const Result rSlow = run("rhythm slow, hold 0.5", slow);

    MoshParams amount0; amount0.idrInterval = 8; amount0.skip = 1.0f;
    amount0.repeat = 4.0f; amount0.motion = 1.0f; amount0.amount = 0.0f;
    const Result rOff = run("everything, amount 0", amount0);

    printf("\n");
    check(rClean.errors == 0, "a clean stream decodes without errors");
    check(rClean.idrsKilled == 0, "nothing is skipped with Hold at 0");
    check(rHold25.idrsKilled > 0 && rHold25.idrsEmitted > 1,
          "Hold 0.25 skips some keyframes and lets others through");
    check(rFrozen.idrsEmitted == 1, "Hold 1.0 holds the first reference and never refreshes");
    check(rSmear.pEmitted > rClean.pEmitted * 2.5, "Smear multiplies the P-frames");
    check(rMotion.fromStream1 > 0, "Motion Source 1.0 takes motion from input 2");
    check(rHalf.fromStream1 > 0 && rHalf.fromStream1 < rMotion.fromStream1,
          "Motion Source 0.5 alternates between the two inputs");
    check(rFast.idrsKilled > rSlow.idrsKilled,
          "Rhythm sets how often Hold gets a keyframe to skip");
    check(rFast.pEmitted > 0, "even the fastest Rhythm leaves P-frames to work with");
    check(rOff.idrsKilled == 0 && rOff.fromStream1 == 0 &&
          rOff.pEmitted == rClean.pEmitted,
          "Mosh Amount 0 is identical to clean, whatever the other sliders say");

    // The complaint that started this: turning the effect off left the picture stale
    // because no keyframe was due. Going from active to clean must force one.
    {
        Pipeline pipe;
        pipe.setAsync(false);
        const char* err = nullptr;
        if (!pipe.open(ctx, cfg, &err)) return 1;
        pipe.setStream1Active(true);

        int idrsWhileHeld = 0, idrsOnRelease = 0;
        for (int f = 0; f < 30; ++f)
        {
            MoshParams mp;
            mp.idrInterval = 120;
            mp.skip = (f < 20) ? 1.0f : 0.0f;
            mp.frame = f;
            pipe.setMosh(mp);
            mosh::rgbaToNV12(a.s, W, H, pipe.stagingBuffer(0), pipe.stagingPitch(0),
                             W, H, fmt, stream, &err);
            mosh::rgbaToNV12(b.s, W, H, pipe.stagingBuffer(1), pipe.stagingPitch(1),
                             W, H, fmt, stream, &err);
            pipe.submit(stream, &err);
            const EmitReport e = pipe.lastEmit();
            if (f > 0 && f < 20) idrsWhileHeld += e.idrsEmitted;
            if (f >= 20 && f <= 21) idrsOnRelease += e.idrsEmitted;
        }
        printf("  recovery: %d keyframes while held, %d on release\n",
               idrsWhileHeld, idrsOnRelease);
        check(idrsWhileHeld == 0, "no keyframe arrives while the reference is held");
        check(idrsOnRelease > 0,
              "releasing Hold forces a keyframe at once, so the picture snaps back");
    }


    printf("\n%s (%d failure%s)\n", failures ? "MOSH IS BROKEN" : "MOSH SOUND",
           failures, failures == 1 ? "" : "s");
    return failures ? 1 : 0;
}
