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

    printf("Mosh effects, %dx%d, %d frames each\n\n", W, H, nFrames);

    MoshParams clean;
    const Result rClean = run("clean", clean);

    MoshParams cadence; cadence.idrInterval = 10;
    const Result rCadence = run("IDR every 10", cadence);

    MoshParams killAll; killAll.idrInterval = 10; killAll.killI = 1.0f;
    const Result rKill = run("kill I-frames", killAll);

    MoshParams freeze; freeze.idrInterval = 10; freeze.freezeRef = true;
    const Result rFreeze = run("freeze reference", freeze);

    MoshParams repeat2; repeat2.pRepeat = 2.0f;
    const Result rRep = run("P repeat 2.0", repeat2);

    MoshParams repeat15; repeat15.pRepeat = 1.5f;
    const Result rRep15 = run("P repeat 1.5", repeat15);

    MoshParams trans; trans.transition = true;
    const Result rTrans = run("transition mosh", trans);

    MoshParams off; off.idrInterval = 10; off.killI = 1.0f; off.pRepeat = 3.0f;
    off.transition = true; off.amount = 0.0f;
    const Result rOff = run("amount 0 (clean)", off);

    printf("\n");
    check(rClean.errors == 0, "a clean stream decodes without errors");
    check(rClean.idrsEmitted == 1, "with no cadence there is one IDR for the whole run");
    check(rCadence.idrsEmitted > 1, "an IDR interval really does force more keyframes");
    check(rKill.idrsKilled > 0, "Kill I-Frames drops keyframes");
    check(rKill.idrsEmitted < rCadence.idrsEmitted, "killing leaves fewer IDRs in the stream");
    check(rKill.idrsKilled <= 8, "killing an IDR does not make the cadence fire every frame");
    check(rKill.pEmitted > rClean.pEmitted * 0.8,
          "the P-frames still flow, which is what lands them on stale content");
    // Freeze suppresses the request rather than killing the result, so nothing is
    // encoded only to be thrown away.
    check(rFreeze.idrsEmitted == 1 && rFreeze.pEmitted == rClean.pEmitted,
          "Freeze Reference emits one IDR and keeps the P-frames flowing");
    check(rRep.pEmitted > rClean.pEmitted * 1.8, "P Repeat 2.0 roughly doubles the P-frames");
    check(rRep15.pEmitted > rClean.pEmitted * 1.3 && rRep15.pEmitted < rRep.pEmitted,
          "P Repeat 1.5 lands between clean and doubled");
    check(rTrans.fromStream1 > 0, "Transition Mosh emits stream 2's slices");
    check(rTrans.idrsEmitted <= 1, "Transition never emits stream 2's keyframe");
    check(rOff.fromStream1 == 0 && rOff.idrsKilled == 0,
          "Mosh Amount 0 returns everything to clean");

    printf("\n%s (%d failure%s)\n", failures ? "MOSH IS BROKEN" : "MOSH SOUND",
           failures, failures == 1 ? "" : "s");
    return failures ? 1 : 0;
}
