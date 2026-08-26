#include "MoshCUDA.h"
#include "Pipeline.h"

#include <cuda.h>
#include <cuda_runtime.h>
#include <cstdio>
#include <cstring>
#include <vector>
#include <chrono>
#include <algorithm>
#include <thread>

using namespace mosh;

static const int W = 960, H = 540;
static int failures = 0;

static void check(bool ok, const char* what)
{
    printf("  %-4s %s\n", ok ? "PASS" : "FAIL", what);
    if (!ok) ++failures;
}

static uint64_t hashBuffer(const uint8_t* dev, size_t bytes)
{
    std::vector<uint8_t> host(bytes);
    cudaMemcpy(host.data(), dev, bytes, cudaMemcpyDeviceToHost);
    uint64_t h = 1469598103934665603ull;
    for (uint8_t b : host) { h ^= b; h *= 1099511628211ull; }
    return h;
}

int main()
{
    cuInit(0);
    CUdevice dev; cuDeviceGet(&dev, 0);
    CUcontext ctx = nullptr;
    cuDevicePrimaryCtxRetain(&ctx, dev);
    cuCtxSetCurrent(ctx);

    std::vector<uchar4> frames[4];
    for (int f = 0; f < 4; ++f)
    {
        frames[f].resize((size_t)W * H);
        for (int y = 0; y < H; ++y)
            for (int x = 0; x < W; ++x)
                frames[f][(size_t)y * W + x] = make_uchar4(
                    (unsigned char)((x + f * 37) & 255),
                    (unsigned char)((y + f * 91) & 255),
                    (unsigned char)(((x ^ y) + f * 13) & 255), 255);
    }

    cudaChannelFormatDesc cd = cudaCreateChannelDesc<uchar4>();
    cudaArray_t arr;
    cudaMallocArray(&arr, &cd, W, H, cudaArraySurfaceLoadStore);
    cudaResourceDesc rd; memset(&rd, 0, sizeof(rd));
    rd.resType = cudaResourceTypeArray; rd.res.array.array = arr;
    cudaSurfaceObject_t surf = 0;
    cudaCreateSurfaceObject(&surf, &rd);

    pixio::Format fmt;
    fmt.prec = pixio::Prec::U8; fmt.sem = pixio::Sem::RGBA; fmt.nch = 4; fmt.bytes = 4;

    cudaStream_t stream; cudaStreamCreate(&stream);

    EncoderConfig cfg;
    cfg.width = W; cfg.height = H; cfg.qp = 18; cfg.cabac = true;
    const int nFrames = 40;

    printf("Threading, %dx%d, %d frames\n\n", W, H, nFrames);

    // ---- Sync: run the same input twice and compare the decoded output exactly.
    uint64_t hashes[2] = { 0, 0 };
    int64_t syncIn = 0, syncOut = 0, syncDrop = 0;
    for (int pass = 0; pass < 2; ++pass)
    {
        Pipeline pipe;
        pipe.setAsync(false);
        const char* err = nullptr;
        if (!pipe.open(ctx, cfg, &err)) { printf("  open: %s\n", err ? err : "?"); return 1; }

        uint64_t rolling = 1469598103934665603ull;
        for (int f = 0; f < nFrames; ++f)
        {
            cudaMemcpy2DToArray(arr, 0, 0, frames[f % 4].data(), W * 4, W * 4, H,
                                cudaMemcpyHostToDevice);
            mosh::rgbaToNV12(surf, W, H, pipe.stagingBuffer(0), pipe.stagingPitch(0),
                             W, H, fmt, stream, &err);
            pipe.submit(stream, &err);

            int pitch = 0;
            const uint8_t* out = pipe.output(&pitch);
            if (out)
            {
                const uint64_t h = hashBuffer(out, (size_t)pitch * H * 3 / 2);
                rolling ^= h; rolling *= 1099511628211ull;
            }
        }
        hashes[pass] = rolling;
        syncIn = pipe.framesIn(); syncOut = pipe.framesOut(); syncDrop = pipe.dropped();
        printf("       sync pass %d: in %lld, out %lld, dropped %lld, hash %016llx\n",
               pass, (long long)syncIn, (long long)syncOut, (long long)syncDrop,
               (unsigned long long)hashes[pass]);
    }

    check(hashes[0] == hashes[1], "Sync mode is reproducible: same input, same output bytes");
    check(syncIn == nFrames, "Sync encodes exactly one frame per cook");
    check(syncOut == nFrames, "Sync decodes exactly one frame per cook");
    check(syncDrop == 0, "Sync never drops a frame");

    // ---- Async: the cook side must return without waiting for the codec.
    {
        Pipeline pipe;
        pipe.setAsync(true);
        const char* err = nullptr;
        if (!pipe.open(ctx, cfg, &err)) { printf("  open: %s\n", err ? err : "?"); return 1; }

        using Clk = std::chrono::steady_clock;
        double worstSubmitMs = 0.0, totalSubmitMs = 0.0;
        // Pace it like TouchDesigner does. A tight loop measures nothing useful: the cook
        // thread would be handing over frames faster than any codec could take them.
        const auto frameTime = std::chrono::microseconds(16667);
        auto next = Clk::now();
        for (int f = 0; f < nFrames; ++f)
        {
            std::this_thread::sleep_until(next);
            next += frameTime;

            cudaMemcpy2DToArray(arr, 0, 0, frames[f % 4].data(), W * 4, W * 4, H,
                                cudaMemcpyHostToDevice);
            int pitch = 0;
            const uint8_t* out = pipe.output(&pitch);
            if (out) pipe.outputRead(stream);
            if (pipe.canStage())
                mosh::rgbaToNV12(surf, W, H, pipe.stagingBuffer(0), pipe.stagingPitch(0),
                                 W, H, fmt, stream, &err);

            const auto t0 = Clk::now();
            pipe.submit(stream, &err);
            const auto t1 = Clk::now();
            const double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
            worstSubmitMs = std::max(worstSubmitMs, ms);
            totalSubmitMs += ms;
        }
        // Let the worker finish whatever is in flight before reading the counters.
        for (int i = 0; i < 200 && !pipe.canStage(); ++i)
            std::this_thread::sleep_for(std::chrono::milliseconds(1));

        printf("       async: in %lld, out %lld, dropped %lld, step %.2f ms\n",
               (long long)pipe.framesIn(), (long long)pipe.framesOut(),
               (long long)pipe.dropped(), pipe.stepMs());
        printf("       async submit: %.4f ms average, %.4f ms worst\n",
               totalSubmitMs / nFrames, worstSubmitMs);

        check(pipe.framesIn() >= nFrames - 4,
              "Async keeps up at 60 fps, dropping only while it warms up");
        check(pipe.framesIn() + pipe.dropped() == nFrames,
              "every frame is either encoded or counted as dropped");
        check(worstSubmitMs < 1.0, "the cook side never waits for the codec");
        check(pipe.decodeErrors() == 0, "no decode errors in async mode");
    }

    printf("\n%s (%d failure%s)\n", failures ? "THREADING IS BROKEN" : "THREADING SOUND",
           failures, failures == 1 ? "" : "s");
    return failures ? 1 : 0;
}
