#include "VectorPath.h"
#include "MoshCUDA.h"
#include "CudaCheck.h"

#include <cstring>

namespace mosh {

// Averages the two measured fields and converts quarter-pel to pixels. Averaging numbers
// is what makes a partial Motion Source a crossfade instead of an alternation.
__global__ void blendFieldKernel(const int16_t* a, const int16_t* b, float2* out,
                                 int count, float source, float scale, bool haveB)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    const float ax = a[i * 2 + 0] * 0.25f, ay = a[i * 2 + 1] * 0.25f;
    float bx = ax, by = ay;
    if (haveB && b)
    {
        bx = b[i * 2 + 0] * 0.25f;
        by = b[i * 2 + 1] * 0.25f;
    }
    out[i].x = (ax + (bx - ax) * source) * scale;
    out[i].y = (ay + (by - ay) * source) * scale;
}

__device__ __forceinline__ float4 sampleCanvas(const float4* c, int w, int h,
                                               float x, float y)
{
    // Bilinear, because the vectors are quarter-pel. Point sampling here is what would
    // make a smooth field look like it was stepping.
    x = fminf(fmaxf(x, 0.0f), (float)(w - 1));
    y = fminf(fmaxf(y, 0.0f), (float)(h - 1));
    const int x0 = (int)x, y0 = (int)y;
    const int x1 = (x0 + 1 < w) ? x0 + 1 : x0;
    const int y1 = (y0 + 1 < h) ? y0 + 1 : y0;
    const float fx = x - (float)x0, fy = y - (float)y0;

    const float4 p00 = c[(size_t)y0 * w + x0];
    const float4 p10 = c[(size_t)y0 * w + x1];
    const float4 p01 = c[(size_t)y1 * w + x0];
    const float4 p11 = c[(size_t)y1 * w + x1];

    float4 r;
    r.x = (p00.x * (1 - fx) + p10.x * fx) * (1 - fy) + (p01.x * (1 - fx) + p11.x * fx) * fy;
    r.y = (p00.y * (1 - fx) + p10.y * fx) * (1 - fy) + (p01.y * (1 - fx) + p11.y * fx) * fy;
    r.z = (p00.z * (1 - fx) + p10.z * fx) * (1 - fy) + (p01.z * (1 - fx) + p11.z * fx) * fy;
    r.w = (p00.w * (1 - fx) + p10.w * fx) * (1 - fy) + (p01.w * (1 - fx) + p11.w * fx) * fy;
    return r;
}

template <pixio::Prec PREC, pixio::Sem SEM, typename PX>
__global__ void warpKernel(const float4* src, float4* dst, int w, int h,
                           const float2* field, int bx, int by,
                           cudaSurfaceObject_t in1, int in1W, int in1H,
                           cudaSurfaceObject_t in2, int in2W, int in2H,
                           float content, float refresh)
{
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= w || y >= h) return;

    const int fx = (x >> 3) < bx ? (x >> 3) : bx - 1;
    const int fy = (y >> 3) < by ? (y >> 3) : by - 1;
    const float2 mv = field[(size_t)fy * bx + fx];

    // The vector points from this frame back to where the content came from, so adding it
    // reproduces the movement.
    float4 c = sampleCanvas(src, w, h, (float)x + mv.x, (float)y + mv.y);

    if (refresh > 0.0f)
    {
        // Feed the real picture back in. This is what a P-frame's residual does, and
        // without it the warp has nothing correcting its error.
        const int s1x = (in1W == w) ? x : (int)(((long long)x * in1W) / w);
        const int s1y = (in1H == h) ? y : (int)(((long long)y * in1H) / h);
        float4 real = pixio::decode<PREC, SEM, PX>(pixio::readPixel<PX>(in1, s1x, s1y));
        if (content > 0.0f && in2)
        {
            const int s2x = (in2W == w) ? x : (int)(((long long)x * in2W) / w);
            const int s2y = (in2H == h) ? y : (int)(((long long)y * in2H) / h);
            const float4 b = pixio::decode<PREC, SEM, PX>(pixio::readPixel<PX>(in2, s2x, s2y));
            real.x += (b.x - real.x) * content;
            real.y += (b.y - real.y) * content;
            real.z += (b.z - real.z) * content;
            real.w += (b.w - real.w) * content;
        }
        c.x += (real.x - c.x) * refresh;
        c.y += (real.y - c.y) * refresh;
        c.z += (real.z - c.z) * refresh;
        c.w += (real.w - c.w) * refresh;
    }

    dst[(size_t)y * w + x] = c;
}

template <pixio::Prec PREC, pixio::Sem SEM, typename PX>
__global__ void seedKernel(cudaSurfaceObject_t in, int srcW, int srcH,
                           float4* canvas, int w, int h)
{
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= w || y >= h) return;
    const int sx = (srcW == w) ? x : (int)(((long long)x * srcW) / w);
    const int sy = (srcH == h) ? y : (int)(((long long)y * srcH) / h);
    canvas[(size_t)y * w + x] =
        pixio::decode<PREC, SEM, PX>(pixio::readPixel<PX>(in, sx, sy));
}

template <pixio::Prec PREC, pixio::Sem SEM, typename PX>
__global__ void showKernel(const float4* canvas, int w, int h,
                           cudaSurfaceObject_t out, int dstW, int dstH)
{
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= dstW || y >= dstH) return;
    const int cx = (dstW == w) ? x : (int)(((long long)x * w) / dstW);
    const int cy = (dstH == h) ? y : (int)(((long long)y * h) / dstH);
    float4 c = canvas[(size_t)cy * w + cx];
    c.x = fminf(fmaxf(c.x, 0.0f), 1.0f);
    c.y = fminf(fmaxf(c.y, 0.0f), 1.0f);
    c.z = fminf(fmaxf(c.z, 0.0f), 1.0f);
    c.w = fminf(fmaxf(c.w, 0.0f), 1.0f);
    pixio::writePixel<PX>(out, x, y, pixio::encode<PREC, SEM, PX>(c));
}

VectorPath::~VectorPath()
{
    close();
}

void VectorPath::close()
{
    myMotion[0].close();
    myMotion[1].close();
    for (int i = 0; i < 2; ++i)
        if (myCanvas[i]) { cudaFree(myCanvas[i]); myCanvas[i] = nullptr; }
    if (myField) { cudaFree(myField); myField = nullptr; }
    myWidth = myHeight = 0;
    myRead = 0;
    mySeeded = false;
    myMeasures = 0;
    myFieldValid = false;
    myFrames = 0;
}

bool VectorPath::open(CUcontext ctx, int width, int height, const char** outError)
{
    close();
    myCtx = ctx;
    myWidth = width;
    myHeight = height;

    if (!myMotion[0].open(ctx, width, height, outError)) { close(); return false; }
    // The second session is optional: with one input connected the path still works, it
    // just has one field to offer.
    const char* e2 = nullptr;
    myMotion[1].open(ctx, width, height, &e2);

    const size_t px = (size_t)width * height;
    for (int i = 0; i < 2; ++i)
    {
        if (cudaMalloc((void**)&myCanvas[i], px * sizeof(float4)) != cudaSuccess)
        {
            if (outError) *outError = "Vector path: could not allocate the canvas.";
            close();
            return false;
        }
        cudaMemset(myCanvas[i], 0, px * sizeof(float4));
    }

    const size_t blocks = (size_t)myMotion[0].blocksX() * myMotion[0].blocksY();
    if (cudaMalloc((void**)&myField, blocks * sizeof(float2)) != cudaSuccess)
    {
        if (outError) *outError = "Vector path: could not allocate the vector field.";
        close();
        return false;
    }
    cudaMemset(myField, 0, blocks * sizeof(float2));
    return true;
}

cudaError_t VectorPath::render(cudaSurfaceObject_t in1, int in1W, int in1H,
                               cudaSurfaceObject_t in2, int in2W, int in2H,
                               cudaSurfaceObject_t out, int dstW, int dstH,
                               const pixio::Format& fmt, const VectorParams& p,
                               cudaStream_t stream, const char** outError)
{
    if (outError) *outError = nullptr;
    if (!isOpen() || !in1 || !out) return cudaSuccess;

    const int W = myWidth, H = myHeight;
    dim3 b(16, 16, 1);
    dim3 g((W + b.x - 1) / b.x, (H + b.y - 1) / b.y, 1);

    // Nothing is warped until a field has been measured against a real reference. The
    // first measurement compares the frame against an empty reference buffer, which
    // produces a meaningless field, and warping by it wrecks the canvas immediately.
    if (!mySeeded || p.reset || !myFieldValid)
    {
        #define MOSH_SEED(PREC, SEM, WORD)                                            \
            { seedKernel<PREC, SEM, WORD><<<g, b, 0, stream>>>(in1, in1W, in1H,        \
                                            myCanvas[myRead], W, H); break; }
        PIXIO_DISPATCH_FORMAT(fmt, MOSH_SEED)
        #undef MOSH_SEED
        mySeeded = true;
    }
    else
    {
        const int write = 1 - myRead;
        const float moshAmt = (p.mosh < 0.0f) ? 0.0f : (p.mosh > 1.0f ? 1.0f : p.mosh);
        // Squared so the interesting range is spread across the slider rather than
        // crammed into its last tenth.
        const float refresh = (1.0f - moshAmt) * (1.0f - moshAmt);
        #define MOSH_WARP(PREC, SEM, WORD)                                                        { warpKernel<PREC, SEM, WORD><<<g, b, 0, stream>>>(myCanvas[myRead],                           myCanvas[write], W, H, myField, blocksX(), blocksY(),                                  in1, in1W, in1H, in2, in2W, in2H, p.content, refresh); break; }
        PIXIO_DISPATCH_FORMAT(fmt, MOSH_WARP)
        #undef MOSH_WARP
        myRead = write;
    }

    dim3 go((dstW + b.x - 1) / b.x, (dstH + b.y - 1) / b.y, 1);
    #define MOSH_SHOW(PREC, SEM, WORD)                                                \
        { showKernel<PREC, SEM, WORD><<<go, b, 0, stream>>>(myCanvas[myRead], W, H,    \
                                        out, dstW, dstH); break; }
    PIXIO_DISPATCH_FORMAT(fmt, MOSH_SHOW)
    #undef MOSH_SHOW

    // Stage both inputs for measurement. The reference already holds last cook's frame,
    // so the pair describes one frame of movement.
    mosh::rgbaToNV12(in1, in1W, in1H, myMotion[0].currentBuffer(), myMotion[0].pitch(),
                     W, H, fmt, stream, outError);
    if (in2 && myMotion[1].isOpen())
        mosh::rgbaToNV12(in2, in2W, in2H, myMotion[1].currentBuffer(), myMotion[1].pitch(),
                         W, H, fmt, stream, outError);

    PS_CUDA_CHECK_LAUNCH(outError);
    return cudaSuccess;
}

bool VectorPath::measure(bool haveInput2, const VectorParams& p, cudaStream_t stream,
                         const char** outError)
{
    if (!isOpen()) return false;

    // Locking the vector buffer blocks, so this never runs inside the CUDA bracket.
    cudaStreamSynchronize(stream);

    if (!myMotion[0].estimate(outError)) return false;
    ++myMeasures;
    myFieldValid = (myMeasures >= 2);
    const bool useB = haveInput2 && myMotion[1].isOpen();
    if (useB && !myMotion[1].estimate(outError)) return false;

    const int count = blocksX() * blocksY();
    const int threads = 256;
    blendFieldKernel<<<(count + threads - 1) / threads, threads, 0, stream>>>(
        myMotion[0].deviceField(), useB ? myMotion[1].deviceField() : nullptr,
        myField, count, p.source, p.scale, useB);

    // This cook's frames become next cook's reference.
    cudaMemcpyAsync(myMotion[0].referenceBuffer(), myMotion[0].currentBuffer(),
                    myMotion[0].bufferBytes(), cudaMemcpyDeviceToDevice, stream);
    if (useB)
        cudaMemcpyAsync(myMotion[1].referenceBuffer(), myMotion[1].currentBuffer(),
                        myMotion[1].bufferBytes(), cudaMemcpyDeviceToDevice, stream);
    ++myFrames;
    return true;
}

} // namespace mosh
