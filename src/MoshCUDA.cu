#include "MoshCUDA.h"
#include "CudaCheck.h"

namespace mosh {

template <typename PX>
__global__ void blitKernel(cudaSurfaceObject_t src, cudaSurfaceObject_t out,
                           int width, int height)
{
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= width || y >= height) return;
    pixio::writePixel<PX>(out, x, y, pixio::readPixel<PX>(src, x, y));
}

template <typename PX>
__global__ void clearKernel(cudaSurfaceObject_t out, int width, int height)
{
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= width || y >= height) return;
    pixio::writePixel<PX>(out, x, y, pixio::zeroWord<PX>());
}

cudaError_t blit(cudaSurfaceObject_t in1, cudaSurfaceObject_t in2,
                 cudaSurfaceObject_t out, const BlitParams& p,
                 cudaStream_t stream, const char** outError)
{
    if (outError) *outError = nullptr;

    const int W = p.width, H = p.height;
    if (W <= 0 || H <= 0) return cudaSuccess;

    const int px = p.fmt.bytes;
    if (px != 1 && px != 2 && px != 4 && px != 8 && px != 16)
    {
        if (outError) *outError = "Unsupported pixel format on the input.";
        return cudaErrorInvalidValue;
    }

    const cudaSurfaceObject_t src = (p.source == Source::Input2) ? in2 : in1;

    dim3 b(16, 16, 1);
    dim3 g((W + b.x - 1) / b.x, (H + b.y - 1) / b.y, 1);

    #define MOSH_LAUNCH(WORD)                                                    \
        do {                                                                     \
            if (src) blitKernel<WORD><<<g, b, 0, stream>>>(src, out, W, H);       \
            else     clearKernel<WORD><<<g, b, 0, stream>>>(out, W, H);           \
        } while (0)

    switch (px)
    {
        case 1:  MOSH_LAUNCH(uint8_t);         break;
        case 2:  MOSH_LAUNCH(uint16_t);        break;
        case 4:  MOSH_LAUNCH(uint32_t);        break;
        case 8:  MOSH_LAUNCH(uint64_t);        break;
        default: MOSH_LAUNCH(pixio::Word16B);  break;
    }
    #undef MOSH_LAUNCH

    PS_CUDA_CHECK_LAUNCH(outError);
    return cudaSuccess;
}

} // namespace mosh

namespace mosh {

__device__ __forceinline__ float clamp01(float v)
{
    return fminf(fmaxf(v, 0.0f), 1.0f);
}

__device__ __forceinline__ float lumaOf(float4 c)
{
    return fmaf(0.0722f, c.z, fmaf(0.7152f, c.y, __fmul_rn(0.2126f, c.x)));
}

template <pixio::Prec PREC, pixio::Sem SEM, typename PX>
__global__ void toNV12Kernel(cudaSurfaceObject_t in, uint8_t* nv12, int pitch,
                             int width, int height)
{
    const int cx = blockIdx.x * blockDim.x + threadIdx.x;
    const int cy = blockIdx.y * blockDim.y + threadIdx.y;
    const int cw = (width + 1) / 2, ch = (height + 1) / 2;
    if (cx >= cw || cy >= ch) return;

    uint8_t* yPlane = nv12;
    uint8_t* uvPlane = nv12 + (size_t)pitch * height;

    float sumU = 0.0f, sumV = 0.0f;
    int n = 0;
    for (int dy = 0; dy < 2; ++dy)
        for (int dx = 0; dx < 2; ++dx)
        {
            const int x = cx * 2 + dx, y = cy * 2 + dy;
            if (x >= width || y >= height) continue;
            const float4 c = pixio::decode<PREC, SEM, PX>(pixio::readPixel<PX>(in, x, y));
            const float Y = clamp01(lumaOf(c));
            yPlane[(size_t)y * pitch + x] = (uint8_t)(Y * 255.0f + 0.5f);
            sumU += (c.z - Y) * (1.0f / 1.8556f);
            sumV += (c.x - Y) * (1.0f / 1.5748f);
            ++n;
        }

    const float inv = (n > 0) ? (1.0f / (float)n) : 0.0f;
    const float U = clamp01(sumU * inv + 0.5f);
    const float V = clamp01(sumV * inv + 0.5f);
    uint8_t* uv = uvPlane + (size_t)cy * pitch + cx * 2;
    uv[0] = (uint8_t)(U * 255.0f + 0.5f);
    uv[1] = (uint8_t)(V * 255.0f + 0.5f);
}

template <pixio::Prec PREC, pixio::Sem SEM, typename PX>
__global__ void fromNV12Kernel(const uint8_t* nv12, int pitch,
                               cudaSurfaceObject_t out, int width, int height)
{
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= width || y >= height) return;

    const uint8_t* yPlane = nv12;
    const uint8_t* uvPlane = nv12 + (size_t)pitch * height;

    const float Y = yPlane[(size_t)y * pitch + x] * (1.0f / 255.0f);
    const uint8_t* uv = uvPlane + (size_t)(y / 2) * pitch + (x / 2) * 2;
    const float U = uv[0] * (1.0f / 255.0f) - 0.5f;
    const float V = uv[1] * (1.0f / 255.0f) - 0.5f;

    float4 c;
    c.x = clamp01(Y + 1.5748f * V);
    c.y = clamp01(Y - 0.1873f * U - 0.4681f * V);
    c.z = clamp01(Y + 1.8556f * U);
    c.w = 1.0f;
    pixio::writePixel<PX>(out, x, y, pixio::encode<PREC, SEM, PX>(c));
}

cudaError_t rgbaToNV12(cudaSurfaceObject_t in, uint8_t* nv12, int pitch,
                       int width, int height, const pixio::Format& fmt,
                       cudaStream_t stream, const char** outError)
{
    if (outError) *outError = nullptr;
    if (!in || !nv12 || width <= 0 || height <= 0) return cudaSuccess;

    dim3 b(16, 16, 1);
    dim3 g(((width + 1) / 2 + b.x - 1) / b.x, ((height + 1) / 2 + b.y - 1) / b.y, 1);

    #define MOSH_TO(PREC, SEM, WORD)                                                 \
        { toNV12Kernel<PREC, SEM, WORD><<<g, b, 0, stream>>>(in, nv12, pitch, width, height); break; }
    PIXIO_DISPATCH_FORMAT(fmt, MOSH_TO)
    #undef MOSH_TO

    PS_CUDA_CHECK_LAUNCH(outError);
    return cudaSuccess;
}

cudaError_t nv12ToRGBA(const uint8_t* nv12, int pitch, cudaSurfaceObject_t out,
                       int width, int height, const pixio::Format& fmt,
                       cudaStream_t stream, const char** outError)
{
    if (outError) *outError = nullptr;
    if (!out || !nv12 || width <= 0 || height <= 0) return cudaSuccess;

    dim3 b(16, 16, 1);
    dim3 g((width + b.x - 1) / b.x, (height + b.y - 1) / b.y, 1);

    #define MOSH_FROM(PREC, SEM, WORD)                                               \
        { fromNV12Kernel<PREC, SEM, WORD><<<g, b, 0, stream>>>(nv12, pitch, out, width, height); break; }
    PIXIO_DISPATCH_FORMAT(fmt, MOSH_FROM)
    #undef MOSH_FROM

    PS_CUDA_CHECK_LAUNCH(outError);
    return cudaSuccess;
}

} // namespace mosh
