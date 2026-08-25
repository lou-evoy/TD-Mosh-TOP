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
