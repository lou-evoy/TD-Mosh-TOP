#ifndef MOSH_CUDA_H
#define MOSH_CUDA_H

#include "cuda_runtime.h"
#include "PixelIO.h"
#include <cstdint>

namespace mosh {

enum class Source : int32_t
{
    Input1 = 0,
    Input2 = 1,
};

struct BlitParams
{
    int32_t       width  = 0;
    int32_t       height = 0;
    pixio::Format fmt;
    Source        source = Source::Input1;
};

cudaError_t blit(cudaSurfaceObject_t in1,
                 cudaSurfaceObject_t in2,
                 cudaSurfaceObject_t out,
                 const BlitParams& p,
                 cudaStream_t stream,
                 const char** outError);

// NV12 is what NVENC and NVDEC speak: a full-resolution Y plane followed by a
// half-resolution plane of interleaved U and V. Full-range BT.709 both ways, so the
// pair round trips without a range squeeze on top of the codec's own loss.
cudaError_t rgbaToNV12(cudaSurfaceObject_t in,
                       uint8_t* nv12, int pitch,
                       int width, int height,
                       const pixio::Format& fmt,
                       cudaStream_t stream,
                       const char** outError);

cudaError_t nv12ToRGBA(const uint8_t* nv12, int pitch,
                       cudaSurfaceObject_t out,
                       int width, int height,
                       const pixio::Format& fmt,
                       cudaStream_t stream,
                       const char** outError);

} // namespace mosh

#endif
