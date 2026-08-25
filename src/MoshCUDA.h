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

} // namespace mosh

#endif
