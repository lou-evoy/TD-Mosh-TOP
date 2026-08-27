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
// Downscales while converting: the encode size is always the input divided by a power
// of two, so each destination pixel box-averages an exact srcW/encW square.
// chromaFrom, when given, supplies the chroma instead of the input itself, mixed by
// chromaMix: 0 takes all of its chroma, 1 takes all of the input's. Encoding input 2 with
// input 1's chroma is what keeps a splice from dragging colour across. Neutralising the
// chroma instead does not work: a P-frame's intra macroblocks write chroma absolutely
// rather than as a correction, so grey patches appear wherever motion estimation fails,
// become the reference for later frames, and the picture desaturates from there.
cudaError_t rgbaToNV12(cudaSurfaceObject_t in, int srcW, int srcH,
                       uint8_t* nv12, int pitch, int encW, int encH,
                       const pixio::Format& fmt,
                       cudaStream_t stream,
                       const char** outError,
                       cudaSurfaceObject_t chromaFrom = 0,
                       int cfW = 0, int cfH = 0, float chromaMix = 1.0f);

// Upscales back to the full output size with point sampling, so a low encode scale
// stays honestly blocky instead of being smoothed into something the codec never made.
cudaError_t nv12ToRGBA(const uint8_t* nv12, int pitch, int encW, int encH,
                       cudaSurfaceObject_t out, int dstW, int dstH,
                       const pixio::Format& fmt,
                       cudaStream_t stream,
                       const char** outError);

} // namespace mosh

#endif
