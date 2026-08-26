#ifndef MOSH_VECTOR_PATH_H
#define MOSH_VECTOR_PATH_H

#include "NvMotion.h"
#include "PixelIO.h"

#include <cuda_runtime.h>
#include <cstdint>

namespace mosh {

struct VectorParams
{
    // Whose motion drives the warp. The fields are averaged, so this is continuous.
    float source  = 0.0f;

    // Whose pixels are fed back in. Separate from source on purpose: motion from input 2
    // over input 1's pixels is a different look from crossfading to input 2, and both are
    // worth having.
    float content = 0.0f;

    // How far the picture may drift from what the inputs actually show. Motion
    // compensation with no residual is lossy, so with nothing fed back the canvas
    // degrades without bound. This is the correction, and at 0 there is no effect at all.
    float mosh    = 0.0f;

    float scale   = 1.0f;
    bool  reset   = false;
};

// The Vector path. Motion is extracted as numbers and applied as displacement, so the
// two fields can be averaged and the colour never moves between inputs: input 2's motion
// pushes input 1's pixels around, which is what the bitstream path cannot do because its
// P-frames carry a residual correction alongside their vectors.
class VectorPath
{
public:
    VectorPath() = default;
    ~VectorPath();

    VectorPath(const VectorPath&) = delete;
    VectorPath& operator=(const VectorPath&) = delete;

    bool open(CUcontext ctx, int width, int height, const char** outError);
    void close();
    bool isOpen() const { return myMotion[0].isOpen(); }
    int  width() const { return myWidth; }
    int  height() const { return myHeight; }

    // Inside the CUDA bracket: warps the canvas with the field measured last cook and
    // writes the result, then stages this cook's frames for measurement.
    cudaError_t render(cudaSurfaceObject_t in1, int in1W, int in1H,
                       cudaSurfaceObject_t in2, int in2W, int in2H,
                       cudaSurfaceObject_t out, int dstW, int dstH,
                       const pixio::Format& fmt, const VectorParams& p,
                       cudaStream_t stream, const char** outError);

    // Outside the bracket, because locking the vector buffer blocks the caller.
    bool measure(bool haveInput2, const VectorParams& p, cudaStream_t stream,
                 const char** outError);

    int64_t frames() const { return myFrames; }
    const float2* field() const { return myField; }
    int blocksX() const { return myMotion[0].blocksX(); }
    int blocksY() const { return myMotion[0].blocksY(); }

private:
    NvMotion myMotion[2];
    CUcontext myCtx = nullptr;

    int myWidth = 0;
    int myHeight = 0;

    float4* myCanvas[2] = { nullptr, nullptr };
    int     myRead = 0;
    bool    mySeeded = false;

    float2* myField = nullptr;      // blended, in pixels
    int     myMeasures = 0;
    bool    myFieldValid = false;
    int64_t myFrames = 0;
};

} // namespace mosh

#endif
