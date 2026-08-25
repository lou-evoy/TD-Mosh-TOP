#ifndef MOSH_NVMOTION_H
#define MOSH_NVMOTION_H

#include <cuda.h>
#include <nvEncodeAPI.h>
#include <cstdint>
#include <vector>

namespace mosh {

// One NVENC session running motion estimation only: it compares two NV12 frames and
// hands back a motion vector per macroblock without ever producing a bitstream. This is
// what makes the Vector path art-directable, because the vectors arrive as numbers that
// can be scaled and blended, rather than entropy-coded inside a slice.
class NvMotion
{
public:
    NvMotion() = default;
    ~NvMotion();

    NvMotion(const NvMotion&) = delete;
    NvMotion& operator=(const NvMotion&) = delete;

    bool open(CUcontext ctx, int width, int height, const char** outError);
    void close();
    bool isOpen() const { return myEncoder != nullptr; }

    uint8_t* currentBuffer() const { return myCur; }
    uint8_t* referenceBuffer() const { return myRef; }
    int      pitch() const { return myPitch; }
    size_t   bufferBytes() const { return (size_t)myPitch * myHeight * 3 / 2; }

    // Compares referenceBuffer() against currentBuffer(). The field lands in device
    // memory as two int16 per 8x8 block, in quarter-pel units.
    bool estimate(const char** outError);

    const int16_t* deviceField() const { return myDeviceField; }
    int blocksX() const { return myBlocksX; }
    int blocksY() const { return myBlocksY; }
    int64_t frames() const { return myFrames; }

private:
    NV_ENCODE_API_FUNCTION_LIST myApi = {};
    void*                 myEncoder = nullptr;
    NV_ENC_OUTPUT_PTR     myMvBuffer = nullptr;
    NV_ENC_REGISTERED_PTR myRegCur = nullptr;
    NV_ENC_REGISTERED_PTR myRegRef = nullptr;

    uint8_t* myCur = nullptr;
    uint8_t* myRef = nullptr;
    int      myPitch = 0;
    int      myWidth = 0;
    int      myHeight = 0;
    int      myMbX = 0;
    int      myMbY = 0;
    int      myBlocksX = 0;
    int      myBlocksY = 0;
    int64_t  myFrames = 0;

    std::vector<int16_t> myHostField;
    int16_t* myDeviceField = nullptr;
};

} // namespace mosh

#endif
