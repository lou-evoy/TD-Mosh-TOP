#ifndef MOSH_NVENC_H
#define MOSH_NVENC_H

#include <cuda.h>
#include <nvEncodeAPI.h>
#include <cstdint>
#include <vector>

namespace mosh {

struct EncoderConfig
{
    int  width  = 0;
    int  height = 0;
    int  qp     = 23;
    bool cabac  = true;
    int  fpsNum = 60;
    int  fpsDen = 1;
};

struct EncoderCaps
{
    int meOnly    = 0;
    int cabac     = 0;
    int widthMin  = 0;
    int heightMin = 0;
    int widthMax  = 0;
    int heightMax = 0;
};

// Picks the encode size for an input and a power-of-two scale, walking the scale until
// it lands inside what the encoder accepts. Both bounds are real: this card reports a
// 145x49 minimum as well as a 4096 maximum, and 2160/16 falls under the minimum.
void encodeSize(int inW, int inH, int shift, const EncoderCaps& caps,
                int* outW, int* outH, bool* outAdjusted);

// One NVENC session, configured for splicing: IPPP with no B-frames, constant QP,
// infinite GOP with IDRs only when we ask, a single reference frame, and SPS/PPS kept
// out of the stream so both encoders can share one header.
class NvEnc
{
public:
    NvEnc() = default;
    ~NvEnc();

    NvEnc(const NvEnc&) = delete;
    NvEnc& operator=(const NvEnc&) = delete;

    bool open(CUcontext ctx, const EncoderConfig& cfg, const char** outError);
    void close();
    bool isOpen() const { return myEncoder != nullptr; }

    const EncoderConfig& config() const { return myConfig; }
    const EncoderCaps&   caps() const { return myCaps; }

    // NV12 staging buffer this session encodes from. Owned here so the NVENC
    // registration lives exactly as long as the pointer does.
    uint8_t* inputBuffer() const { return myInput; }
    int      inputPitch() const { return myPitch; }
    size_t   inputBytes() const { return (size_t)myPitch * myConfig.height * 3 / 2; }

    bool encode(bool forceIDR, std::vector<uint8_t>& out, const char** outError);
    bool sequenceHeader(std::vector<uint8_t>& out, const char** outError);

    // Reads the caps without keeping a session open, for the startup report.
    static bool probe(CUcontext ctx, EncoderCaps& caps, const char** outError);

private:
    bool loadApi(const char** outError);

    NV_ENCODE_API_FUNCTION_LIST myApi = {};
    void*             myEncoder = nullptr;
    NV_ENC_OUTPUT_PTR myBitstream = nullptr;
    NV_ENC_REGISTERED_PTR myRegistered = nullptr;
    uint8_t*          myInput = nullptr;
    int               myPitch = 0;
    EncoderConfig     myConfig;
    EncoderCaps       myCaps;
    uint32_t          myFrameIndex = 0;
};

} // namespace mosh

#endif
