#include "NvEnc.h"

#include <cuda_runtime.h>
#include <cstdio>
#include <cstring>

namespace mosh {

namespace {

char* messageBuffer()
{
    static char buf[512];
    return buf;
}

void fail(const char** outError, const char* what, NVENCSTATUS st)
{
    char* buf = messageBuffer();
    snprintf(buf, 512, "NVENC: %s failed (status %d)", what, (int)st);
    if (outError) *outError = buf;
}

int queryCap(NV_ENCODE_API_FUNCTION_LIST& api, void* enc, NV_ENC_CAPS which)
{
    NV_ENC_CAPS_PARAM p = {};
    p.version = NV_ENC_CAPS_PARAM_VER;
    p.capsToQuery = which;
    int v = 0;
    if (api.nvEncGetEncodeCaps(enc, NV_ENC_CODEC_H264_GUID, &p, &v) != NV_ENC_SUCCESS)
        return -1;
    return v;
}

bool createApi(NV_ENCODE_API_FUNCTION_LIST& api, const char** outError)
{
    uint32_t driverMax = 0;
    if (NvEncodeAPIGetMaxSupportedVersion(&driverMax) != NV_ENC_SUCCESS)
    {
        if (outError) *outError = "NVENC: no encoder driver present.";
        return false;
    }
    const uint32_t needed = (NVENCAPI_MAJOR_VERSION << 4) | NVENCAPI_MINOR_VERSION;
    if (driverMax < needed)
    {
        char* buf = messageBuffer();
        snprintf(buf, 512,
                 "NVENC: driver supports API %u.%u but this build needs %u.%u. Update the "
                 "NVIDIA driver.",
                 driverMax >> 4, driverMax & 0xf,
                 NVENCAPI_MAJOR_VERSION, NVENCAPI_MINOR_VERSION);
        if (outError) *outError = buf;
        return false;
    }

    memset(&api, 0, sizeof(api));
    api.version = NV_ENCODE_API_FUNCTION_LIST_VER;
    const NVENCSTATUS st = NvEncodeAPICreateInstance(&api);
    if (st != NV_ENC_SUCCESS)
    {
        fail(outError, "NvEncodeAPICreateInstance", st);
        return false;
    }
    return true;
}

bool openSession(NV_ENCODE_API_FUNCTION_LIST& api, CUcontext ctx, void** enc,
                 const char** outError)
{
    NV_ENC_OPEN_ENCODE_SESSION_EX_PARAMS s = {};
    s.version    = NV_ENC_OPEN_ENCODE_SESSION_EX_PARAMS_VER;
    s.deviceType = NV_ENC_DEVICE_TYPE_CUDA;
    s.device     = ctx;
    s.apiVersion = NVENCAPI_VERSION;
    const NVENCSTATUS st = api.nvEncOpenEncodeSessionEx(&s, enc);
    if (st != NV_ENC_SUCCESS)
    {
        if (st == NV_ENC_ERR_OUT_OF_MEMORY)
            *outError = "NVENC: no encoder session available. Another application may be "
                        "using all of them.";
        else
            fail(outError, "nvEncOpenEncodeSessionEx", st);
        return false;
    }
    return true;
}

} // namespace

void encodeSize(int inW, int inH, int shift, const EncoderCaps& caps,
                int* outW, int* outH, bool* outAdjusted)
{
    const int capW = caps.widthMax  > 0 ? caps.widthMax  : 4096;
    const int capH = caps.heightMax > 0 ? caps.heightMax : 4096;
    const int minW = caps.widthMin  > 0 ? caps.widthMin  : 160;
    const int minH = caps.heightMin > 0 ? caps.heightMin : 64;

    int eff = (shift < 0) ? 0 : shift;
    int w = 0, h = 0;
    bool adjusted = false;
    for (;;)
    {
        w = (inW >> eff) & ~1;
        h = (inH >> eff) & ~1;
        if (w > capW || h > capH)
        {
            if (eff >= 8) break;
            ++eff; adjusted = true; continue;
        }
        if ((w < minW || h < minH) && eff > 0)
        {
            --eff; adjusted = true; continue;
        }
        break;
    }
    if (w < minW) { w = (minW + 1) & ~1; adjusted = true; }
    if (h < minH) { h = (minH + 1) & ~1; adjusted = true; }

    if (outW) *outW = w;
    if (outH) *outH = h;
    if (outAdjusted) *outAdjusted = adjusted;
}

bool NvEnc::probe(CUcontext ctx, EncoderCaps& caps, const char** outError)
{
    NV_ENCODE_API_FUNCTION_LIST api = {};
    if (!createApi(api, outError)) return false;
    void* enc = nullptr;
    if (!openSession(api, ctx, &enc, outError)) return false;

    caps.meOnly    = queryCap(api, enc, NV_ENC_CAPS_SUPPORT_MEONLY_MODE);
    caps.cabac     = queryCap(api, enc, NV_ENC_CAPS_SUPPORT_CABAC);
    caps.widthMin  = queryCap(api, enc, NV_ENC_CAPS_WIDTH_MIN);
    caps.heightMin = queryCap(api, enc, NV_ENC_CAPS_HEIGHT_MIN);
    caps.widthMax  = queryCap(api, enc, NV_ENC_CAPS_WIDTH_MAX);
    caps.heightMax = queryCap(api, enc, NV_ENC_CAPS_HEIGHT_MAX);

    api.nvEncDestroyEncoder(enc);
    return true;
}

NvEnc::~NvEnc()
{
    close();
}

void NvEnc::close()
{
    if (myEncoder)
    {
        if (myRegistered) myApi.nvEncUnregisterResource(myEncoder, myRegistered);
        if (myBitstream)  myApi.nvEncDestroyBitstreamBuffer(myEncoder, myBitstream);
        myApi.nvEncDestroyEncoder(myEncoder);
    }
    myRegistered = nullptr;
    myBitstream = nullptr;
    myEncoder = nullptr;
    if (myInput) { cudaFree(myInput); myInput = nullptr; }
    myPitch = 0;
    myFrameIndex = 0;
}

bool NvEnc::open(CUcontext ctx, const EncoderConfig& cfg, const char** outError)
{
    close();
    if (outError) *outError = nullptr;
    myConfig = cfg;

    if (cfg.width <= 0 || cfg.height <= 0)
    {
        if (outError) *outError = "NVENC: zero-sized frame.";
        return false;
    }

    if (!createApi(myApi, outError)) return false;
    if (!openSession(myApi, ctx, &myEncoder, outError)) { myEncoder = nullptr; return false; }

    myCaps.meOnly    = queryCap(myApi, myEncoder, NV_ENC_CAPS_SUPPORT_MEONLY_MODE);
    myCaps.cabac     = queryCap(myApi, myEncoder, NV_ENC_CAPS_SUPPORT_CABAC);
    myCaps.widthMin  = queryCap(myApi, myEncoder, NV_ENC_CAPS_WIDTH_MIN);
    myCaps.heightMin = queryCap(myApi, myEncoder, NV_ENC_CAPS_HEIGHT_MIN);
    myCaps.widthMax  = queryCap(myApi, myEncoder, NV_ENC_CAPS_WIDTH_MAX);
    myCaps.heightMax = queryCap(myApi, myEncoder, NV_ENC_CAPS_HEIGHT_MAX);

    if (myCaps.widthMin > 0 && (cfg.width < myCaps.widthMin || cfg.height < myCaps.heightMin))
    {
        char* buf = messageBuffer();
        snprintf(buf, 512,
                 "NVENC: %dx%d is below the encoder minimum of %dx%d.",
                 cfg.width, cfg.height, myCaps.widthMin, myCaps.heightMin);
        if (outError) *outError = buf;
        close();
        return false;
    }

    if (myCaps.widthMax > 0 && (cfg.width > myCaps.widthMax || cfg.height > myCaps.heightMax))
    {
        char* buf = messageBuffer();
        snprintf(buf, 512,
                 "NVENC: %dx%d exceeds the encoder maximum of %dx%d. Lower the encode resolution.",
                 cfg.width, cfg.height, myCaps.widthMax, myCaps.heightMax);
        if (outError) *outError = buf;
        close();
        return false;
    }

    NV_ENC_PRESET_CONFIG preset = {};
    preset.version = NV_ENC_PRESET_CONFIG_VER;
    preset.presetCfg.version = NV_ENC_CONFIG_VER;
    NVENCSTATUS st = myApi.nvEncGetEncodePresetConfigEx(
        myEncoder, NV_ENC_CODEC_H264_GUID, NV_ENC_PRESET_P1_GUID,
        NV_ENC_TUNING_INFO_ULTRA_LOW_LATENCY, &preset);
    if (st != NV_ENC_SUCCESS) { fail(outError, "nvEncGetEncodePresetConfigEx", st); close(); return false; }

    NV_ENC_CONFIG enc = preset.presetCfg;
    enc.version = NV_ENC_CONFIG_VER;
    enc.profileGUID = NV_ENC_H264_PROFILE_HIGH_GUID;
    enc.frameFieldMode = NV_ENC_PARAMS_FRAME_FIELD_MODE_FRAME;

    // IPPP: a P for every frame and never a B, so the reference chain stays predictable
    // when frames get dropped or spliced.
    enc.gopLength = NVENC_INFINITE_GOPLENGTH;
    enc.frameIntervalP = 1;

    enc.rcParams.version = NV_ENC_RC_PARAMS_VER;
    enc.rcParams.rateControlMode = NV_ENC_PARAMS_RC_CONSTQP;
    enc.rcParams.constQP.qpIntra = (uint32_t)cfg.qp;
    enc.rcParams.constQP.qpInterP = (uint32_t)cfg.qp;
    enc.rcParams.constQP.qpInterB = (uint32_t)cfg.qp;
    enc.rcParams.enableAQ = 0;
    enc.rcParams.enableLookahead = 0;
    enc.rcParams.multiPass = NV_ENC_MULTI_PASS_DISABLED;

    NV_ENC_CONFIG_H264& h264 = enc.encodeCodecConfig.h264Config;
    h264.idrPeriod = NVENC_INFINITE_GOPLENGTH;
    h264.maxNumRefFrames = 1;
    h264.entropyCodingMode = cfg.cabac ? NV_ENC_H264_ENTROPY_CODING_MODE_CABAC
                                       : NV_ENC_H264_ENTROPY_CODING_MODE_CAVLC;
    h264.outputAUD = 0;
    // SPS/PPS comes from sequenceHeader() once instead of riding along with every IDR, so
    // two identically configured sessions can share a single header when spliced.
    h264.disableSPSPPS = 1;
    h264.repeatSPSPPS = 0;
    h264.sliceMode = 0;
    h264.sliceModeData = 0;

    h264.h264VUIParameters.videoSignalTypePresentFlag = 1;
    h264.h264VUIParameters.videoFullRangeFlag = 1;
    h264.h264VUIParameters.colourDescriptionPresentFlag = 1;
    h264.h264VUIParameters.colourPrimaries = NV_ENC_VUI_COLOR_PRIMARIES_BT709;
    h264.h264VUIParameters.transferCharacteristics = NV_ENC_VUI_TRANSFER_CHARACTERISTIC_BT709;
    h264.h264VUIParameters.colourMatrix = NV_ENC_VUI_MATRIX_COEFFS_BT709;

    NV_ENC_INITIALIZE_PARAMS init = {};
    init.version = NV_ENC_INITIALIZE_PARAMS_VER;
    init.encodeGUID = NV_ENC_CODEC_H264_GUID;
    init.presetGUID = NV_ENC_PRESET_P1_GUID;
    init.tuningInfo = NV_ENC_TUNING_INFO_ULTRA_LOW_LATENCY;
    init.encodeWidth = (uint32_t)cfg.width;
    init.encodeHeight = (uint32_t)cfg.height;
    init.darWidth = (uint32_t)cfg.width;
    init.darHeight = (uint32_t)cfg.height;
    init.maxEncodeWidth = (uint32_t)cfg.width;
    init.maxEncodeHeight = (uint32_t)cfg.height;
    init.frameRateNum = (uint32_t)cfg.fpsNum;
    init.frameRateDen = (uint32_t)cfg.fpsDen;
    init.enablePTD = 1;
    init.encodeConfig = &enc;

    st = myApi.nvEncInitializeEncoder(myEncoder, &init);
    if (st != NV_ENC_SUCCESS) { fail(outError, "nvEncInitializeEncoder", st); close(); return false; }

    myPitch = (cfg.width + 255) & ~255;
    const size_t bytes = (size_t)myPitch * cfg.height * 3 / 2;
    if (cudaMalloc((void**)&myInput, bytes) != cudaSuccess)
    {
        if (outError) *outError = "NVENC: could not allocate the NV12 staging buffer.";
        close();
        return false;
    }
    cudaMemset(myInput, 0, bytes);

    NV_ENC_REGISTER_RESOURCE reg = {};
    reg.version = NV_ENC_REGISTER_RESOURCE_VER;
    reg.resourceType = NV_ENC_INPUT_RESOURCE_TYPE_CUDADEVICEPTR;
    reg.width = (uint32_t)cfg.width;
    reg.height = (uint32_t)cfg.height;
    reg.pitch = (uint32_t)myPitch;
    reg.resourceToRegister = myInput;
    reg.bufferFormat = NV_ENC_BUFFER_FORMAT_NV12;
    reg.bufferUsage = NV_ENC_INPUT_IMAGE;
    st = myApi.nvEncRegisterResource(myEncoder, &reg);
    if (st != NV_ENC_SUCCESS) { fail(outError, "nvEncRegisterResource", st); close(); return false; }
    myRegistered = reg.registeredResource;

    NV_ENC_CREATE_BITSTREAM_BUFFER bs = {};
    bs.version = NV_ENC_CREATE_BITSTREAM_BUFFER_VER;
    st = myApi.nvEncCreateBitstreamBuffer(myEncoder, &bs);
    if (st != NV_ENC_SUCCESS) { fail(outError, "nvEncCreateBitstreamBuffer", st); close(); return false; }
    myBitstream = bs.bitstreamBuffer;

    return true;
}

bool NvEnc::sequenceHeader(std::vector<uint8_t>& out, const char** outError)
{
    if (!myEncoder) return false;
    out.resize(1024);
    uint32_t written = 0;
    NV_ENC_SEQUENCE_PARAM_PAYLOAD p = {};
    p.version = NV_ENC_SEQUENCE_PARAM_PAYLOAD_VER;
    p.inBufferSize = (uint32_t)out.size();
    p.spsppsBuffer = out.data();
    p.outSPSPPSPayloadSize = &written;
    const NVENCSTATUS st = myApi.nvEncGetSequenceParams(myEncoder, &p);
    if (st != NV_ENC_SUCCESS) { fail(outError, "nvEncGetSequenceParams", st); out.clear(); return false; }
    out.resize(written);
    return true;
}

bool NvEnc::encode(bool forceIDR, std::vector<uint8_t>& out, const char** outError)
{
    if (!myEncoder)
    {
        if (outError) *outError = "NVENC: encode called with no session.";
        return false;
    }

    NV_ENC_MAP_INPUT_RESOURCE map = {};
    map.version = NV_ENC_MAP_INPUT_RESOURCE_VER;
    map.registeredResource = myRegistered;
    NVENCSTATUS st = myApi.nvEncMapInputResource(myEncoder, &map);
    if (st != NV_ENC_SUCCESS) { fail(outError, "nvEncMapInputResource", st); return false; }

    NV_ENC_PIC_PARAMS pic = {};
    pic.version = NV_ENC_PIC_PARAMS_VER;
    pic.inputBuffer = map.mappedResource;
    pic.bufferFmt = map.mappedBufferFmt;
    pic.inputWidth = (uint32_t)myConfig.width;
    pic.inputHeight = (uint32_t)myConfig.height;
    pic.inputPitch = (uint32_t)myPitch;
    pic.outputBitstream = myBitstream;
    pic.pictureStruct = NV_ENC_PIC_STRUCT_FRAME;
    pic.frameIdx = myFrameIndex;
    pic.inputTimeStamp = myFrameIndex;
    if (forceIDR || myFrameIndex == 0)
        pic.encodePicFlags = NV_ENC_PIC_FLAG_FORCEIDR;

    st = myApi.nvEncEncodePicture(myEncoder, &pic);
    myApi.nvEncUnmapInputResource(myEncoder, map.mappedResource);
    if (st != NV_ENC_SUCCESS && st != NV_ENC_ERR_NEED_MORE_INPUT)
    {
        fail(outError, "nvEncEncodePicture", st);
        return false;
    }
    myFrameIndex++;
    if (st == NV_ENC_ERR_NEED_MORE_INPUT)
    {
        out.clear();
        return true;
    }

    NV_ENC_LOCK_BITSTREAM lock = {};
    lock.version = NV_ENC_LOCK_BITSTREAM_VER;
    lock.outputBitstream = myBitstream;
    lock.doNotWait = 0;
    st = myApi.nvEncLockBitstream(myEncoder, &lock);
    if (st != NV_ENC_SUCCESS) { fail(outError, "nvEncLockBitstream", st); return false; }

    const uint8_t* src = (const uint8_t*)lock.bitstreamBufferPtr;
    out.assign(src, src + lock.bitstreamSizeInBytes);
    myApi.nvEncUnlockBitstream(myEncoder, myBitstream);
    return true;
}

} // namespace mosh
