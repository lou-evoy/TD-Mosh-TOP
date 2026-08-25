#include "NvMotion.h"

#include <cuda_runtime.h>
#include <cstdio>
#include <cstring>

namespace mosh {

namespace {

char* motionMessage()
{
    static char buf[512];
    return buf;
}

void fail(const char** outError, const char* what, NVENCSTATUS st)
{
    char* buf = motionMessage();
    snprintf(buf, 512, "NVENC motion estimation: %s failed (status %d)", what, (int)st);
    if (outError) *outError = buf;
}

} // namespace

NvMotion::~NvMotion()
{
    close();
}

void NvMotion::close()
{
    if (myEncoder)
    {
        if (myRegCur) myApi.nvEncUnregisterResource(myEncoder, myRegCur);
        if (myRegRef) myApi.nvEncUnregisterResource(myEncoder, myRegRef);
        if (myMvBuffer) myApi.nvEncDestroyMVBuffer(myEncoder, myMvBuffer);
        myApi.nvEncDestroyEncoder(myEncoder);
    }
    myRegCur = myRegRef = nullptr;
    myMvBuffer = nullptr;
    myEncoder = nullptr;
    if (myCur) { cudaFree(myCur); myCur = nullptr; }
    if (myRef) { cudaFree(myRef); myRef = nullptr; }
    if (myDeviceField) { cudaFree(myDeviceField); myDeviceField = nullptr; }
    myHostField.clear();
    myPitch = myWidth = myHeight = 0;
    myMbX = myMbY = myBlocksX = myBlocksY = 0;
    myFrames = 0;
}

bool NvMotion::open(CUcontext ctx, int width, int height, const char** outError)
{
    close();
    if (outError) *outError = nullptr;
    myWidth = width;
    myHeight = height;

    memset(&myApi, 0, sizeof(myApi));
    myApi.version = NV_ENCODE_API_FUNCTION_LIST_VER;
    NVENCSTATUS st = NvEncodeAPICreateInstance(&myApi);
    if (st != NV_ENC_SUCCESS) { fail(outError, "NvEncodeAPICreateInstance", st); return false; }

    NV_ENC_OPEN_ENCODE_SESSION_EX_PARAMS s = {};
    s.version = NV_ENC_OPEN_ENCODE_SESSION_EX_PARAMS_VER;
    s.deviceType = NV_ENC_DEVICE_TYPE_CUDA;
    s.device = ctx;
    s.apiVersion = NVENCAPI_VERSION;
    st = myApi.nvEncOpenEncodeSessionEx(&s, &myEncoder);
    if (st != NV_ENC_SUCCESS) { myEncoder = nullptr; fail(outError, "OpenEncodeSessionEx", st); return false; }

    NV_ENC_CAPS_PARAM cp = {};
    cp.version = NV_ENC_CAPS_PARAM_VER;
    cp.capsToQuery = NV_ENC_CAPS_SUPPORT_MEONLY_MODE;
    int meOnly = 0;
    myApi.nvEncGetEncodeCaps(myEncoder, NV_ENC_CODEC_H264_GUID, &cp, &meOnly);
    if (meOnly < 1)
    {
        if (outError)
            *outError = "This GPU has no motion estimation only mode, so the Vector path "
                        "is unavailable here. Use the Bitstream path.";
        close();
        return false;
    }

    // ME-only mode has its own codec config in the union. A preset fills h264Config
    // instead, and handing that over is what makes initialisation refuse.
    NV_ENC_CONFIG cfg = {};
    cfg.version = NV_ENC_CONFIG_VER;
    cfg.profileGUID = NV_ENC_H264_PROFILE_HIGH_GUID;
    cfg.gopLength = NVENC_INFINITE_GOPLENGTH;
    cfg.frameIntervalP = 1;
    cfg.frameFieldMode = NV_ENC_PARAMS_FRAME_FIELD_MODE_FRAME;
    cfg.rcParams.version = NV_ENC_RC_PARAMS_VER;
    cfg.rcParams.rateControlMode = NV_ENC_PARAMS_RC_CONSTQP;
    cfg.rcParams.constQP.qpIntra = 26;
    cfg.rcParams.constQP.qpInterP = 26;
    cfg.rcParams.multiPass = NV_ENC_MULTI_PASS_DISABLED;
    // Every partition size left enabled, so a moving region reports 8x8 detail rather
    // than one vector for the whole macroblock.
    cfg.encodeCodecConfig.h264MeOnlyConfig.disablePartition16x16 = 0;
    cfg.encodeCodecConfig.h264MeOnlyConfig.disablePartition8x16 = 0;
    cfg.encodeCodecConfig.h264MeOnlyConfig.disablePartition16x8 = 0;
    cfg.encodeCodecConfig.h264MeOnlyConfig.disablePartition8x8 = 0;
    cfg.encodeCodecConfig.h264MeOnlyConfig.disableIntraSearch = 0;
    cfg.encodeCodecConfig.h264MeOnlyConfig.bStereoEnable = 0;

    NV_ENC_INITIALIZE_PARAMS init = {};
    init.version = NV_ENC_INITIALIZE_PARAMS_VER;
    init.encodeGUID = NV_ENC_CODEC_H264_GUID;
    init.presetGUID = NV_ENC_PRESET_P1_GUID;
    init.encodeWidth = (uint32_t)width;
    init.encodeHeight = (uint32_t)height;
    init.maxEncodeWidth = (uint32_t)width;
    init.maxEncodeHeight = (uint32_t)height;
    init.darWidth = (uint32_t)width;
    init.darHeight = (uint32_t)height;
    init.frameRateNum = 60;
    init.frameRateDen = 1;
    init.enablePTD = 1;
    init.encodeConfig = &cfg;
    init.enableMEOnlyMode = 1;

    st = myApi.nvEncInitializeEncoder(myEncoder, &init);
    if (st != NV_ENC_SUCCESS) { fail(outError, "InitializeEncoder (ME only)", st); close(); return false; }

    myPitch = (width + 255) & ~255;
    const size_t bytes = (size_t)myPitch * height * 3 / 2;
    if (cudaMalloc((void**)&myCur, bytes) != cudaSuccess ||
        cudaMalloc((void**)&myRef, bytes) != cudaSuccess)
    {
        if (outError) *outError = "NVENC motion estimation: could not allocate NV12 buffers.";
        close();
        return false;
    }
    cudaMemset(myCur, 0, bytes);
    cudaMemset(myRef, 0, bytes);

    NV_ENC_REGISTER_RESOURCE reg = {};
    reg.version = NV_ENC_REGISTER_RESOURCE_VER;
    reg.resourceType = NV_ENC_INPUT_RESOURCE_TYPE_CUDADEVICEPTR;
    reg.width = (uint32_t)width;
    reg.height = (uint32_t)height;
    reg.pitch = (uint32_t)myPitch;
    reg.bufferFormat = NV_ENC_BUFFER_FORMAT_NV12;
    reg.bufferUsage = NV_ENC_INPUT_IMAGE;

    reg.resourceToRegister = myCur;
    st = myApi.nvEncRegisterResource(myEncoder, &reg);
    if (st != NV_ENC_SUCCESS) { fail(outError, "RegisterResource (current)", st); close(); return false; }
    myRegCur = reg.registeredResource;

    reg.resourceToRegister = myRef;
    st = myApi.nvEncRegisterResource(myEncoder, &reg);
    if (st != NV_ENC_SUCCESS) { fail(outError, "RegisterResource (reference)", st); close(); return false; }
    myRegRef = reg.registeredResource;

    NV_ENC_CREATE_MV_BUFFER mv = {};
    mv.version = NV_ENC_CREATE_MV_BUFFER_VER;
    st = myApi.nvEncCreateMVBuffer(myEncoder, &mv);
    if (st != NV_ENC_SUCCESS) { fail(outError, "CreateMVBuffer", st); close(); return false; }
    myMvBuffer = mv.mvBuffer;

    myMbX = (width + 15) / 16;
    myMbY = (height + 15) / 16;
    myBlocksX = myMbX * 2;
    myBlocksY = myMbY * 2;
    myHostField.assign((size_t)myBlocksX * myBlocksY * 2, 0);
    if (cudaMalloc((void**)&myDeviceField, myHostField.size() * sizeof(int16_t)) != cudaSuccess)
    {
        if (outError) *outError = "NVENC motion estimation: could not allocate the field.";
        close();
        return false;
    }
    cudaMemset(myDeviceField, 0, myHostField.size() * sizeof(int16_t));
    return true;
}

bool NvMotion::estimate(const char** outError)
{
    if (!myEncoder)
    {
        if (outError) *outError = "NVENC motion estimation: no session.";
        return false;
    }

    NV_ENC_MAP_INPUT_RESOURCE mapCur = {};
    mapCur.version = NV_ENC_MAP_INPUT_RESOURCE_VER;
    mapCur.registeredResource = myRegCur;
    NVENCSTATUS st = myApi.nvEncMapInputResource(myEncoder, &mapCur);
    if (st != NV_ENC_SUCCESS) { fail(outError, "MapInputResource (current)", st); return false; }

    NV_ENC_MAP_INPUT_RESOURCE mapRef = {};
    mapRef.version = NV_ENC_MAP_INPUT_RESOURCE_VER;
    mapRef.registeredResource = myRegRef;
    st = myApi.nvEncMapInputResource(myEncoder, &mapRef);
    if (st != NV_ENC_SUCCESS)
    {
        myApi.nvEncUnmapInputResource(myEncoder, mapCur.mappedResource);
        fail(outError, "MapInputResource (reference)", st);
        return false;
    }

    NV_ENC_MEONLY_PARAMS me = {};
    me.version = NV_ENC_MEONLY_PARAMS_VER;
    me.inputBuffer = mapCur.mappedResource;
    me.referenceFrame = mapRef.mappedResource;
    me.mvBuffer = myMvBuffer;
    me.inputWidth = (uint32_t)myWidth;
    me.inputHeight = (uint32_t)myHeight;
    me.bufferFmt = mapCur.mappedBufferFmt;

    st = myApi.nvEncRunMotionEstimationOnly(myEncoder, &me);
    myApi.nvEncUnmapInputResource(myEncoder, mapCur.mappedResource);
    myApi.nvEncUnmapInputResource(myEncoder, mapRef.mappedResource);
    if (st != NV_ENC_SUCCESS) { fail(outError, "RunMotionEstimationOnly", st); return false; }

    NV_ENC_LOCK_BITSTREAM lock = {};
    lock.version = NV_ENC_LOCK_BITSTREAM_VER;
    lock.outputBitstream = myMvBuffer;
    lock.doNotWait = 0;
    st = myApi.nvEncLockBitstream(myEncoder, &lock);
    if (st != NV_ENC_SUCCESS) { fail(outError, "LockBitstream (mv)", st); return false; }

    // Fan each macroblock record out to one vector per 8x8 block, so a 16x16 or 16x8
    // partition simply repeats its vector across the blocks it covers. Downstream then
    // sees one regular grid instead of four partition shapes.
    const NV_ENC_H264_MV_DATA* mb = (const NV_ENC_H264_MV_DATA*)lock.bitstreamBufferPtr;
    for (int my = 0; my < myMbY; ++my)
        for (int mx = 0; mx < myMbX; ++mx)
        {
            const NV_ENC_H264_MV_DATA& d = mb[(size_t)my * myMbX + mx];
            for (int q = 0; q < 4; ++q)
            {
                int src = q;
                switch (d.partitionType)
                {
                    case 0: src = 0; break;
                    case 2: src = (q >> 1); break;
                    case 3: src = (q & 1); break;
                    default: break;
                }
                const int bx = mx * 2 + (q & 1);
                const int by = my * 2 + (q >> 1);
                const size_t o = ((size_t)by * myBlocksX + bx) * 2;
                myHostField[o + 0] = d.mv[src].mvx;
                myHostField[o + 1] = d.mv[src].mvy;
            }
        }
    myApi.nvEncUnlockBitstream(myEncoder, myMvBuffer);

    cudaMemcpy(myDeviceField, myHostField.data(),
               myHostField.size() * sizeof(int16_t), cudaMemcpyHostToDevice);
    ++myFrames;
    return true;
}

} // namespace mosh
