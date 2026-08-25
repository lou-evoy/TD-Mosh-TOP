#include "NvDec.h"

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

void fail(const char** outError, const char* what, CUresult r)
{
    char* buf = messageBuffer();
    snprintf(buf, 512, "NVDEC: %s failed (CUresult %d)", what, (int)r);
    if (outError) *outError = buf;
}

} // namespace

NvDec::~NvDec()
{
    close();
}

void NvDec::close()
{
    if (myParser)  { cuvidDestroyVideoParser(myParser); myParser = nullptr; }
    if (myDecoder) { cuvidDestroyDecoder(myDecoder); myDecoder = nullptr; }
    if (myLock)    { cuvidCtxLockDestroy(myLock); myLock = nullptr; }
    if (myFrame && myOwnFrame) cudaFree(myFrame);
    myFrame = nullptr;
    myOwnFrame = true;
    myPitch = 0;
    myWidth = myHeight = mySurfaceWidth = mySurfaceHeight = 0;
    myDecoded = myErrors = 0;
}

bool NvDec::open(CUcontext ctx, int width, int height, const char** outError)
{
    close();
    if (outError) *outError = nullptr;
    myCtx = ctx;
    myWidth = width;
    myHeight = height;

    CUresult r = cuvidCtxLockCreate(&myLock, ctx);
    if (r != CUDA_SUCCESS) { fail(outError, "cuvidCtxLockCreate", r); return false; }

    CUVIDPARSERPARAMS p = {};
    p.CodecType = cudaVideoCodec_H264;
    p.ulMaxNumDecodeSurfaces = 8;
    p.ulMaxDisplayDelay = 0;
    p.pUserData = this;
    p.pfnSequenceCallback = onSequence;
    p.pfnDecodePicture = onDecode;
    p.pfnDisplayPicture = onDisplay;

    r = cuvidCreateVideoParser(&myParser, &p);
    if (r != CUDA_SUCCESS) { fail(outError, "cuvidCreateVideoParser", r); close(); return false; }
    return true;
}

int CUDAAPI NvDec::onSequence(void* user, CUVIDEOFORMAT* fmt)
{
    NvDec* self = (NvDec*)user;
    if (!self || !fmt) return 0;

    const int w = fmt->coded_width;
    const int h = fmt->coded_height;

    if (self->myDecoder)
    {
        if (w == self->mySurfaceWidth && h == self->mySurfaceHeight)
            return 1;
        cuvidDestroyDecoder(self->myDecoder);
        self->myDecoder = nullptr;
    }

    CUVIDDECODECREATEINFO ci = {};
    ci.CodecType = fmt->codec;
    ci.ChromaFormat = fmt->chroma_format;
    ci.OutputFormat = cudaVideoSurfaceFormat_NV12;
    ci.bitDepthMinus8 = fmt->bit_depth_luma_minus8;
    ci.DeinterlaceMode = cudaVideoDeinterlaceMode_Weave;
    ci.ulNumOutputSurfaces = 2;
    ci.ulCreationFlags = cudaVideoCreate_PreferCUVID;
    ci.ulNumDecodeSurfaces = 8;
    ci.ulWidth = w;
    ci.ulHeight = h;
    ci.ulMaxWidth = w;
    ci.ulMaxHeight = h;
    ci.ulTargetWidth = w;
    ci.ulTargetHeight = h;
    ci.vidLock = self->myLock;

    const CUresult r = cuvidCreateDecoder(&self->myDecoder, &ci);
    if (r != CUDA_SUCCESS)
    {
        self->myDecoder = nullptr;
        self->myErrors++;
        return 0;
    }
    self->mySurfaceWidth = w;
    self->mySurfaceHeight = h;
    self->ensureFrameBuffer();
    return 1;
}

int CUDAAPI NvDec::onDecode(void* user, CUVIDPICPARAMS* pic)
{
    NvDec* self = (NvDec*)user;
    if (!self || !self->myDecoder || !pic) return 0;
    if (cuvidDecodePicture(self->myDecoder, pic) != CUDA_SUCCESS)
    {
        self->myErrors++;
        return 1;
    }
    return 1;
}

int CUDAAPI NvDec::onDisplay(void* user, CUVIDPARSERDISPINFO* disp)
{
    NvDec* self = (NvDec*)user;
    if (!self || !self->myDecoder || !disp) return 0;

    CUVIDPROCPARAMS proc = {};
    proc.progressive_frame = disp->progressive_frame;
    proc.top_field_first = disp->top_field_first;
    proc.output_stream = 0;

    CUdeviceptr src = 0;
    unsigned int srcPitch = 0;
    if (cuvidMapVideoFrame(self->myDecoder, disp->picture_index, &src, &srcPitch, &proc)
        != CUDA_SUCCESS)
    {
        self->myErrors++;
        return 1;
    }

    if (self->ensureFrameBuffer() && self->myFrame)
    {
        const int h = self->myHeight;
        cudaMemcpy2D(self->myFrame, self->myPitch, (const void*)src, srcPitch,
                     self->myWidth, h, cudaMemcpyDeviceToDevice);
        cudaMemcpy2D(self->myFrame + (size_t)self->myPitch * h, self->myPitch,
                     (const void*)(src + (size_t)srcPitch * self->mySurfaceHeight), srcPitch,
                     self->myWidth, (h + 1) / 2, cudaMemcpyDeviceToDevice);
        self->myDecoded++;
    }

    cuvidUnmapVideoFrame(self->myDecoder, src);
    return 1;
}

void NvDec::setDestination(uint8_t* dst, int pitch)
{
    if (myOwnFrame && myFrame) cudaFree(myFrame);
    myFrame = dst;
    myPitch = pitch;
    myOwnFrame = false;
}

bool NvDec::ensureFrameBuffer()
{
    if (!myOwnFrame) return myFrame != nullptr;
    if (myWidth <= 0 || myHeight <= 0) return false;
    const int pitch = (myWidth + 255) & ~255;
    if (myFrame && myPitch == pitch) return true;
    if (myFrame) cudaFree(myFrame);
    myPitch = pitch;
    const size_t bytes = (size_t)myPitch * myHeight * 3 / 2;
    if (cudaMalloc((void**)&myFrame, bytes) != cudaSuccess)
    {
        myFrame = nullptr;
        myPitch = 0;
        return false;
    }
    cudaMemset(myFrame, 0, bytes);
    return true;
}

bool NvDec::submit(const uint8_t* data, size_t size, const char** outError)
{
    if (!myParser)
    {
        if (outError) *outError = "NVDEC: submit called with no parser.";
        return false;
    }
    if (!data || size == 0) return true;

    CUVIDSOURCEDATAPACKET pkt = {};
    pkt.payload = data;
    pkt.payload_size = (unsigned long)size;
    pkt.flags = CUVID_PKT_ENDOFPICTURE;

    const CUresult r = cuvidParseVideoData(myParser, &pkt);
    if (r != CUDA_SUCCESS)
    {
        myErrors++;
        fail(outError, "cuvidParseVideoData", r);
        return false;
    }
    return true;
}

} // namespace mosh
