#ifndef MOSH_NVDEC_H
#define MOSH_NVDEC_H

#include <cuda.h>
#include <nvcuvid.h>
#include <cstdint>
#include <vector>

namespace mosh {

// NVDEC fed raw Annex B. It is strict: a stream that is merely weird usually decodes,
// a stream that is actually corrupt usually does not, which is why the design keeps a
// software decoder around for the corruption controls.
class NvDec
{
public:
    NvDec() = default;
    ~NvDec();

    NvDec(const NvDec&) = delete;
    NvDec& operator=(const NvDec&) = delete;

    bool open(CUcontext ctx, int width, int height, const char** outError);
    void close();
    bool isOpen() const { return myParser != nullptr; }

    // Feeds one access unit. Returns false only on a hard parser failure; a frame that
    // fails to decode counts an error and leaves the last good frame in place.
    bool submit(const uint8_t* data, size_t size, const char** outError);

    // Where decoded frames land. Setting it lets the caller double-buffer without a
    // second copy: the display callback writes straight into the slot it is given.
    void setDestination(uint8_t* dst, int pitch);

    // Most recent decoded frame, NV12 in device memory, or null if nothing has decoded yet.
    const uint8_t* frame() const { return myFrame; }
    int  framePitch() const { return myPitch; }
    int  width() const { return myWidth; }
    int  height() const { return myHeight; }
    int64_t framesDecoded() const { return myDecoded; }
    int64_t errorCount() const { return myErrors; }

private:
    static int CUDAAPI onSequence(void* user, CUVIDEOFORMAT* fmt);
    static int CUDAAPI onDecode(void* user, CUVIDPICPARAMS* pic);
    static int CUDAAPI onDisplay(void* user, CUVIDPARSERDISPINFO* disp);

    bool ensureFrameBuffer();

    bool     myOwnFrame = true;

    CUcontext        myCtx = nullptr;
    CUvideoparser    myParser = nullptr;
    CUvideodecoder   myDecoder = nullptr;
    CUvideoctxlock   myLock = nullptr;

    int      myWidth = 0;
    int      myHeight = 0;
    int      mySurfaceWidth = 0;
    int      mySurfaceHeight = 0;
    uint8_t* myFrame = nullptr;
    int      myPitch = 0;
    int64_t  myDecoded = 0;
    int64_t  myErrors = 0;
};

} // namespace mosh

#endif
