#ifndef MOSH_PIPELINE_H
#define MOSH_PIPELINE_H

#include "NvEnc.h"
#include "NvDec.h"
#include "NalRing.h"
#include "Scheduler.h"

#include <cuda_runtime.h>
#include <atomic>
#include <condition_variable>
#include <mutex>
#include <thread>

namespace mosh {

// Encode, ring, decode. One implementation, two ways for the cook thread to meet it:
//
//   Sync  - the cook thread runs the step itself and waits for it. Frame locked and
//           reproducible, which is what rendering to disk needs.
//   Async - a worker runs the step. The cook thread stages a frame if the worker is
//           free, otherwise drops it, and always returns immediately.
//
// The step itself is the same code either way; only the rendezvous differs.
class Pipeline
{
public:
    Pipeline() = default;
    ~Pipeline();

    Pipeline(const Pipeline&) = delete;
    Pipeline& operator=(const Pipeline&) = delete;

    bool open(CUcontext ctx, const EncoderConfig& cfg, const char** outError);
    void close();
    bool isOpen() const { return myEncoder[0].isOpen(); }

    void setAsync(bool async);
    bool isAsync() const { return myAsync; }

    // The cook thread converts into these, inside the CUDA bracket. Stream 1 is only
    // encoded when the second input is connected.
    uint8_t* stagingBuffer(int stream) { return myEncoder[stream & 1].inputBuffer(); }
    int      stagingPitch(int stream) const { return myEncoder[stream & 1].inputPitch(); }
    bool     hasStream1() const { return myEncoder[1].isOpen(); }
    void     setStream1Active(bool on) { myStream1Active = on; }

    void setMosh(const MoshParams& p);
    EmitReport lastEmit() const;
    bool headersMatch() const { return myHeadersMatch; }
    bool     canStage() const { return !myBusy.load(std::memory_order_acquire); }

    // Called after the bracket closes. Sync runs the step here; Async hands it over.
    void submit(cudaStream_t stream, const char** outError);

    // Newest decoded frame the cook thread may read, or null.
    const uint8_t* output(int* pitch) const;
    void  outputRead(cudaStream_t stream);

    int64_t framesIn() const { return myFramesIn.load(); }
    int64_t framesOut() const { return myFramesOut.load(); }
    int64_t dropped() const { return myDropped.load(); }
    int64_t decodeErrors() const { return myDecoder.errorCount(); }
    double  stepMs() const { return myStepMs.load(); }
    size_t  ringFrames() const { return myRing.frameCount(); }

private:
    void runStep();
    void workerLoop();
    void startWorker();
    void stopWorker();

    NvEnc   myEncoder[2];
    Scheduler myScheduler;
    NvDec   myDecoder;
    NalRing myRing;

    CUcontext myCtx = nullptr;
    std::vector<uint8_t> myHeader;
    std::vector<uint8_t> myHeader1;
    std::vector<uint8_t> myEmit;
    bool myHeadersMatch = false;
    bool myStream1Active = false;
    MoshParams myMosh;
    EmitReport myReport;
    mutable std::mutex myMoshMutex;
    std::vector<uint8_t> myBits;
    std::vector<Nal>     myNals;

    uint8_t* mySlot[2] = { nullptr, nullptr };
    int      mySlotPitch = 0;
    size_t   mySlotBytes = 0;
    std::atomic<int> myPublished { -1 };
    int      myWriteSlot = 0;

    cudaEvent_t myStagedEvent = nullptr;
    cudaEvent_t myReadEvent[2] = { nullptr, nullptr };

    bool myAsync = false;
    std::thread myWorker;
    std::mutex myMutex;
    std::condition_variable myCv;
    std::atomic<bool> myBusy { false };
    std::atomic<bool> myQuit { false };
    std::atomic<bool> myWork { false };

    std::atomic<int64_t> myFramesIn { 0 };
    std::atomic<int64_t> myFramesOut { 0 };
    std::atomic<int64_t> myDropped { 0 };
    std::atomic<double>  myStepMs { 0.0 };
};

} // namespace mosh

#endif
