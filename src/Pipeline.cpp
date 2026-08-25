#include "Pipeline.h"

#include <chrono>
#include <cstring>

namespace mosh {

Pipeline::~Pipeline()
{
    close();
}

bool Pipeline::open(CUcontext ctx, const EncoderConfig& cfg, const char** outError)
{
    close();
    myCtx = ctx;

    if (!myEncoder.open(ctx, cfg, outError)) return false;
    if (!myEncoder.sequenceHeader(myHeader, outError)) { myEncoder.close(); return false; }
    if (!myDecoder.open(ctx, cfg.width, cfg.height, outError)) { myEncoder.close(); return false; }

    mySlotPitch = (cfg.width + 255) & ~255;
    mySlotBytes = (size_t)mySlotPitch * cfg.height * 3 / 2;
    for (int i = 0; i < 2; ++i)
    {
        if (cudaMalloc((void**)&mySlot[i], mySlotBytes) != cudaSuccess)
        {
            if (outError) *outError = "Pipeline: could not allocate the decoded frame slots.";
            close();
            return false;
        }
        cudaMemset(mySlot[i], 0, mySlotBytes);
        cudaEventCreateWithFlags(&myReadEvent[i], cudaEventDisableTiming);
    }
    cudaEventCreateWithFlags(&myStagedEvent, cudaEventDisableTiming);

    myPublished.store(-1);
    myWriteSlot = 0;
    myFramesIn.store(0);
    myFramesOut.store(0);
    myDropped.store(0);
    myStepMs.store(0.0);
    myRing.setCapacity(120);

    const char* e = nullptr;
    myDecoder.submit(myHeader.data(), myHeader.size(), &e);

    if (myAsync) startWorker();
    return true;
}

void Pipeline::close()
{
    stopWorker();
    myDecoder.close();
    myEncoder.close();
    myRing.clear();
    myHeader.clear();
    for (int i = 0; i < 2; ++i)
    {
        if (mySlot[i]) { cudaFree(mySlot[i]); mySlot[i] = nullptr; }
        if (myReadEvent[i]) { cudaEventDestroy(myReadEvent[i]); myReadEvent[i] = nullptr; }
    }
    if (myStagedEvent) { cudaEventDestroy(myStagedEvent); myStagedEvent = nullptr; }
    mySlotPitch = 0;
    mySlotBytes = 0;
    myPublished.store(-1);
    myWriteSlot = 0;
}

void Pipeline::setAsync(bool async)
{
    if (async == myAsync) return;
    stopWorker();
    myAsync = async;
    if (myAsync && isOpen()) startWorker();
}

void Pipeline::startWorker()
{
    if (myWorker.joinable()) return;
    myQuit.store(false);
    myWork.store(false);
    myWorker = std::thread(&Pipeline::workerLoop, this);
}

void Pipeline::stopWorker()
{
    if (!myWorker.joinable()) return;
    {
        std::lock_guard<std::mutex> lock(myMutex);
        myQuit.store(true);
        myWork.store(true);
    }
    myCv.notify_all();
    myWorker.join();
    myBusy.store(false);
}

void Pipeline::workerLoop()
{
    // NVENC and NVDEC need the context current on whichever thread calls them.
    cuCtxSetCurrent(myCtx);
    for (;;)
    {
        {
            std::unique_lock<std::mutex> lock(myMutex);
            myCv.wait(lock, [this] { return myWork.load(); });
            myWork.store(false);
        }
        if (myQuit.load()) break;
        runStep();
        myBusy.store(false, std::memory_order_release);
    }
}

void Pipeline::runStep()
{
    using Clk = std::chrono::steady_clock;
    const auto t0 = Clk::now();

    // The conversion that filled the staging buffer was enqueued on the cook thread's
    // stream; wait for that and nothing else before reading it.
    if (myStagedEvent) cudaEventSynchronize(myStagedEvent);

    const char* e = nullptr;
    if (!myEncoder.encode(false, myBits, &e) || myBits.empty())
        return;

    splitAnnexB(myBits.data(), myBits.size(), 0, myFramesIn.load(), myNals);
    myRing.push(std::move(myNals));
    myNals.clear();
    myFramesIn.fetch_add(1);

    // Decode into the slot the cook thread is not reading, after its read has finished.
    const int slot = myWriteSlot;
    if (myReadEvent[slot]) cudaEventSynchronize(myReadEvent[slot]);
    myDecoder.setDestination(mySlot[slot], mySlotPitch);

    const int64_t before = myDecoder.framesDecoded();
    myDecoder.submit(myBits.data(), myBits.size(), &e);
    if (myDecoder.framesDecoded() > before)
    {
        myPublished.store(slot, std::memory_order_release);
        myWriteSlot = 1 - slot;
        myFramesOut.fetch_add(1);
    }

    const auto t1 = Clk::now();
    const double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    const double prev = myStepMs.load();
    myStepMs.store(prev == 0.0 ? ms : (prev * 0.9 + ms * 0.1));
}

void Pipeline::submit(cudaStream_t stream, const char** outError)
{
    if (!isOpen()) return;
    if (outError) *outError = nullptr;

    if (myStagedEvent) cudaEventRecord(myStagedEvent, stream);

    if (!myAsync)
    {
        runStep();
        return;
    }

    if (myBusy.load(std::memory_order_acquire))
    {
        myDropped.fetch_add(1);
        return;
    }
    myBusy.store(true, std::memory_order_release);
    {
        std::lock_guard<std::mutex> lock(myMutex);
        myWork.store(true);
    }
    myCv.notify_one();
}

const uint8_t* Pipeline::output(int* pitch) const
{
    const int slot = myPublished.load(std::memory_order_acquire);
    if (slot < 0) return nullptr;
    if (pitch) *pitch = mySlotPitch;
    return mySlot[slot];
}

void Pipeline::outputRead(cudaStream_t stream)
{
    const int slot = myPublished.load(std::memory_order_acquire);
    if (slot >= 0 && myReadEvent[slot])
        cudaEventRecord(myReadEvent[slot], stream);
}

} // namespace mosh
