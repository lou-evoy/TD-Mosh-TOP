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

    if (!myEncoder[0].open(ctx, cfg, outError)) return false;
    if (!myEncoder[0].sequenceHeader(myHeader, outError)) { close(); return false; }

    // The second session must be configured identically or splicing between them cannot
    // work. Identical configuration should mean an identical header, which is checked
    // rather than assumed.
    const char* e1 = nullptr;
    if (myEncoder[1].open(ctx, cfg, &e1))
    {
        myEncoder[1].sequenceHeader(myHeader1, &e1);
        myHeadersMatch = (myHeader1.size() == myHeader.size()) &&
                         (myHeader.empty() ||
                          memcmp(myHeader1.data(), myHeader.data(), myHeader.size()) == 0);
    }

    if (!myDecoder.open(ctx, cfg.width, cfg.height, outError)) { close(); return false; }
    myScheduler.reset();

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
    myEncoder[0].close();
    myEncoder[1].close();
    myRing.clear();
    myHeader.clear();
    myHeader1.clear();
    myHeadersMatch = false;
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

    MoshParams mosh;
    {
        std::lock_guard<std::mutex> lock(myMoshMutex);
        mosh = myMosh;
    }

    const char* e = nullptr;
    const bool forceIdr = myScheduler.wantIDR(mosh);
    if (forceIdr) myScheduler.noteIdrRequested(mosh.frame);

    std::vector<Nal> frame;
    for (int stream = 0; stream < 2; ++stream)
    {
        if (stream == 1 && !(myStream1Active && myEncoder[1].isOpen())) continue;
        if (!myEncoder[stream].encode(forceIdr, myBits, &e) || myBits.empty()) continue;
        splitAnnexB(myBits.data(), myBits.size(), (uint8_t)stream, mosh.frame, myNals);
        for (Nal& n : myNals) frame.push_back(std::move(n));
        myNals.clear();
    }
    if (frame.empty()) return;

    myRing.push(std::move(frame));
    myFramesIn.fetch_add(1);

    myScheduler.plan(myRing, mosh, myEmit, &myReport);
    if (myEmit.empty()) return;

    // Decode into the slot the cook thread is not reading, after its read has finished.
    const int slot = myWriteSlot;
    if (myReadEvent[slot]) cudaEventSynchronize(myReadEvent[slot]);
    myDecoder.setDestination(mySlot[slot], mySlotPitch);

    const int64_t before = myDecoder.framesDecoded();
    myDecoder.submit(myEmit.data(), myEmit.size(), &e);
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

void Pipeline::setMosh(const MoshParams& p)
{
    std::lock_guard<std::mutex> lock(myMoshMutex);
    myMosh = p;
}

EmitReport Pipeline::lastEmit() const
{
    return myReport;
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
