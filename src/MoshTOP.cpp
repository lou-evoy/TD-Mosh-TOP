#include "MoshTOP.h"

#include <cassert>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <algorithm>

static const char* kVersion = "0.3.0";

extern "C"
{

DLLEXPORT void
FillTOPPluginInfo(TOP_PluginInfo* info)
{
    if (!info->setAPIVersion(TOPCPlusPlusAPIVersion))
        return;

    info->executeMode = TOP_ExecuteMode::CUDA;
    info->customOPInfo.supportedOS = OP_OperatingSystemFlagBits::Windows;

    info->customOPInfo.opType->setString("Mosh");
    info->customOPInfo.opLabel->setString("Mosh");
    info->customOPInfo.opIcon->setString("MSH");
    info->customOPInfo.authorName->setString("SAT");
    info->customOPInfo.authorEmail->setString("levoy@sat.qc.ca");

    info->customOPInfo.minInputs = 1;
    info->customOPInfo.maxInputs = 2;

    info->customOPInfo.majorVersion = 0;
    info->customOPInfo.minorVersion = 3;
}

DLLEXPORT TOP_CPlusPlusBase*
CreateTOPInstance(const OP_NodeInfo* info, TOP_Context* context)
{
    return new MoshTOP(info, context);
}

DLLEXPORT void
DestroyTOPInstance(TOP_CPlusPlusBase* instance, TOP_Context* context)
{
    delete (MoshTOP*)instance;
}

}

static void
setupCudaSurface(cudaSurfaceObject_t* surface, cudaArray_t array)
{
    if (*surface)
    {
        cudaDestroySurfaceObject(*surface);
        *surface = 0;
    }
    cudaResourceDesc desc;
    memset(&desc, 0, sizeof(desc));
    desc.resType = cudaResourceTypeArray;
    desc.res.array.array = array;
    cudaCreateSurfaceObject(surface, &desc);
}

static void
appended(OP_ParAppendResult r)
{
    assert(r == OP_ParAppendResult::Success);
    (void)r;
}

MoshTOP::MoshTOP(const OP_NodeInfo* info, TOP_Context* context)
    : myNodeInfo(info)
    , myContext(context)
    , myStream(0)
    , myInput1Surface(0)
    , myInput2Surface(0)
    , myOutputSurface(0)
    , myNumInputs(0)
    , myIn1W(0), myIn1H(0)
    , myIn2W(0), myIn2H(0)
    , myCookCount(0)
    , myCudaCtx(nullptr)
    , myHaveFailed(false)
    , myProbed(false)
    , myVectorReady(false)
    , myVecW(0), myVecH(0)
    , myAppliedPath(-1)
    , myPipelineReady(false)
    , myFramesOut(0)
    , myPipelineMs(0.0)
    , myLatencyFrames(0)
    , myEncW(0), myEncH(0)
    , myError(nullptr)
    , myWarning(nullptr)
{
    myMessage[0] = 0;
    cudaStreamCreate(&myStream);

    // TouchDesigner drives CUDA through the runtime API, so its context is the device's
    // primary context. Retaining that gives NVENC and NVDEC the same context our surfaces
    // live in, with no cross-context copies.
    cuInit(0);
    CUdevice dev = 0;
    if (cuDeviceGet(&dev, 0) == CUDA_SUCCESS)
        cuDevicePrimaryCtxRetain(&myCudaCtx, dev);
}

MoshTOP::~MoshTOP()
{
    if (myInput1Surface) cudaDestroySurfaceObject(myInput1Surface);
    if (myInput2Surface) cudaDestroySurfaceObject(myInput2Surface);
    if (myOutputSurface) cudaDestroySurfaceObject(myOutputSurface);
    if (myStream) cudaStreamDestroy(myStream);
}

void
MoshTOP::getGeneralInfo(TOP_GeneralInfo* ginfo, const OP_Inputs* inputs, void*)
{
    ginfo->cookEveryFrame = true;

    // Grey out what the selected path cannot use. enablePar is the only way to do this:
    // there is no enable field on OP_NumericParameter to set at append time. It is called
    // only when the path actually changes, not every cook, because this is the call that
    // deadlocked TouchDesigner on the other two nodes when a full parameter reset was
    // undone, and calling it rarely keeps the exposure small.
    if (!inputs) return;
    const int path = inputs->getParInt("Path");
    if (path == myAppliedPath) return;
    myAppliedPath = path;

    const bool vector = (path != 0);
    inputs->enablePar("Content", vector);
    inputs->enablePar("Mosh", vector);
    inputs->enablePar("Qp", !vector);
    inputs->enablePar("Colortransfer", !vector);
    inputs->enablePar("Entropy", !vector);
}

void
MoshTOP::execute(TOP_Output* output, const OP_Inputs* inputs, void*)
{
    myError = nullptr;
    myWarning = nullptr;
    myCookCount++;

    myNumInputs = inputs->getNumInputs();
    myIn1W = myIn1H = myIn2W = myIn2H = 0;

    const OP_TOPInput* in1 = (myNumInputs > 0) ? inputs->getInputTOP(0) : nullptr;
    const OP_TOPInput* in2 = (myNumInputs > 1) ? inputs->getInputTOP(1) : nullptr;

    if (!in1)
    {
        myError = "Connect a TOP to the first input.";
        return;
    }

    pixio::Format fmt;
    if (!pixio::describe(in1->textureDesc.pixelFormat, fmt))
    {
        myError = pixio::unsupportedReason(in1->textureDesc.pixelFormat);
        return;
    }

    myIn1W = in1->textureDesc.width;
    myIn1H = in1->textureDesc.height;
    if (in2)
    {
        myIn2W = in2->textureDesc.width;
        myIn2H = in2->textureDesc.height;
    }

    const mosh::Source source = (mosh::Source)std::clamp(inputs->getParInt("Preview"), 0, 1);
    const bool bypass = inputs->getParInt("Bypass") != 0;
    const bool cabac  = inputs->getParInt("Entropy") == 0;
    const int  qp     = std::clamp(inputs->getParInt("Qp"), 0, 51);
    const bool async  = inputs->getParInt("Threading") != 0;
    const bool vectorPath = inputs->getParInt("Path") != 0;
    const float colorTransfer =
        (float)std::clamp(inputs->getParDouble("Colortransfer"), 0.0, 1.0);

    mosh::VectorParams vp;
    vp.source = (float)std::clamp(inputs->getParDouble("Motion"), 0.0, 1.0);
    vp.content = (float)std::clamp(inputs->getParDouble("Content"), 0.0, 1.0);
    vp.mosh    = (float)std::clamp(inputs->getParDouble("Mosh"), 0.0, 1.0);
    vp.scale   = 1.0f;
    vp.reset   = inputs->getParInt("Reset") != 0;

    mosh::MoshParams mp;
    // Every slider is clean at 0 and continuous: no probabilities, so a partial value
    // means less effect rather than an occasional full reset.

    // The reference is always held: it was the only setting worth using, and the
    // periodic refresh below it was the stutter.
    mp.holdFrames = 0;
    mp.motion = (float)std::clamp(inputs->getParDouble("Motion"), 0.0, 1.0);
    mp.forceRefresh = inputs->getParInt("Reset") != 0;
    mp.frame = myCookCount;
    mp.seed  = 0x5eed1234u;

    const int shift = std::clamp(inputs->getParInt("Encodescale"), 0, 4);
    int encW = myIn1W, encH = myIn1H;
    // Always derived from the input, so the aspect ratio cannot drift and every
    // destination pixel box-averages an exact square of source pixels.
    bool clamped = false;
    mosh::encodeSize(myIn1W, myIn1H, shift, myProbedCaps, &encW, &encH, &clamped);

    myEncW = encW;
    myEncH = encH;

    TOP_CUDAOutputInfo info;
    info.textureDesc = in1->textureDesc;
    info.stream = myStream;

    OP_CUDAAcquireInfo acquire;
    acquire.stream = myStream;

    const OP_CUDAArrayInfo* a1 = in1->getCUDAArray(acquire, nullptr);
    const OP_CUDAArrayInfo* a2 = in2 ? in2->getCUDAArray(acquire, nullptr) : nullptr;
    const OP_CUDAArrayInfo* aOut = output->createCUDAArray(info, nullptr);
    if (!aOut)
        return;

    const bool engineOk = !bypass && encW > 0 && encH > 0 && myCudaCtx != nullptr;
    const bool wantVector = engineOk && vectorPath;
    const bool wantPipeline = engineOk && !vectorPath;

    if (wantVector)
    {
        if (!myVector.isOpen() || myVecW != encW || myVecH != encH)
        {
            const char* e = nullptr;
            if (myVector.open(myCudaCtx, encW, encH, &e))
            {
                myVecW = encW; myVecH = encH; myVectorReady = true;
            }
            else
            {
                myError = e ? e : "The vector path could not start.";
                myVector.close();
                myVectorReady = false;
                myVecW = myVecH = 0;
            }
        }
        if (myPipeline.isOpen()) { myPipeline.close(); myPipelineReady = false; }
    }
    else if (myVector.isOpen())
    {
        myVector.close();
        myVectorReady = false;
        myVecW = myVecH = 0;
    }

    if (wantPipeline)
    {
        myPipeline.setAsync(async);
        const bool changed = !myPipeline.isOpen() || myOpenConfig.width != encW ||
                             myOpenConfig.height != encH || myOpenConfig.qp != qp ||
                             myOpenConfig.cabac != cabac;
        const bool sameFailure = myHaveFailed && myFailedConfig.width == encW &&
                                 myFailedConfig.height == encH && myFailedConfig.qp == qp &&
                                 myFailedConfig.cabac == cabac;
        if (changed && sameFailure)
            myError = "The encode pipeline could not start with these settings.";
        else if (changed)
        {
            mosh::EncoderConfig cfg;
            cfg.width = encW; cfg.height = encH; cfg.qp = qp; cfg.cabac = cabac;
            const char* e = nullptr;
            if (myPipeline.open(myCudaCtx, cfg, &e))
            {
                myOpenConfig = cfg;
                myPipelineReady = true;
                myHaveFailed = false;
            }
            else
            {
                myError = e ? e : "The encode pipeline could not start.";
                myPipeline.close();
                myPipelineReady = false;
                myFailedConfig = cfg;
                myHaveFailed = true;
            }
        }
    }
    else if (bypass && myPipeline.isOpen())
    {
        myPipeline.close();
        myPipelineReady = false;
    }

    if (clamped)
    {
        // Not a failure: the encoder simply cannot take the requested size, so the scale
        // moved. A warning keeps the node running, which an error would not.
        snprintf(myMessage, sizeof(myMessage),
                 "Encode scale adjusted to %dx%d to stay inside what the encoder accepts.",
                 encW, encH);
        myWarning = myMessage;
    }

    if (!myContext->beginCUDAOperations(nullptr))
        return;

    setupCudaSurface(&myOutputSurface, aOut->cudaArray);
    if (a1) setupCudaSurface(&myInput1Surface, a1->cudaArray);
    if (a2)
        setupCudaSurface(&myInput2Surface, a2->cudaArray);
    else if (myInput2Surface)
    {
        cudaDestroySurfaceObject(myInput2Surface);
        myInput2Surface = 0;
    }

    const char* cudaError = nullptr;
    const cudaSurfaceObject_t chosen =
        (!bypass && source == mosh::Source::Input2 && myInput2Surface) ? myInput2Surface
                                                                      : myInput1Surface;

    int outPitch = 0;
    const uint8_t* decoded = myPipelineReady ? myPipeline.output(&outPitch) : nullptr;
    bool vectorRendered = false;

    if (myVectorReady)
    {
        mosh::VectorPath& v = myVector;
        v.render(chosen, myIn1W, myIn1H,
                 myInput2Surface, myIn2W, myIn2H,
                 myOutputSurface, info.textureDesc.width, info.textureDesc.height,
                 fmt, vp, myStream, &cudaError);
        vectorRendered = true;
    }

    bool staged = false;

    if (vectorRendered) { }
    else if (myPipelineReady)
    {
        if (decoded)
        {
            mosh::nv12ToRGBA(decoded, outPitch, encW, encH, myOutputSurface,
                             info.textureDesc.width, info.textureDesc.height,
                             fmt, myStream, &cudaError);
            myPipeline.outputRead(myStream);
        }
        else
        {
            mosh::BlitParams bp;
            bp.width = info.textureDesc.width; bp.height = info.textureDesc.height;
            bp.fmt = fmt; bp.source = mosh::Source::Input1;
            mosh::blit(chosen, chosen, myOutputSurface, bp, myStream, &cudaError);
        }

        if (myPipeline.canStage() || !myPipeline.isAsync())
        {
            mosh::rgbaToNV12(chosen, myIn1W, myIn1H,
                             myPipeline.stagingBuffer(0), myPipeline.stagingPitch(0),
                             encW, encH, fmt, myStream, &cudaError);
            const bool wantStream1 = myInput2Surface && myPipeline.hasStream1();
            if (wantStream1)
                mosh::rgbaToNV12(myInput2Surface, myIn2W, myIn2H,
                                 myPipeline.stagingBuffer(1), myPipeline.stagingPitch(1),
                                 encW, encH, fmt, myStream, &cudaError,
                                 chosen, myIn1W, myIn1H, colorTransfer);
            myPipeline.setStream1Active(wantStream1);
            staged = true;
        }
    }
    else
    {
        mosh::BlitParams bp;
        bp.width = info.textureDesc.width; bp.height = info.textureDesc.height;
        bp.fmt = fmt; bp.source = mosh::Source::Input1;
        mosh::blit(chosen, chosen, myOutputSurface, bp, myStream, &cudaError);
    }
    if (cudaError && !myError)
        myError = cudaError;

    myContext->endCUDAOperations(nullptr);

    // Outside the bracket: Sync runs the codec here and waits for it, Async hands it to
    // the worker and returns. Either way it must not happen inside begin/endCUDAOperations,
    // which is a GPU-to-GPU semaphore the cook thread must never wait on.
    if (myVectorReady)
    {
        const char* e = nullptr;
        if (!myVector.measure(myInput2Surface != 0, vp, myStream, &e) && e && !myError)
            myError = e;
    }

    if (myPipelineReady)
        myPipeline.setMosh(mp);
    if (myPipelineReady && staged)
    {
        const char* e = nullptr;
        myPipeline.submit(myStream, &e);
        if (e && !myError) myError = e;
    }
    myPipelineMs = myPipeline.stepMs();
    myFramesOut = myPipeline.framesOut();
    myLatencyFrames = (myPipeline.framesIn() > myPipeline.framesOut())
                        ? (int32_t)(myPipeline.framesIn() - myPipeline.framesOut() + 1) : 1;
}

void
MoshTOP::getErrorString(OP_String* error, void*)
{
    error->setString(myError ? myError : "");
}

void
MoshTOP::getWarningString(OP_String* warning, void*)
{
    warning->setString(myWarning ? myWarning : "");
}

int32_t
MoshTOP::getNumInfoCHOPChans(void*)
{
    return 20;
}

void
MoshTOP::getInfoCHOPChan(int32_t index, OP_InfoCHOPChan* chan, void*)
{
    switch (index)
    {
        case 0: chan->name->setString("num_inputs");    chan->value = (float)myNumInputs; break;
        case 1: chan->name->setString("input1_width");  chan->value = (float)myIn1W; break;
        case 2: chan->name->setString("input1_height"); chan->value = (float)myIn1H; break;
        case 3: chan->name->setString("input2_ready");  chan->value = myInput2Surface ? 1.0f : 0.0f; break;
        case 4: chan->name->setString("input2_width");  chan->value = (float)myIn2W; break;
        case 5: chan->name->setString("input2_height"); chan->value = (float)myIn2H; break;
        case 6: chan->name->setString("pipeline_ready"); chan->value = myPipelineReady ? 1.0f : 0.0f; break;
        case 7: chan->name->setString("pipeline_ms");    chan->value = (float)myPipelineMs; break;
        case 8: chan->name->setString("pipeline_fps");   chan->value = myPipelineMs > 0.0 ? (float)(1000.0 / myPipelineMs) : 0.0f; break;
        case 9: chan->name->setString("latency_frames"); chan->value = (float)myLatencyFrames; break;
        case 10: chan->name->setString("buffer_frames"); chan->value = (float)myPipeline.ringFrames(); break;
        case 11: chan->name->setString("encode_width");  chan->value = (float)myEncW; break;
        case 12: chan->name->setString("encode_height"); chan->value = (float)myEncH; break;
        case 13: chan->name->setString("decode_errors"); chan->value = (float)myPipeline.decodeErrors(); break;
        case 14: chan->name->setString("dropped_frames"); chan->value = (float)myPipeline.dropped(); break;
        case 15: chan->name->setString("async");          chan->value = myPipeline.isAsync() ? 1.0f : 0.0f; break;
        case 16: chan->name->setString("vector_frames");  chan->value = (float)myVector.frames(); break;
        case 17: chan->name->setString("mv_blocks_x");    chan->value = (float)(myVectorReady ? myVector.blocksX() : 0); break;
        case 18: chan->name->setString("mv_blocks_y");    chan->value = (float)(myVectorReady ? myVector.blocksY() : 0); break;
        default: chan->name->setString("vector_path");    chan->value = myVectorReady ? 1.0f : 0.0f; break;
    }
}

void
MoshTOP::getInfoPopupString(OP_String* info, void*)
{
    char buf[256];
    snprintf(buf, sizeof(buf), "MoshTOP %s | inputs %d | in1 %dx%d | in2 %dx%d",
             kVersion, myNumInputs, myIn1W, myIn1H, myIn2W, myIn2H);
    info->setString(buf);
}

void
MoshTOP::inputConnectorLabel(int index, OP_InputLabel* inputLabel, void*)
{
    if (!inputLabel || !inputLabel->label)
        return;
    inputLabel->label->setString(index == 0 ? "Source" : "Second Source");
}

void
MoshTOP::setupParameters(OP_ParameterManager* manager, void*)
{
    const char* sourcePage = "Source";
    {
        static const char* names[]  = { "Bitstream", "Vector" };
        static const char* labels[] = { "Bitstream", "Vector" };
        OP_StringParameter sp("Path");
        sp.help = "Bitstream re-encodes and moshes the H.264 stream, which carries colour across with the motion. Vector extracts motion vectors and warps instead, keeping each source's own colour.";
        sp.label = "Path";
        sp.page  = sourcePage;
        sp.defaultValue = "Vector";
        appended(manager->appendMenu(sp, 2, names, labels));
    }
    {
        static const char* names[]  = { "Sync", "Async" };
        static const char* labels[] = { "Sync", "Async" };
        OP_StringParameter sp("Threading");
        sp.help = "Sync runs the codec on the cook thread and is reproducible. Async runs it on a worker and never blocks the cook.";
        sp.label = "Threading";
        sp.page  = sourcePage;
        sp.defaultValue = "Sync";
        appended(manager->appendMenu(sp, 2, names, labels));
    }
    {
        static const char* names[]  = { "Full", "Half", "Quarter", "Eighth", "Sixteenth" };
        static const char* labels[] = { "Full", "Half", "Quarter", "Eighth", "Sixteenth" };
        OP_StringParameter sp("Encodescale");
        sp.help = "Resolution the effect works at, as a fraction of the input. Lower is coarser and cheaper, and the block structure becomes part of the look.";
        sp.label = "Encode Scale";
        sp.page  = sourcePage;
        sp.defaultValue = "Full";
        appended(manager->appendMenu(sp, 5, names, labels));
    }
    {
        static const char* names[]  = { "Input1", "Input2" };
        static const char* labels[] = { "Input 1", "Input 2" };
        OP_StringParameter sp("Preview");
        sp.help = "Which input reaches the output when the effect is bypassed.";
        sp.label = "Preview";
        sp.page  = sourcePage;
        sp.defaultValue = "Input1";
        appended(manager->appendMenu(sp, 2, names, labels));
    }
    {
        OP_NumericParameter np("Bypass");
        np.help = "Passes input 1 through and shuts the pipeline down.";
        np.label = "Bypass";
        np.page  = sourcePage;
        np.defaultValues[0] = 0.0;
        appended(manager->appendToggle(np));
    }
    const char* moshPage = "Mosh";
    {
        OP_NumericParameter np("Motion");
        np.help = "Whose movement drives the effect. 0 is input 1, 1 is input 2, and everything between is the two motion fields averaged.";
        np.label = "Motion Source";
        np.page  = moshPage;
        np.defaultValues[0] = 0.0;
        np.minValues[0] = 0.0;   np.maxValues[0] = 1.0;
        np.minSliders[0] = 0.0;  np.maxSliders[0] = 1.0;
        np.clampMins[0] = true;  np.clampMaxes[0] = true;
        appended(manager->appendFloat(np));
    }
    {
        OP_NumericParameter np("Content");
        np.help = "Whose pixels are fed back in. Separate from Motion Source, so input 2's motion over input 1's pixels and a crossfade to input 2 are different controls. Vector path only.";
        np.label = "Content Source";
        np.page  = moshPage;
        np.defaultValues[0] = 0.0;
        np.minValues[0] = 0.0;   np.maxValues[0] = 1.0;
        np.minSliders[0] = 0.0;  np.maxSliders[0] = 1.0;
        np.clampMins[0] = true;  np.clampMaxes[0] = true;
        appended(manager->appendFloat(np));
    }
    {
        OP_NumericParameter np("Mosh");
        np.help = "How far the picture may drift from what the inputs show. 0 returns the input exactly; higher lets the warp accumulate. Vector path only.";
        np.label = "Mosh";
        np.page  = moshPage;
        np.defaultValues[0] = 0.0;
        np.minValues[0] = 0.0;   np.maxValues[0] = 1.0;
        np.minSliders[0] = 0.0;  np.maxSliders[0] = 1.0;
        np.clampMins[0] = true;  np.clampMaxes[0] = true;
        appended(manager->appendFloat(np));
    }
    {
        OP_NumericParameter np("Reset");
        np.help = "Reseeds from input 1 immediately.";
        np.label = "Reset";
        np.page  = moshPage;
        appended(manager->appendPulse(np));
    }

    const char* bitstreamPage = "Bitstream";
    {
        OP_NumericParameter np("Colortransfer");
        np.label = "Color Transfer";
        np.help  = "How much of input 2's colour crosses over with its motion. At 0 input 2 "
                   "is encoded carrying input 1's colour, so its motion moves input 1's "
                   "pixels and the colour stays put. Bitstream path only.";
        np.page  = bitstreamPage;
        np.defaultValues[0] = 1.0;
        np.minValues[0] = 0.0;   np.maxValues[0] = 1.0;
        np.minSliders[0] = 0.0;  np.maxSliders[0] = 1.0;
        np.clampMins[0] = true;  np.clampMaxes[0] = true;
        appended(manager->appendFloat(np));
    }
    {
        OP_NumericParameter np("Qp");
        np.help = "Quantiser for the encoder. Lower is cleaner, higher is blockier. Bitstream path only.";
        np.label = "QP";
        np.page  = bitstreamPage;
        np.defaultValues[0] = 23.0;
        np.minValues[0] = 0.0;   np.maxValues[0] = 51.0;
        np.minSliders[0] = 0.0;  np.maxSliders[0] = 51.0;
        np.clampMins[0] = true;  np.clampMaxes[0] = true;
        appended(manager->appendInt(np));
    }
    {
        static const char* names[]  = { "Cabac", "Cavlc" };
        static const char* labels[] = { "CABAC", "CAVLC" };
        OP_StringParameter sp("Entropy");
        sp.help = "CABAC is smaller and faster. CAVLC is larger but its slice data is parseable. Bitstream path only.";
        sp.label = "Entropy Coding";
        sp.page  = bitstreamPage;
        sp.defaultValue = "Cabac";
        appended(manager->appendMenu(sp, 2, names, labels));
    }
    {
        OP_StringParameter sp("Version");
        sp.label = "Version";
        sp.page  = "Version";
        sp.defaultValue = kVersion;
        appended(manager->appendString(sp));
    }
}
