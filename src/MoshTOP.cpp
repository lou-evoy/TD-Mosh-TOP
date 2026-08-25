#include "MoshTOP.h"

#include <cassert>
#include <cstdio>
#include <cstring>
#include <algorithm>

static const char* kVersion = "0.2.0";

extern "C"
{

DLLEXPORT void
FillTOPPluginInfo(TOP_PluginInfo* info)
{
    if (!info->setAPIVersion(TOPCPlusPlusAPIVersion))
        return;

    info->executeMode = TOP_ExecuteMode::CUDA;

    info->customOPInfo.opType->setString("Mosh");
    info->customOPInfo.opLabel->setString("Mosh");
    info->customOPInfo.opIcon->setString("MSH");
    info->customOPInfo.authorName->setString("SAT");
    info->customOPInfo.authorEmail->setString("levoy@sat.qc.ca");

    info->customOPInfo.minInputs = 1;
    info->customOPInfo.maxInputs = 2;

    info->customOPInfo.majorVersion = 0;
    info->customOPInfo.minorVersion = 2;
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
    , myError(nullptr)
{
    cudaStreamCreate(&myStream);
}

MoshTOP::~MoshTOP()
{
    if (myInput1Surface) cudaDestroySurfaceObject(myInput1Surface);
    if (myInput2Surface) cudaDestroySurfaceObject(myInput2Surface);
    if (myOutputSurface) cudaDestroySurfaceObject(myOutputSurface);
    if (myStream) cudaStreamDestroy(myStream);
}

void
MoshTOP::getGeneralInfo(TOP_GeneralInfo* ginfo, const OP_Inputs*, void*)
{
    ginfo->cookEveryFrame = true;
}

void
MoshTOP::execute(TOP_Output* output, const OP_Inputs* inputs, void*)
{
    myError = nullptr;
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

    if (in2 && in2->textureDesc.pixelFormat != in1->textureDesc.pixelFormat)
        myError = "Both inputs should use the same pixel format.";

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

    mosh::BlitParams p;
    p.width  = info.textureDesc.width;
    p.height = info.textureDesc.height;
    p.fmt    = fmt;
    p.source = (bypass || !a2) ? mosh::Source::Input1 : source;

    const char* cudaError = nullptr;
    mosh::blit(myInput1Surface, myInput2Surface, myOutputSurface, p, myStream, &cudaError);
    if (cudaError && !myError)
        myError = cudaError;

    myContext->endCUDAOperations(nullptr);
}

void
MoshTOP::getErrorString(OP_String* error, void*)
{
    error->setString(myError ? myError : "");
}

int32_t
MoshTOP::getNumInfoCHOPChans(void*)
{
    return 6;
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
        default: chan->name->setString("input2_height"); chan->value = (float)myIn2H; break;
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
        sp.label = "Path";
        sp.page  = sourcePage;
        sp.defaultValue = "Bitstream";
        appended(manager->appendMenu(sp, 2, names, labels));
    }
    {
        static const char* names[]  = { "Sync", "Async" };
        static const char* labels[] = { "Sync", "Async" };
        OP_StringParameter sp("Threading");
        sp.label = "Threading";
        sp.page  = sourcePage;
        sp.defaultValue = "Sync";
        appended(manager->appendMenu(sp, 2, names, labels));
    }
    {
        static const char* names[]  = { "Auto", "Nvdec", "Software" };
        static const char* labels[] = { "Auto", "NVDEC", "Software" };
        OP_StringParameter sp("Decoder");
        sp.label = "Decoder";
        sp.page  = sourcePage;
        sp.defaultValue = "Auto";
        appended(manager->appendMenu(sp, 3, names, labels));
    }
    {
        static const char* names[]  = { "Input", "Custom" };
        static const char* labels[] = { "Follow Input", "Custom" };
        OP_StringParameter sp("Resmode");
        sp.label = "Encode Resolution";
        sp.page  = sourcePage;
        sp.defaultValue = "Input";
        appended(manager->appendMenu(sp, 2, names, labels));
    }
    {
        OP_NumericParameter np("Resolution");
        np.label = "Resolution";
        np.page  = sourcePage;
        np.defaultValues[0] = 1920.0;
        np.defaultValues[1] = 1080.0;
        np.minValues[0] = 16.0;  np.maxValues[0] = 4096.0;
        np.minValues[1] = 16.0;  np.maxValues[1] = 4096.0;
        np.clampMins[0] = true;  np.clampMaxes[0] = true;
        np.clampMins[1] = true;  np.clampMaxes[1] = true;
        appended(manager->appendWH(np));
    }
    {
        OP_NumericParameter np("Qp");
        np.label = "QP";
        np.page  = sourcePage;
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
        sp.label = "Entropy Coding";
        sp.page  = sourcePage;
        sp.defaultValue = "Cabac";
        appended(manager->appendMenu(sp, 2, names, labels));
    }
    {
        static const char* names[]  = { "Input1", "Input2" };
        static const char* labels[] = { "Input 1", "Input 2" };
        OP_StringParameter sp("Preview");
        sp.label = "Preview";
        sp.page  = sourcePage;
        sp.defaultValue = "Input1";
        appended(manager->appendMenu(sp, 2, names, labels));
    }
    {
        OP_NumericParameter np("Bypass");
        np.label = "Bypass";
        np.page  = sourcePage;
        np.defaultValues[0] = 0.0;
        appended(manager->appendToggle(np));
    }
    {
        OP_StringParameter sp("Version");
        sp.label = "Version";
        sp.page  = "Version";
        sp.defaultValue = kVersion;
        appended(manager->appendString(sp));
    }
}
