#ifndef MOSH_TOP_H
#define MOSH_TOP_H

#include "TOP_CPlusPlusBase.h"
#include "cuda_runtime.h"
#include "MoshCUDA.h"
#include "NvEnc.h"
#include "NvDec.h"
#include "NalRing.h"
#include <vector>

using namespace TD;

class MoshTOP : public TOP_CPlusPlusBase
{
public:
    MoshTOP(const OP_NodeInfo* info, TOP_Context* context);
    virtual ~MoshTOP();

    virtual void    getGeneralInfo(TOP_GeneralInfo*, const OP_Inputs*, void* reserved1) override;
    virtual void    execute(TOP_Output*, const OP_Inputs*, void* reserved1) override;

    virtual void    getErrorString(OP_String* error, void* reserved1) override;
    virtual void    getWarningString(OP_String* warning, void* reserved1) override;
    virtual int32_t getNumInfoCHOPChans(void* reserved1) override;
    virtual void    getInfoCHOPChan(int32_t index, OP_InfoCHOPChan* chan,
                                    void* reserved1) override;
    virtual void    getInfoPopupString(OP_String* info, void* reserved1) override;
    virtual void    inputConnectorLabel(int index, OP_InputLabel* inputLabel,
                                        void* reserved1) override;

    virtual void    setupParameters(OP_ParameterManager* manager, void* reserved1) override;

private:
    const OP_NodeInfo*  myNodeInfo;
    TOP_Context*        myContext;
    cudaStream_t        myStream;

    cudaSurfaceObject_t myInput1Surface;
    cudaSurfaceObject_t myInput2Surface;
    cudaSurfaceObject_t myOutputSurface;

    int32_t             myNumInputs;
    int32_t             myIn1W, myIn1H;
    int32_t             myIn2W, myIn2H;
    int64_t             myCookCount;

    CUcontext           myCudaCtx;
    mosh::NvEnc         myEncoder;
    mosh::NvDec         myDecoder;
    mosh::NalRing       myRing;
    std::vector<uint8_t> myHeader;
    std::vector<uint8_t> myBits;
    std::vector<mosh::Nal> myNals;

    mosh::EncoderConfig myOpenConfig;
    mosh::EncoderConfig myFailedConfig;
    bool                myHaveFailed;
    mosh::EncoderCaps   myProbedCaps;
    bool                myProbed;
    bool                myPipelineReady;
    int64_t             myFramesOut;
    double              myPipelineMs;
    int32_t             myLatencyFrames;
    int32_t             myEncW, myEncH;

    const char*         myError;
    const char*         myWarning;
    char                myMessage[192];
};

#endif
