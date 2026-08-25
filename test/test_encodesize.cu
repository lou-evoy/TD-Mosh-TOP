#include "NvEnc.h"
#include <cuda.h>
#include <cstdio>
#include <vector>

using namespace mosh;
static int failures = 0;

static void check(bool ok, const char* what)
{
    printf("  %-4s %s\n", ok ? "PASS" : "FAIL", what);
    if (!ok) ++failures;
}

int main()
{
    cuInit(0);
    CUdevice dev; cuDeviceGet(&dev, 0);
    CUcontext ctx = nullptr;
    cuDevicePrimaryCtxRetain(&ctx, dev);
    cuCtxSetCurrent(ctx);

    EncoderCaps caps;
    const char* err = nullptr;
    if (!NvEnc::probe(ctx, caps, &err)) { printf("  probe: %s\n", err ? err : "?"); return 1; }
    printf("Encoder accepts %dx%d up to %dx%d\n\n",
           caps.widthMin, caps.heightMin, caps.widthMax, caps.heightMax);

    struct Case { int w, h; };
    const Case inputs[] = { {2160, 2160}, {1920, 1080}, {3840, 2160}, {7680, 4320}, {640, 360} };
    const char* names[] = { "Full", "Half", "Quarter", "Eighth", "Sixteenth" };

    bool allOpen = true, allInRange = true;
    for (const Case& in : inputs)
    {
        printf("  input %dx%d\n", in.w, in.h);
        for (int shift = 0; shift < 5; ++shift)
        {
            int ew = 0, eh = 0; bool adj = false;
            encodeSize(in.w, in.h, shift, caps, &ew, &eh, &adj);

            const bool inRange = ew >= caps.widthMin && eh >= caps.heightMin &&
                                 ew <= caps.widthMax && eh <= caps.heightMax &&
                                 (ew % 2) == 0 && (eh % 2) == 0;
            if (!inRange) allInRange = false;

            EncoderConfig cfg;
            cfg.width = ew; cfg.height = eh; cfg.qp = 20; cfg.cabac = true;
            NvEnc enc;
            const char* e = nullptr;
            const bool opened = enc.open(ctx, cfg, &e);
            if (!opened) allOpen = false;

            printf("    %-10s -> %4dx%-4d %-9s %s%s\n", names[shift], ew, eh,
                   adj ? "(adjusted)" : "", opened ? "opens" : "REFUSED",
                   opened ? "" : (e ? e : ""));
        }
    }

    check(allInRange, "every scale lands inside the encoder's accepted range, and stays even");
    check(allOpen, "every scale actually opens an encoder session");

    printf("\n%s (%d failure%s)\n", failures ? "ENCODE SIZE IS BROKEN" : "ENCODE SIZE SOUND",
           failures, failures == 1 ? "" : "s");
    return failures ? 1 : 0;
}
