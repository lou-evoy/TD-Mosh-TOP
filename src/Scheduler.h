#ifndef MOSH_SCHEDULER_H
#define MOSH_SCHEDULER_H

#include "NalRing.h"
#include <cstdint>
#include <vector>

namespace mosh {

// Engineering units. The node maps its sliders onto these so the policy stays readable
// and testable in terms of what actually happens to the bitstream.
struct MoshParams
{
    // How many frames the reference is held before a fresh keyframe. Deterministic, not a
    // probability: a probability makes a partial setting mean "occasionally reset the whole
    // picture", which reads as periodic wipes rather than less effect.
    int   holdFrames = 2;      // 0 = never refresh

    float repeat = 1.0f;       // times each P-frame is emitted; 1 = neutral
    float motion = 0.0f;       // fraction of each hold cycle that takes input 2's motion

    bool  forceRefresh = false;

    uint32_t seed  = 0;
    int64_t  frame = 0;        // TouchDesigner's frame, never a wall clock
};

struct EmitReport
{
    int  nalsEmitted = 0;
    int  idrsEmitted = 0;
    int  idrsKilled  = 0;
    int  pEmitted    = 0;
    int  repeats     = 0;
    int  fromStream1 = 0;
    bool usedRing    = false;
};

// Decides which NALs leave the ring, in what order, how many times, and from which
// stream. Every mosh effect is a rule in here; none of them touch the codec.
class Scheduler
{
public:
    void reset();

    void plan(const NalRing& ring, const MoshParams& p,
              std::vector<uint8_t>& out, EmitReport* report);

    bool wantIDR(const MoshParams& p) const;

    // The cadence has to advance when the keyframe is asked for, not when it is emitted.
    // Advancing on the emit would leave a killed keyframe permanently due, turning every
    // following frame into a keyframe to kill.
    void noteIdrRequested(int64_t frame);

    // True while any effect is actually changing the stream, so the frame it stops a
    // keyframe can be forced and the picture recovers at once.
    static bool isActive(const MoshParams& p);

private:
    double  myRepeatCredit = 0.0;
    int64_t myLastIdrFrame = -1;
    bool    mySeenFirstIdr = false;
    bool    myWasActive = false;
    mutable bool myRecoverPending = false;
};

uint32_t hashFrame(uint32_t seed, int64_t frame);

} // namespace mosh

#endif
