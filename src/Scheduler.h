#ifndef MOSH_SCHEDULER_H
#define MOSH_SCHEDULER_H

#include "NalRing.h"
#include <cstdint>
#include <vector>

namespace mosh {

struct MoshParams
{
    // How often the node forces a keyframe. Without a cadence there is only the one IDR
    // at startup, so Kill I-frames would have nothing to kill after the first second.
    int   idrInterval = 0;      // 0 = only at the very start

    float killI       = 0.0f;   // chance of dropping an IDR, so P-frames land on stale content
    bool  freezeRef   = false;  // never emit another IDR: the reference stops updating
    float pRepeat     = 1.0f;   // emit each P this many times; fractional accumulates
    bool  transition  = false;  // reference from stream 0, motion from stream 1
    float amount      = 1.0f;   // macro: scales the whole effect back toward clean

    uint32_t seed     = 0;
    int64_t  frame    = 0;      // TouchDesigner's frame, never a wall clock
};

// What the scheduler decided to do for one output frame, so the node can report it
// and tests can assert on it without inspecting bytes.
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

    // Appends the Annex B bytes to emit for this output frame.
    void plan(const NalRing& ring, const MoshParams& p,
              std::vector<uint8_t>& out, EmitReport* report);

    bool wantIDR(const MoshParams& p) const;

    // Called when an IDR is actually asked of the encoder. The cadence has to advance on
    // the request, not on the emit: if it advanced on the emit, killing one would leave
    // the cadence due forever and every following frame would be an IDR to kill.
    void noteIdrRequested(int64_t frame);

private:
    double  myRepeatCredit = 0.0;
    int64_t myLastIdrFrame = -1;
    bool    mySeenFirstIdr = false;
};

uint32_t hashFrame(uint32_t seed, int64_t frame);

} // namespace mosh

#endif
