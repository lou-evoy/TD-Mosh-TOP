#include "Scheduler.h"

namespace mosh {

uint32_t hashFrame(uint32_t seed, int64_t frame)
{
    uint32_t h = seed ^ 0x9e3779b9u;
    h ^= (uint32_t)(frame & 0xffffffff);
    h *= 0x85ebca6bu;
    h ^= h >> 13;
    h += (uint32_t)((frame >> 32) & 0xffffffff);
    h *= 0xc2b2ae35u;
    h ^= h >> 16;
    return h;
}

static float scaled(float v, float amount)
{
    const float a = (amount < 0.0f) ? 0.0f : (amount > 1.0f ? 1.0f : amount);
    return v * a;
}

bool Scheduler::isActive(const MoshParams& p)
{
    return scaled(p.skip, p.amount) > 0.0f
        || scaled(p.repeat - 1.0f, p.amount) > 0.0f
        || scaled(p.motion, p.amount) > 0.0f;
}

void Scheduler::reset()
{
    myRepeatCredit = 0.0;
    myLastIdrFrame = -1;
    mySeenFirstIdr = false;
    myWasActive = false;
    myRecoverPending = false;
}

void Scheduler::noteIdrRequested(int64_t frame)
{
    myLastIdrFrame = frame;
    myRecoverPending = false;
}

bool Scheduler::wantIDR(const MoshParams& p) const
{
    if (!mySeenFirstIdr) return true;
    if (p.forceRefresh) return true;

    // Snap back the moment the effects stop, rather than leaving the picture stale until
    // the cadence happens to come round again.
    const bool active = isActive(p);
    if (!active && myWasActive) { myRecoverPending = true; }
    if (myRecoverPending) return true;

    if (p.idrInterval <= 0) return false;
    return (myLastIdrFrame < 0) || (p.frame - myLastIdrFrame >= p.idrInterval);
}

void Scheduler::plan(const NalRing& ring, const MoshParams& p,
                     std::vector<uint8_t>& out, EmitReport* report)
{
    out.clear();
    EmitReport rep;

    const std::vector<Nal>* newest = ring.newest();
    if (!newest)
    {
        if (report) *report = rep;
        return;
    }
    rep.usedRing = true;

    const float skip   = scaled(p.skip, p.amount);
    const float motion = scaled(p.motion, p.amount);
    const float repeat = 1.0f + scaled(p.repeat - 1.0f, p.amount);
    const bool  active = isActive(p);

    const uint32_t roll = hashFrame(p.seed, p.frame);
    const double r0 = (double)(roll & 0xffff) / 65536.0;
    const double r1 = (double)((roll >> 16) & 0xffff) / 65536.0;

    // Motion Source picks per frame, so a value between the ends alternates rather than
    // averaging two pictures that were never meant to be averaged.
    const uint8_t wantStream = (r1 < (double)motion) ? 1 : 0;
    const bool skipThis = (r0 < (double)skip);

    auto emit = [&](const Nal& n) {
        out.insert(out.end(), n.bytes.begin(), n.bytes.end());
        ++rep.nalsEmitted;
        if (n.stream == 1) ++rep.fromStream1;
    };

    for (const Nal& n : *newest)
    {
        if (n.kind == NalKind::SPS || n.kind == NalKind::PPS)
            continue;                     // the header goes out once, when the session opens

        if (n.kind == NalKind::IDR)
        {
            // The first keyframe can never be skipped: without it the decoder has nothing
            // to build on and there is no picture at all.
            // Input 2's keyframe is never part of the output: its job is to be a
            // reference for its own P-frames, not to reset the picture. Not a skip.
            if (n.stream != 0) continue;
            if (mySeenFirstIdr && skipThis) { ++rep.idrsKilled; continue; }
            emit(n);
            ++rep.idrsEmitted;
            mySeenFirstIdr = true;
            myRecoverPending = false;
            continue;
        }

        if (n.kind != NalKind::NonIDR) continue;

        // While the reference is held, stream 1's motion moves stream 0's pixels. That is
        // the transition: the streams must never both contribute slices to one frame.
        if (n.stream != wantStream) continue;

        const double want = (repeat > 0.0f) ? (double)repeat : 0.0;
        myRepeatCredit += want;
        int times = (int)myRepeatCredit;
        myRepeatCredit -= (double)times;
        if (times > 8) times = 8;
        for (int i = 0; i < times; ++i)
        {
            emit(n);
            ++rep.pEmitted;
            if (i > 0) ++rep.repeats;
        }
    }

    myWasActive = active;
    if (report) *report = rep;
}

} // namespace mosh
