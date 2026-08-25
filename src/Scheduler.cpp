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

bool Scheduler::isActive(const MoshParams& p)
{
    return p.holdFrames == 0 || p.holdFrames > 2 || p.repeat > 1.0f || p.motion > 0.0f;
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
    // the next refresh happens to come round.
    const bool active = isActive(p);
    if (!active && myWasActive) myRecoverPending = true;
    if (myRecoverPending) return true;

    if (p.holdFrames <= 0) return false;
    return (myLastIdrFrame < 0) || (p.frame - myLastIdrFrame >= p.holdFrames);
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

    const float repeat = (p.repeat > 0.0f) ? p.repeat : 0.0f;
    const bool  active = isActive(p);

    // Motion Source runs in coherent blocks rather than choosing per frame. Picking at
    // random every frame is what made a transition jitter: the decoder was handed motion
    // from a different picture on alternate frames. Here the tail of each hold cycle
    // takes input 2, so the amount grows as one continuous run.
    bool wantStream1 = false;
    if (p.motion > 0.0f)
    {
        if (p.motion >= 1.0f) wantStream1 = true;
        else
        {
            const int span = (p.holdFrames > 0) ? p.holdFrames : 60;
            const int64_t base = (myLastIdrFrame >= 0) ? myLastIdrFrame : 0;
            int phase = (int)((p.frame - base) % (int64_t)(span > 0 ? span : 1));
            if (phase < 0) phase += span;
            wantStream1 = ((float)phase >= (float)span * (1.0f - p.motion));
        }
    }
    const uint8_t wantStream = wantStream1 ? 1 : 0;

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
            // Holding the reference means no keyframe was asked for at all, so nothing
            // is encoded only to be thrown away.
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

        const double want = (double)repeat;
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
