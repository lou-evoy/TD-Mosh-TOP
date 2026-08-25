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

void Scheduler::reset()
{
    myRepeatCredit = 0.0;
    myLastIdrFrame = -1;
    mySeenFirstIdr = false;
}

bool Scheduler::wantIDR(const MoshParams& p) const
{
    if (!mySeenFirstIdr) return true;
    if (p.freezeRef) return false;
    if (p.transition) return false;
    if (p.idrInterval <= 0) return false;
    return (myLastIdrFrame < 0) || (p.frame - myLastIdrFrame >= p.idrInterval);
}

void Scheduler::noteIdrRequested(int64_t frame)
{
    myLastIdrFrame = frame;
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

    const float amount = (p.amount < 0.0f) ? 0.0f : (p.amount > 1.0f ? 1.0f : p.amount);
    const float killI = p.killI * amount;

    // Transition: the decoder keeps stream 0's picture as its reference while stream 1's
    // P-frames arrive. Stream 1's motion then moves stream 0's pixels, which is the whole
    // trick and is why its IDR must never be emitted.
    const uint8_t wantStream = (p.transition && amount > 0.0f) ? 1 : 0;

    auto emit = [&](const Nal& n) {
        out.insert(out.end(), n.bytes.begin(), n.bytes.end());
        ++rep.nalsEmitted;
        if (n.stream == 1) ++rep.fromStream1;
    };

    const uint32_t roll = hashFrame(p.seed, p.frame);
    const bool killThisIdr = (killI > 0.0f) &&
                             ((double)(roll & 0xffffff) / (double)0x1000000 < killI);

    for (const Nal& n : *newest)
    {
        if (n.kind == NalKind::SPS || n.kind == NalKind::PPS)
            continue;                     // the header is sent once when the session opens

        if (n.stream != wantStream)
        {
            // During a transition, stream 0's slices stop going out so the reference
            // stays where it was.
            if (!(p.transition && amount > 0.0f)) continue;
            if (n.kind == NalKind::IDR) continue;
            if (n.stream != 1) continue;
        }

        if (n.kind == NalKind::IDR)
        {
            if (p.freezeRef && mySeenFirstIdr) { ++rep.idrsKilled; continue; }
            if (killThisIdr && mySeenFirstIdr) { ++rep.idrsKilled; continue; }
            emit(n);
            ++rep.idrsEmitted;
            mySeenFirstIdr = true;
            continue;
        }

        if (n.kind == NalKind::NonIDR)
        {
            // A fractional repeat carries its remainder forward, so 1.5 alternates one and
            // two rather than rounding to a constant.
            const double want = 1.0 + (double)(p.pRepeat - 1.0f) * (double)amount;
            myRepeatCredit += (want > 0.0 ? want : 0.0);
            int times = (int)myRepeatCredit;
            myRepeatCredit -= (double)times;
            if (times > 8) times = 8;
            for (int i = 0; i < times; ++i)
            {
                emit(n);
                ++rep.pEmitted;
                if (i > 0) ++rep.repeats;
            }
            continue;
        }

        emit(n);
    }

    if (report) *report = rep;
}

} // namespace mosh
