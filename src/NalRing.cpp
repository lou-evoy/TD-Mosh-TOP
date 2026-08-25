#include "NalRing.h"

namespace mosh {

NalKind kindOf(const uint8_t* nal, size_t size)
{
    // Skip the start code, then the low five bits of the next byte are nal_unit_type.
    size_t i = 0;
    while (i + 2 < size && !(nal[i] == 0 && nal[i + 1] == 0 &&
                             (nal[i + 2] == 1 || (i + 3 < size && nal[i + 2] == 0 && nal[i + 3] == 1))))
        ++i;
    if (i + 2 < size && nal[i + 2] == 1) i += 3;
    else if (i + 3 < size) i += 4;
    else return NalKind::Other;
    if (i >= size) return NalKind::Other;

    switch (nal[i] & 0x1f)
    {
        case 1: return NalKind::NonIDR;
        case 5: return NalKind::IDR;
        case 7: return NalKind::SPS;
        case 8: return NalKind::PPS;
        default: return NalKind::Other;
    }
}

void splitAnnexB(const uint8_t* data, size_t size, uint8_t stream,
                 int64_t captureFrame, std::vector<Nal>& out)
{
    out.clear();
    if (!data || size < 4) return;

    auto isStart = [&](size_t i, size_t& len) {
        if (i + 3 < size && data[i] == 0 && data[i + 1] == 0 && data[i + 2] == 0 && data[i + 3] == 1)
        { len = 4; return true; }
        if (i + 2 < size && data[i] == 0 && data[i + 1] == 0 && data[i + 2] == 1)
        { len = 3; return true; }
        return false;
    };

    size_t len = 0;
    size_t begin = size;
    for (size_t i = 0; i + 2 < size; )
    {
        if (isStart(i, len))
        {
            if (begin != size)
            {
                Nal n;
                n.bytes.assign(data + begin, data + i);
                n.kind = kindOf(n.bytes.data(), n.bytes.size());
                n.stream = stream;
                n.captureFrame = captureFrame;
                out.push_back(std::move(n));
            }
            begin = i;
            i += len;
        }
        else ++i;
    }
    if (begin != size)
    {
        Nal n;
        n.bytes.assign(data + begin, data + size);
        n.kind = kindOf(n.bytes.data(), n.bytes.size());
        n.stream = stream;
        n.captureFrame = captureFrame;
        out.push_back(std::move(n));
    }
}

void NalRing::setCapacity(size_t frames)
{
    myCapacity = (frames < 1) ? 1 : frames;
    while (myFrames.size() > myCapacity)
    {
        for (const Nal& n : myFrames.front()) myBytes -= n.size();
        myFrames.pop_front();
    }
}

void NalRing::push(std::vector<Nal>&& frame)
{
    for (const Nal& n : frame) myBytes += n.size();
    myFrames.push_back(std::move(frame));
    while (myFrames.size() > myCapacity)
    {
        for (const Nal& n : myFrames.front()) myBytes -= n.size();
        myFrames.pop_front();
    }
}

void NalRing::clear()
{
    myFrames.clear();
    myBytes = 0;
}

const std::vector<Nal>* NalRing::frame(size_t indexFromOldest) const
{
    if (indexFromOldest >= myFrames.size()) return nullptr;
    return &myFrames[indexFromOldest];
}

const std::vector<Nal>* NalRing::newest() const
{
    if (myFrames.empty()) return nullptr;
    return &myFrames.back();
}

} // namespace mosh
