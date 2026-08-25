#ifndef MOSH_NAL_RING_H
#define MOSH_NAL_RING_H

#include <cstdint>
#include <deque>
#include <vector>

namespace mosh {

enum class NalKind : uint8_t
{
    Other = 0,
    NonIDR = 1,   // coded slice of a non-IDR picture: the P-frames
    IDR    = 5,   // coded slice of an IDR picture: the keyframes
    SPS    = 7,
    PPS    = 8,
};

struct Nal
{
    std::vector<uint8_t> bytes;   // Annex B, start code included
    NalKind  kind = NalKind::Other;
    uint8_t  stream = 0;
    int64_t  captureFrame = 0;
    bool     mutated = false;

    size_t size() const { return bytes.size(); }
};

// Splits an Annex B byte stream on start codes.
void splitAnnexB(const uint8_t* data, size_t size, uint8_t stream,
                 int64_t captureFrame, std::vector<Nal>& out);

NalKind kindOf(const uint8_t* nal, size_t size);

// The instrument: seconds of encoded frames, cheap because NALs are small. Every mosh
// effect is a policy that decides what to emit from here, so effects never touch codec code.
class NalRing
{
public:
    void   setCapacity(size_t frames);
    size_t capacity() const { return myCapacity; }

    void push(std::vector<Nal>&& frame);
    void clear();

    size_t frameCount() const { return myFrames.size(); }
    const std::vector<Nal>* frame(size_t indexFromOldest) const;
    const std::vector<Nal>* newest() const;

    size_t byteCount() const { return myBytes; }

private:
    std::deque<std::vector<Nal>> myFrames;
    size_t myCapacity = 120;
    size_t myBytes = 0;
};

} // namespace mosh

#endif
