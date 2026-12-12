#pragma once

#include <cstddef>
#include <cstdint>

/**
 * One depth image per UDP datagram: a Header followed by width * height pixels.
 * Used by the simulator -> go2_ctrl (camera.type: sim) and go2_ctrl -> depth viewer.
 * Copy of deploy/include/depth_packet.h (also mirrored in scripts/depth_viewer.py); keep in sync.
 */
namespace depth_packet
{

constexpr uint32_t kMagic = 0x48545044;  // "DPTH" little-endian
constexpr size_t kMaxDatagram = 65507;

enum Kind : uint8_t {
    kRaw = 0,     // camera frame (downsampled for streaming)
    kPolicy = 1,  // cropped + downsampled frame the policy obs is built from
};

enum Format : uint8_t {
    kFloat32Meters = 0,
    kUint16Millimeters = 1,
};

#pragma pack(push, 1)
struct Header
{
    uint32_t magic = kMagic;
    uint32_t seq = 0;
    uint16_t width = 0;
    uint16_t height = 0;
    float fovy_deg = 0.0f;
    uint8_t kind = kRaw;
    uint8_t format = kFloat32Meters;
    uint16_t reserved = 0;
};
#pragma pack(pop)

static_assert(sizeof(Header) == 20, "depth_packet::Header layout changed");

}  // namespace depth_packet
