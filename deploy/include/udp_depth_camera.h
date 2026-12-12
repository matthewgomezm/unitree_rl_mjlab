#pragma once

#include <arpa/inet.h>
#include <netinet/in.h>
#include <sys/socket.h>
#include <unistd.h>

#include <atomic>
#include <chrono>
#include <cstring>
#include <vector>
#include "depth_camera.h"
#include "depth_packet.h"

/**
 * Depth camera fed over UDP, e.g. by the MuJoCo simulator's ray-cast D435
 * (simulate/config.yaml: depth_camera). Frames are float32 meters, 0 = no reading.
 */
class UdpDepthCamera : public DepthCamera
{
public:
    UdpDepthCamera(int port, DepthCamera::Config cfg = DepthCamera::Config())
    : DepthCamera(cfg), port_(port) {}

    ~UdpDepthCamera() override { stop(); }

protected:
    bool open() override
    {
        sock_ = socket(AF_INET, SOCK_DGRAM, 0);
        if(sock_ < 0) {
            spdlog::error("UdpDepthCamera: socket() failed: {}", std::strerror(errno));
            return false;
        }
        sockaddr_in addr{};
        addr.sin_family = AF_INET;
        addr.sin_addr.s_addr = htonl(INADDR_ANY);
        addr.sin_port = htons(port_);
        if(bind(sock_, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) < 0) {
            spdlog::error("UdpDepthCamera: bind to port {} failed: {}", port_, std::strerror(errno));
            ::close(sock_);
            return false;
        }
        timeval tv{1, 0};
        setsockopt(sock_, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
        buf_.resize(depth_packet::kMaxDatagram);
        spdlog::info("UdpDepthCamera: listening for depth frames on UDP port {}.", port_);
        return true;
    }

    void close() override
    {
        if(sock_ >= 0) ::close(sock_);
        sock_ = -1;
    }

    bool read_frame(std::vector<float>& depth_m, int& width, int& height) override
    {
        using depth_packet::Header;
        const ssize_t n = recv(sock_, buf_.data(), buf_.size(), 0);
        if(n < static_cast<ssize_t>(sizeof(Header))) {
            const auto now = std::chrono::steady_clock::now();
            if(now - last_warn_ > std::chrono::seconds(5)) {
                spdlog::warn("UdpDepthCamera: no depth frame on port {} (is the simulator's "
                             "depth_camera enabled?)", port_);
                last_warn_ = now;
            }
            return false;
        }
        Header h;
        std::memcpy(&h, buf_.data(), sizeof(h));
        const size_t npix = static_cast<size_t>(h.width) * h.height;
        if(h.magic != depth_packet::kMagic || h.format != depth_packet::kFloat32Meters
           || static_cast<size_t>(n) != sizeof(h) + npix * sizeof(float)) {
            spdlog::warn("UdpDepthCamera: dropping malformed packet ({} bytes).", n);
            return false;
        }
        width = h.width;
        height = h.height;
        fovy_deg_ = h.fovy_deg;
        depth_m.resize(npix);
        std::memcpy(depth_m.data(), buf_.data() + sizeof(h), npix * sizeof(float));
        return true;
    }

    float native_fovy_deg() const override { return fovy_deg_; }

private:
    int port_;
    int sock_ = -1;
    std::vector<uint8_t> buf_;
    std::atomic<float> fovy_deg_{58.0f};
    std::chrono::steady_clock::time_point last_warn_{};
};
