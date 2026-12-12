#pragma once

#include <arpa/inet.h>
#include <netdb.h>
#include <netinet/in.h>
#include <sys/socket.h>
#include <unistd.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <string>
#include <vector>
#include <spdlog/spdlog.h>
#include "depth_packet.h"

/**
 * Fire-and-forget UDP sender of depth images to scripts/depth_viewer.py.
 * Raw frames are box-downsampled to fit one datagram and sent as uint16 millimeters.
 */
class DepthStreamer
{
public:
    // target is "host:port"
    explicit DepthStreamer(const std::string& target)
    {
        const auto colon = target.rfind(':');
        if(colon == std::string::npos) {
            spdlog::error("DepthStreamer: expected host:port, got '{}'.", target);
            return;
        }
        const std::string host = target.substr(0, colon);
        const std::string port = target.substr(colon + 1);

        addrinfo hints{};
        hints.ai_family = AF_INET;
        hints.ai_socktype = SOCK_DGRAM;
        addrinfo* res = nullptr;
        if(getaddrinfo(host.c_str(), port.c_str(), &hints, &res) != 0 || !res) {
            spdlog::error("DepthStreamer: cannot resolve '{}'.", target);
            return;
        }
        std::memcpy(&addr_, res->ai_addr, sizeof(addr_));
        freeaddrinfo(res);

        sock_ = socket(AF_INET, SOCK_DGRAM, 0);
        if(sock_ >= 0) spdlog::info("DepthStreamer: sending depth images to {}.", target);
    }

    ~DepthStreamer() { if(sock_ >= 0) ::close(sock_); }

    DepthStreamer(const DepthStreamer&) = delete;
    DepthStreamer& operator=(const DepthStreamer&) = delete;

    void send_policy(const std::vector<float>& depth_m, int w, int h, float fovy_deg)
    {
        send(depth_m.data(), w, h, fovy_deg, depth_packet::kPolicy, depth_packet::kFloat32Meters);
    }

    void send_raw(const std::vector<float>& depth_m, int w, int h, float fovy_deg)
    {
        // integer stride so the frame fits one datagram as uint16
        const size_t budget = (depth_packet::kMaxDatagram - sizeof(depth_packet::Header)) / 2;
        int s = 1;
        while(static_cast<size_t>((w / s) * (h / s)) > budget) ++s;
        const int ow = w / s, oh = h / s;
        mm_.resize(static_cast<size_t>(ow) * oh);
        for(int y = 0; y < oh; ++y) {
            for(int x = 0; x < ow; ++x) {
                const float d = depth_m[(y * s) * w + x * s];
                mm_[y * ow + x] = (std::isfinite(d) && d > 0.0f)
                    ? static_cast<uint16_t>(std::min(d * 1000.0f, 65535.0f)) : 0;
            }
        }
        send(mm_.data(), ow, oh, fovy_deg, depth_packet::kRaw, depth_packet::kUint16Millimeters);
    }

private:
    void send(const void* pixels, int w, int h, float fovy_deg, uint8_t kind, uint8_t format)
    {
        if(sock_ < 0) return;
        depth_packet::Header hdr;
        hdr.seq = seq_++;
        hdr.width = static_cast<uint16_t>(w);
        hdr.height = static_cast<uint16_t>(h);
        hdr.fovy_deg = fovy_deg;
        hdr.kind = kind;
        hdr.format = format;
        const size_t bytes = static_cast<size_t>(w) * h
                           * (format == depth_packet::kFloat32Meters ? 4 : 2);
        pkt_.resize(sizeof(hdr) + bytes);
        std::memcpy(pkt_.data(), &hdr, sizeof(hdr));
        std::memcpy(pkt_.data() + sizeof(hdr), pixels, bytes);
        sendto(sock_, pkt_.data(), pkt_.size(), MSG_DONTWAIT,
               reinterpret_cast<const sockaddr*>(&addr_), sizeof(addr_));
    }

    int sock_ = -1;
    sockaddr_in addr_{};
    uint32_t seq_ = 0;
    std::vector<uint16_t> mm_;
    std::vector<uint8_t> pkt_;
};
