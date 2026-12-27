/*
 * mod_audio_stream
 * Copyright (C) 2026 AMSOFTSWITCH LTD
 *
 * Licensed under the GNU Affero General Public License v3.0 only.
 * See LICENSE and LICENSE_EXCEPTION for licensing terms.
 */

#pragma once

#include <opus/opus.h>
#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <mutex>

class OutboundOpusEncoder {
public:
    OutboundOpusEncoder() = default;
    OutboundOpusEncoder(const OutboundOpusEncoder&) = delete;
    OutboundOpusEncoder& operator=(const OutboundOpusEncoder&) = delete;

    ~OutboundOpusEncoder() {
        if (encoder_) opus_encoder_destroy(encoder_);
    }

    static bool supportsRate(int rate) {
        return rate == 8000 || rate == 16000 || rate == 24000 || rate == 48000;
    }

    int init(int rate, int channels, int bitrate) {
        if (encoder_ || !supportsRate(rate) || (channels != 1 && channels != 2) ||
            bitrate < 6000 || bitrate > 256000)
            return OPUS_BAD_ARG;

        int err;
        encoder_ = opus_encoder_create(rate, channels, OPUS_APPLICATION_VOIP, &err);
        if (err == OPUS_OK && !encoder_) err = OPUS_ALLOC_FAIL;
        if (err == OPUS_OK) err = opus_encoder_ctl(encoder_, OPUS_SET_BITRATE(bitrate));
        if (err != OPUS_OK) {
            if (encoder_) opus_encoder_destroy(encoder_);
            encoder_ = nullptr;
            return err;
        }

        frame_samples_ = rate / 50;
        channels_ = channels;
        frame_bytes_ = frame_samples_ * channels_ * sizeof(opus_int16);
        return OPUS_OK;
    }

    template<typename Handler>
    bool write(const std::uint8_t* data, std::size_t len, bool ready, Handler handler) {
        std::lock_guard<std::mutex> lock(mutex_);
        if (!encoder_ || !data || len % (channels_ * sizeof(opus_int16)) != 0)
            return false;

        if (ready != ready_) {
            used_ = 0;
            ready_ = ready;
        }

        // Keep partial PCM frames between writes.
        while (len) {
            const std::size_t n = std::min(len, frame_bytes_ - used_);
            std::memcpy(reinterpret_cast<std::uint8_t*>(pcm_.data()) + used_, data, n);
            used_ += n;
            data += n;
            len -= n;

            if (used_ == frame_bytes_) {
                used_ = 0;
                const int size = ready
                    ? opus_encode(encoder_, pcm_.data(), frame_samples_, packet_.data(), packet_.size())
                    : 0;
                handler(packet_.data(), size);
            }
        }
        return true;
    }

private:
    OpusEncoder* encoder_ = nullptr;
    int frame_samples_ = 0;
    int channels_ = 0;
    std::size_t frame_bytes_ = 0;
    std::size_t used_ = 0;
    bool ready_ = false;
    std::array<opus_int16, 960 * 2> pcm_;
    std::array<unsigned char, 4000> packet_;
    std::mutex mutex_;
};
