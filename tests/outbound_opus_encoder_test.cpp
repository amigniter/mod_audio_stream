/*
 * mod_audio_stream
 * Copyright (C) 2026 AMSOFTSWITCH LTD
 *
 * Licensed under the GNU Affero General Public License v3.0 only.
 * See LICENSE and LICENSE_EXCEPTION for licensing terms.
 */

// g++ -std=c++11 -Wall -Wextra -Werror tests/outbound_opus_encoder_test.cpp -lopus -pthread -o /tmp/outbound_opus_encoder_test
// /tmp/outbound_opus_encoder_test

#include "../OutboundOpusEncoder.h"
#include <cassert>
#include <iostream>
#include <vector>

static void testRate(int rate, int channels) {
    OutboundOpusEncoder encoder;
    assert(encoder.init(rate, channels, channels == 2 ? 48000 : 24000) == OPUS_OK);

    int err = OPUS_OK;
    OpusDecoder* decoder = opus_decoder_create(rate, channels, &err);
    assert(decoder && err == OPUS_OK);

    const std::size_t frame_samples = rate / 50;
    const std::size_t frame_bytes = frame_samples * channels * sizeof(opus_int16);
    std::vector<opus_int16> pcm(frame_samples * channels * 5);
    for (std::size_t i = 0; i < pcm.size(); ++i)
        pcm[i] = static_cast<opus_int16>(static_cast<int>(i % 137) * 200 - 13600);

    std::vector<opus_int16> decoded(frame_samples * channels);
    const auto* bytes = reinterpret_cast<const std::uint8_t*>(pcm.data());
    int packets = 0;
    int skipped = 0;
    std::size_t encoded_bytes = 0;
    bool nonzero = false;
    auto onPacket = [&](const unsigned char* packet, int size) {
        if (size == 0) {
            ++skipped;
            return;
        }
        assert(size > 0);
        assert(opus_packet_get_nb_samples(packet, size, rate) == static_cast<int>(frame_samples));
        assert(opus_decode(decoder, packet, size, decoded.data(), frame_samples, 0)
               == static_cast<int>(frame_samples));
        for (const auto sample : decoded) nonzero |= sample != 0;
        ++packets;
        encoded_bytes += static_cast<std::size_t>(size);
    };

    // 20 ms and 100 ms writes.
    assert(encoder.write(bytes, frame_bytes, true, onPacket));
    assert(packets == 1);
    assert(encoder.write(bytes, 5 * frame_bytes, true, onPacket));
    assert(packets == 6);
    assert(encoded_bytes > 0 && nonzero);

    // Split PCM frame.
    assert(encoder.write(bytes, frame_bytes / 2, true, onPacket));
    assert(packets == 6);
    assert(encoder.write(bytes + frame_bytes / 2, frame_bytes / 2, true, onPacket));
    assert(packets == 7);

    assert(!encoder.write(bytes, 1, true, onPacket));
    assert(encoder.write(bytes, 5 * frame_bytes, false, onPacket));
    assert(skipped == 5 && packets == 7);
    assert(encoder.write(bytes, frame_bytes / 2, false, onPacket));
    assert(encoder.write(bytes, frame_bytes, true, onPacket));
    assert(packets == 8 && skipped == 5);

    opus_decoder_destroy(decoder);
}

int main() {
    for (int rate : {8000, 16000, 24000, 48000}) {
        testRate(rate, 1);
        testRate(rate, 2);
    }

    OutboundOpusEncoder invalid;
    assert(invalid.init(32000, 1, 24000) == OPUS_BAD_ARG);
    assert(invalid.init(48000, 3, 24000) == OPUS_BAD_ARG);
    assert(invalid.init(0, 1, 24000) == OPUS_BAD_ARG);
    assert(invalid.init(24000, 1, 0) == OPUS_BAD_ARG);
    assert(invalid.init(24000, 1, 256001) == OPUS_BAD_ARG);
    assert(invalid.init(24000, 1, 24000) == OPUS_OK);
    assert(invalid.init(24000, 1, 24000) == OPUS_BAD_ARG);
    std::cout << "Outbound Opus encoder: PASS\n";
}
