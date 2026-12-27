/*
 * mod_audio_stream
 * Copyright (C) 2026 AMSOFTSWITCH LTD
 *
 * Licensed under the GNU Affero General Public License v3.0 only.
 * See LICENSE and LICENSE_EXCEPTION for licensing terms.
 */

// g++ -std=c++11 -Wall -Wextra -Werror tests/outbound_audio_codec_test.cpp -o /tmp/outbound_audio_codec_test
// /tmp/outbound_audio_codec_test

#include "../OutboundAudioCodec.h"
#include <cassert>
#include <iostream>
#include <vector>

int main() {
    OutboundAudioFormat format = OutboundAudioFormat::PCMA;
    assert(parseOutboundAudioFormat(nullptr, format) && format == OutboundAudioFormat::PCM16);
    assert(parseOutboundAudioFormat("", format) && format == OutboundAudioFormat::PCM16);
    assert(parseOutboundAudioFormat("PCM16", format) && format == OutboundAudioFormat::PCM16);
    assert(parseOutboundAudioFormat("PCMU", format) && format == OutboundAudioFormat::PCMU);
    assert(parseOutboundAudioFormat("pcma", format) && format == OutboundAudioFormat::PCMA);
    assert(parseOutboundAudioFormat("OPUS", format) && format == OutboundAudioFormat::OPUS);
    assert(std::strcmp(outboundAudioFormatName(format), "opus") == 0);
    assert(!parseOutboundAudioFormat("aac", format));
    assert(!parseOutboundAudioFormat("PCMU-extra", format));

    const std::int16_t input[] = {
        -32768, -32767, -32635, -30000, -10000, -1000, -256, -128,
        -16, -4, -1, 0, 1, 4, 16, 128, 256, 1000, 10000, 30000, 32635, 32767
    };
    const std::uint8_t mulaw[] = {
        0x00, 0x00, 0x00, 0x02, 0x1c, 0x4e, 0x67, 0x6f, 0x7d, 0x7e, 0x7e,
        0xff, 0xff, 0xfe, 0xfd, 0xef, 0xe7, 0xce, 0x9c, 0x82, 0x80, 0x80
    };
    const std::uint8_t alaw[] = {
        0x2a, 0x2a, 0x2a, 0x28, 0x36, 0x7a, 0x5a, 0x52, 0x55, 0x55, 0x55,
        0xd5, 0xd5, 0xd5, 0xd4, 0xdd, 0xc5, 0xfa, 0xb6, 0xa8, 0xaa, 0xaa
    };

    // Unaligned input.
    std::vector<std::uint8_t> data(sizeof(input) + 1);
    std::memcpy(data.data() + 1, input, sizeof(input));
    const auto original = data;

    assert(encodeOutboundAudioInPlace(OutboundAudioFormat::PCM16,
                                      data.data() + 1, sizeof(input)));
    assert(data == original);
    assert(encodeOutboundAudioInPlace(OutboundAudioFormat::PCMU,
                                      data.data() + 1, sizeof(input)));
    assert(std::memcmp(data.data() + 1, mulaw, sizeof(mulaw)) == 0);
    data = original;
    assert(encodeOutboundAudioInPlace(OutboundAudioFormat::PCMA,
                                      data.data() + 1, sizeof(input)));
    assert(std::memcmp(data.data() + 1, alaw, sizeof(alaw)) == 0);

    assert(outboundPayloadSize(OutboundAudioFormat::PCM16, 320) == 320);
    assert(outboundPayloadSize(OutboundAudioFormat::PCMU, 320) == 160);
    assert(outboundPayloadSize(OutboundAudioFormat::PCMA, 640) == 320);
    assert(outboundPayloadSize(OutboundAudioFormat::PCMU, 1600) == 800);
    assert(outboundPayloadSize(OutboundAudioFormat::OPUS, 1600) == 0);
    assert(!encodeOutboundAudioInPlace(OutboundAudioFormat::OPUS, data.data(), sizeof(input)));
    assert(!encodeOutboundAudioInPlace(OutboundAudioFormat::PCMU, data.data(), 1));
    assert(!encodeOutboundAudioInPlace(OutboundAudioFormat::PCMA, nullptr, 2));

    std::vector<std::uint8_t> mono(320, 0);
    assert(encodeOutboundAudioInPlace(OutboundAudioFormat::PCMU, mono.data(), mono.size()));
    for (std::size_t i = 0; i < 160; ++i) assert(mono[i] == 0xff);
    std::cout << "Outbound audio codec: PASS\n";
}
