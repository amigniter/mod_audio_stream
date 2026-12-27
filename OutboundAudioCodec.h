/*
 * mod_audio_stream
 * Copyright (C) 2026 AMSOFTSWITCH LTD
 *
 * Licensed under the GNU Affero General Public License v3.0 only.
 * See LICENSE and LICENSE_EXCEPTION for licensing terms.
 */

#pragma once

#include <cstddef>
#include <cstdint>
#include <cstring>

enum class OutboundAudioFormat { PCM16, PCMU, PCMA, OPUS };

inline bool audioFormatEquals(const char* value, const char* name) {
    if (!value) return false;
    while (*value && *name) {
        char c = *value++;
        if (c >= 'A' && c <= 'Z') c = static_cast<char>(c - 'A' + 'a');
        if (c != *name++) return false;
    }
    return *value == '\0' && *name == '\0';
}

inline bool parseOutboundAudioFormat(const char* value, OutboundAudioFormat& format) {
    if (!value || !*value || audioFormatEquals(value, "pcm16")) {
        format = OutboundAudioFormat::PCM16;
    } else if (audioFormatEquals(value, "pcmu")) {
        format = OutboundAudioFormat::PCMU;
    } else if (audioFormatEquals(value, "pcma")) {
        format = OutboundAudioFormat::PCMA;
    } else if (audioFormatEquals(value, "opus")) {
        format = OutboundAudioFormat::OPUS;
    } else {
        return false;
    }
    return true;
}

inline const char* outboundAudioFormatName(OutboundAudioFormat format) {
    switch (format) {
        case OutboundAudioFormat::PCMU: return "pcmu";
        case OutboundAudioFormat::PCMA: return "pcma";
        case OutboundAudioFormat::OPUS: return "opus";
        default: return "pcm16";
    }
}

// 14-bit mu-law companding.
inline std::uint8_t encodePcmu(std::int16_t sample) {
    const int x = static_cast<int>(sample);
    const int mask = x < 0 ? 0x7f : 0xff;
    // Avoid signed right shift.
    int magnitude = x < 0 ? (-x + 3) / 4 : x / 4;
    if (magnitude > 8159) magnitude = 8159;
    magnitude += 33;

    int segment = 0;
    int limit = 0x3f;
    while (segment < 8 && magnitude > limit) {
        ++segment;
        limit = (limit << 1) | 1;
    }
    if (segment == 8) return static_cast<std::uint8_t>(0x7f ^ mask);
    const int quant = (magnitude >> (segment + 1)) & 0xf;
    return static_cast<std::uint8_t>(((segment << 4) | quant) ^ mask);
}

// 13-bit A-law companding.
inline std::uint8_t encodePcma(std::int16_t sample) {
    const int x = static_cast<int>(sample);
    const int mask = x < 0 ? 0x55 : 0xd5;
    const int magnitude = x < 0 ? (-x - 1) / 8 : x / 8;

    int segment = 0;
    int limit = 0x1f;
    while (segment < 7 && magnitude > limit) {
        ++segment;
        limit = (limit << 1) | 1;
    }
    const int quant = (magnitude >> (segment < 2 ? 1 : segment)) & 0xf;
    return static_cast<std::uint8_t>(((segment << 4) | quant) ^ mask);
}

inline std::size_t outboundPayloadSize(OutboundAudioFormat format, std::size_t pcm_bytes) {
    if (format == OutboundAudioFormat::OPUS) return 0;
    return format == OutboundAudioFormat::PCM16 ? pcm_bytes : pcm_bytes / 2;
}

// Compact the PCM16 chunk in place.
inline bool encodeOutboundAudioInPlace(OutboundAudioFormat format,
                                       std::uint8_t* data, std::size_t pcm_bytes) {
    if (format == OutboundAudioFormat::PCM16) return true;
    if (format == OutboundAudioFormat::OPUS || !data || pcm_bytes % sizeof(std::int16_t) != 0) return false;

    const std::size_t samples = pcm_bytes / sizeof(std::int16_t);
    for (std::size_t i = 0; i < samples; ++i) {
        std::int16_t sample;
        std::memcpy(&sample, data + i * sizeof(sample), sizeof(sample));
        data[i] = format == OutboundAudioFormat::PCMU ? encodePcmu(sample) : encodePcma(sample);
    }
    return true;
}
