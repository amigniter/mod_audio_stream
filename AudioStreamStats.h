/*
 * mod_audio_stream
 * Copyright (C) 2026 AMSOFTSWITCH LTD
 *
 * Licensed under the GNU Affero General Public License v3.0 only.
 * See LICENSE and LICENSE_EXCEPTION for licensing terms.
 */

#pragma once

#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>

// Per-stream counters for audio chunks submitted to the WebSocket path.
// A successful submission is acceptance into libwsc, not network delivery.
class AudioStreamStats {
public:
    struct CounterSnapshot {
        std::uint64_t chunks;
        std::uint64_t bytes;
    };

    struct Snapshot {
        std::uint64_t duration_ms;
        CounterSnapshot queued;
        CounterSnapshot not_ready;
        CounterSnapshot rejected;
    };

    void recordQueued(std::size_t bytes) { queued_.add(bytes); }
    void recordNotReady(std::size_t bytes) { not_ready_.add(bytes); }
    void recordRejected(std::size_t bytes) { rejected_.add(bytes); }

    Snapshot snapshot() const {
        const auto elapsed = std::chrono::duration_cast<std::chrono::milliseconds>(
            std::chrono::steady_clock::now() - started_).count();
        return {static_cast<std::uint64_t>(elapsed),
                queued_.snapshot(), not_ready_.snapshot(), rejected_.snapshot()};
    }

private:
    struct Counter {
        std::atomic<std::uint64_t> chunks{0};
        std::atomic<std::uint64_t> bytes{0};

        void add(std::size_t length) {
            bytes.fetch_add(static_cast<std::uint64_t>(length), std::memory_order_relaxed);
            chunks.fetch_add(1, std::memory_order_relaxed);
        }

        CounterSnapshot snapshot() const {
            return {chunks.load(std::memory_order_relaxed),
                    bytes.load(std::memory_order_relaxed)};
        }
    };

    const std::chrono::steady_clock::time_point started_{std::chrono::steady_clock::now()};
    Counter queued_;
    Counter not_ready_;
    Counter rejected_;
};
