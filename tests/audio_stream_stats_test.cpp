/*
 * mod_audio_stream
 * Copyright (C) 2026 AMSOFTSWITCH LTD
 *
 * Licensed under the GNU Affero General Public License v3.0 only.
 * See LICENSE and LICENSE_EXCEPTION for licensing terms.
 */

// Standalone counters test (no FreeSWITCH headers or server required):
// g++ -std=c++11 -pthread -Wall -Wextra -Werror tests/audio_stream_stats_test.cpp -o /tmp/audio_stream_stats_test
// /tmp/audio_stream_stats_test

#include "../AudioStreamStats.h"
#include <cassert>
#include <iostream>
#include <thread>
#include <vector>

int main() {
    AudioStreamStats stats;
    const auto initial = stats.snapshot();
    assert(initial.queued.chunks == 0 && initial.queued.bytes == 0);
    assert(initial.not_ready.chunks == 0 && initial.not_ready.bytes == 0);
    assert(initial.rejected.chunks == 0 && initial.rejected.bytes == 0);

    const std::uint64_t iterations = 10000;
    const std::uint64_t workers = 4;
    std::vector<std::thread> threads;
    for (std::uint64_t i = 0; i < workers; ++i) {
        threads.emplace_back([&] {
            for (std::uint64_t j = 0; j < iterations; ++j) {
                stats.recordQueued(320);
                stats.recordNotReady(640);
                stats.recordRejected(960);
            }
        });
    }
    // Reading counters concurrently must not interfere with writers.
    for (unsigned i = 0; i < 1000; ++i) {
        const auto snapshot = stats.snapshot();
        assert(snapshot.queued.chunks <= workers * iterations);
    }
    for (auto& thread : threads) thread.join();

    const auto final = stats.snapshot();
    const auto expected = workers * iterations;
    assert(final.queued.chunks == expected && final.queued.bytes == expected * 320);
    assert(final.not_ready.chunks == expected && final.not_ready.bytes == expected * 640);
    assert(final.rejected.chunks == expected && final.rejected.bytes == expected * 960);

    std::this_thread::sleep_for(std::chrono::milliseconds(30));
    assert(stats.snapshot().duration_ms >= final.duration_ms + 20);

    // A new stream has independent counters and elapsed time.
    AudioStreamStats next;
    const auto reset = next.snapshot();
    assert(reset.queued.chunks == 0 && reset.not_ready.chunks == 0 && reset.rejected.chunks == 0);
    std::cout << "Audio stream statistics: PASS\n";
}
