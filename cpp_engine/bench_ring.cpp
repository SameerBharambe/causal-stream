#include "lockfree_ring.hpp"

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <iostream>
#include <thread>
#include <vector>

struct FeatureEvent {
    std::uint64_t cell_id;
    std::uint64_t timestamp_ns;
    float signal_score;
    float uplift_weight;
};

int main() {
    constexpr std::size_t kCount = 200000;
    geocausal::LockFreeSpscRing<FeatureEvent, 65536> ring;
    std::vector<double> latencies_ns;
    latencies_ns.reserve(kCount);

    std::thread producer([&]() {
        for (std::uint64_t i = 0; i < kCount; ++i) {
            const auto now = static_cast<std::uint64_t>(
                std::chrono::steady_clock::now().time_since_epoch().count());
            FeatureEvent ev{i % 1024, now, 0.75F, 0.12F};
            while (!ring.try_push(ev)) {
            }
        }
    });

    std::thread consumer([&]() {
        FeatureEvent out{};
        for (std::size_t i = 0; i < kCount; ++i) {
            while (!ring.try_pop(out)) {
            }
            const auto now = static_cast<std::uint64_t>(
                std::chrono::steady_clock::now().time_since_epoch().count());
            latencies_ns.push_back(static_cast<double>(now - out.timestamp_ns));
        }
    });

    producer.join();
    consumer.join();

    std::sort(latencies_ns.begin(), latencies_ns.end());
    const double p50 = latencies_ns[latencies_ns.size() / 2];
    const double p99 = latencies_ns[(latencies_ns.size() * 99) / 100];
    std::cout << "SPSC Ring Benchmark (" << kCount << " events): P50=" << p50
              << " ns | P99=" << p99 << " ns\n";
    return 0;
}
