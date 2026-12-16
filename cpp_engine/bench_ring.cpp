#include "lockfree_ring.hpp"

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <deque>
#include <iostream>
#include <mutex>
#include <thread>
#include <vector>

struct FeatureEvent {
    std::uint64_t cell_id;
    std::uint64_t timestamp_ns;
    float signal_score;
    float uplift_weight;
};

struct BenchStats {
    double p50_ns;
    double p99_ns;
    double throughput_mops;
};

static BenchStats run_lockfree_spsc(std::size_t count) {
    causalstream::LockFreeSpscRing<FeatureEvent, 65536> ring;
    std::vector<double> latencies_ns;
    latencies_ns.reserve(count);

    const auto t_start = std::chrono::steady_clock::now();
    std::thread producer([&]() {
        for (std::uint64_t i = 0; i < count; ++i) {
            const auto now = static_cast<std::uint64_t>(
                std::chrono::steady_clock::now().time_since_epoch().count());
            FeatureEvent ev{i % 1024, now, 0.75F, 0.12F};
            while (!ring.try_push(ev)) {
            }
        }
    });

    std::thread consumer([&]() {
        FeatureEvent out{};
        for (std::size_t i = 0; i < count; ++i) {
            while (!ring.try_pop(out)) {
            }
            const auto now = static_cast<std::uint64_t>(
                std::chrono::steady_clock::now().time_since_epoch().count());
            latencies_ns.push_back(static_cast<double>(now - out.timestamp_ns));
        }
    });

    producer.join();
    consumer.join();
    const auto elapsed_ns = std::chrono::duration<double, std::nano>(
        std::chrono::steady_clock::now() - t_start).count();

    std::sort(latencies_ns.begin(), latencies_ns.end());
    return {
        latencies_ns[latencies_ns.size() / 2],
        latencies_ns[(latencies_ns.size() * 99) / 100],
        (static_cast<double>(count) / (elapsed_ns + 1.0)) * 1000.0,
    };
}

static BenchStats run_mutex_deque(std::size_t count) {
    std::deque<FeatureEvent> queue;
    std::mutex mu;
    std::vector<double> latencies_ns;
    latencies_ns.reserve(count);

    const auto t_start = std::chrono::steady_clock::now();
    std::thread producer([&]() {
        for (std::uint64_t i = 0; i < count; ++i) {
            const auto now = static_cast<std::uint64_t>(
                std::chrono::steady_clock::now().time_since_epoch().count());
            FeatureEvent ev{i % 1024, now, 0.75F, 0.12F};
            while (true) {
                std::lock_guard<std::mutex> lock(mu);
                if (queue.size() < 65535) {
                    queue.push_back(ev);
                    break;
                }
            }
        }
    });

    std::thread consumer([&]() {
        FeatureEvent out{};
        for (std::size_t i = 0; i < count; ++i) {
            while (true) {
                std::lock_guard<std::mutex> lock(mu);
                if (!queue.empty()) {
                    out = queue.front();
                    queue.pop_front();
                    break;
                }
            }
            const auto now = static_cast<std::uint64_t>(
                std::chrono::steady_clock::now().time_since_epoch().count());
            latencies_ns.push_back(static_cast<double>(now - out.timestamp_ns));
        }
    });

    producer.join();
    consumer.join();
    const auto elapsed_ns = std::chrono::duration<double, std::nano>(
        std::chrono::steady_clock::now() - t_start).count();

    std::sort(latencies_ns.begin(), latencies_ns.end());
    return {
        latencies_ns[latencies_ns.size() / 2],
        latencies_ns[(latencies_ns.size() * 99) / 100],
        (static_cast<double>(count) / (elapsed_ns + 1.0)) * 1000.0,
    };
}

static double run_mpmc_lockfree(std::size_t producers, std::size_t consumers, std::size_t per_prod) {
    causalstream::LockFreeMpmcRing<FeatureEvent, 65536> ring;
    const std::size_t total = producers * per_prod;
    std::atomic<std::size_t> popped{0};
    const auto t_start = std::chrono::steady_clock::now();

    std::vector<std::thread> prod_threads;
    std::vector<std::thread> cons_threads;
    for (std::size_t p = 0; p < producers; ++p) {
        prod_threads.emplace_back([&, p]() {
            for (std::size_t i = 0; i < per_prod; ++i) {
                FeatureEvent ev{(p * per_prod + i) % 1024, i, 0.75F, 0.12F};
                while (!ring.try_push(ev)) {
                }
            }
        });
    }
    for (std::size_t c = 0; c < consumers; ++c) {
        cons_threads.emplace_back([&]() {
            FeatureEvent out{};
            for (;;) {
                if (ring.try_pop(out)) {
                    if (popped.fetch_add(1, std::memory_order_relaxed) + 1 >= total) {
                        return;
                    }
                } else if (popped.load(std::memory_order_relaxed) >= total) {
                    return;
                }
            }
        });
    }
    for (auto& t : prod_threads) t.join();
    for (auto& t : cons_threads) t.join();
    const auto elapsed_ns = std::chrono::duration<double, std::nano>(
        std::chrono::steady_clock::now() - t_start).count();
    return (static_cast<double>(total) / (elapsed_ns + 1.0)) * 1000.0;
}

static double run_mpmc_mutex(std::size_t producers, std::size_t consumers, std::size_t per_prod) {
    std::deque<FeatureEvent> queue;
    std::mutex mu;
    const std::size_t total = producers * per_prod;
    std::atomic<std::size_t> popped{0};
    const auto t_start = std::chrono::steady_clock::now();

    std::vector<std::thread> prod_threads;
    std::vector<std::thread> cons_threads;
    for (std::size_t p = 0; p < producers; ++p) {
        prod_threads.emplace_back([&, p]() {
            for (std::size_t i = 0; i < per_prod; ++i) {
                FeatureEvent ev{(p * per_prod + i) % 1024, i, 0.75F, 0.12F};
                for (;;) {
                    std::lock_guard<std::mutex> lock(mu);
                    if (queue.size() < 65535) {
                        queue.push_back(ev);
                        break;
                    }
                }
            }
        });
    }
    for (std::size_t c = 0; c < consumers; ++c) {
        cons_threads.emplace_back([&]() {
            for (;;) {
                if (popped.load(std::memory_order_relaxed) >= total) {
                    return;
                }
                std::lock_guard<std::mutex> lock(mu);
                if (!queue.empty()) {
                    queue.pop_front();
                    if (popped.fetch_add(1, std::memory_order_relaxed) + 1 >= total) {
                        return;
                    }
                }
            }
        });
    }
    for (auto& t : prod_threads) t.join();
    for (auto& t : cons_threads) t.join();
    const auto elapsed_ns = std::chrono::duration<double, std::nano>(
        std::chrono::steady_clock::now() - t_start).count();
    return (static_cast<double>(total) / (elapsed_ns + 1.0)) * 1000.0;
}

int main() {
    constexpr std::size_t kCount = 200000;
    const BenchStats spsc = run_lockfree_spsc(kCount);
    const BenchStats mtx = run_mutex_deque(kCount);
    const double mpmc_lf = run_mpmc_lockfree(4, 4, 25000);
    const double mpmc_mtx = run_mpmc_mutex(4, 4, 25000);
    std::cout << "Mutex Deque Benchmark (" << kCount << " events): P50=" << mtx.p50_ns
              << " ns | P99=" << mtx.p99_ns << " ns | Throughput=" << mtx.throughput_mops
              << " Mops/s\n";
    std::cout << "SPSC Ring Benchmark   (" << kCount << " events): P50=" << spsc.p50_ns
              << " ns | P99=" << spsc.p99_ns << " ns | Throughput=" << spsc.throughput_mops
              << " Mops/s\n";
    std::cout << "MPMC 4P/4C Benchmark  (100000 events): Mutex=" << mpmc_mtx
              << " Mops/s | LockFree=" << mpmc_lf << " Mops/s\n";
    return 0;
}
