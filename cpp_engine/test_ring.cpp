#include "lockfree_ring.hpp"

#include <atomic>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <thread>
#include <vector>

#define CHECK(condition)                                                             \
    do {                                                                             \
        if (!(condition)) {                                                          \
            std::cerr << "CHECK failed: " #condition << " at " << __FILE__ << ":"  \
                      << __LINE__ << "\n";                                           \
            std::abort();                                                            \
        }                                                                            \
    } while (false)

extern "C" {
void* causal_ring_create();
void causal_ring_destroy(void* ptr);
int causal_ring_push(void* ptr, std::uint64_t cell_id, std::uint64_t ts_ns, float signal, float uplift);
int causal_ring_pop(void* ptr, std::uint64_t* cell_id, std::uint64_t* ts_ns, float* signal, float* uplift);
}

static void test_spsc_fifo_and_capacity() {
    causalstream::LockFreeSpscRing<std::uint64_t, 8> ring;
    std::uint64_t out = 0;
    CHECK(!ring.try_pop(out));
    // Capacity 8 stores 7 items because one slot distinguishes full from empty.
    for (std::uint64_t i = 1; i <= 7; ++i) {
        CHECK(ring.try_push(i));
    }
    CHECK(!ring.try_push(99));
    for (std::uint64_t i = 1; i <= 7; ++i) {
        CHECK(ring.try_pop(out));
        CHECK(out == i);
    }
    CHECK(!ring.try_pop(out));
}

static void test_spsc_wraparound() {
    causalstream::LockFreeSpscRing<std::uint64_t, 8> ring;
    std::uint64_t out = 0;
    for (std::uint64_t round = 0; round < 100; ++round) {
        for (std::uint64_t i = 0; i < 5; ++i) {
            CHECK(ring.try_push(round * 100 + i));
        }
        for (std::uint64_t i = 0; i < 5; ++i) {
            CHECK(ring.try_pop(out));
            CHECK(out == round * 100 + i);
        }
    }
}

static void test_mpmc_sequential_and_full() {
    causalstream::LockFreeMpmcRing<std::uint64_t, 4> ring;
    std::uint64_t out = 0;
    // Vyukov MPMC uses per-cell sequence numbers, so all 4 slots are usable.
    CHECK(ring.try_push(10));
    CHECK(ring.try_push(20));
    CHECK(ring.try_push(30));
    CHECK(ring.try_push(40));
    CHECK(!ring.try_push(50));
    CHECK(ring.try_pop(out) && out == 10);
    CHECK(ring.try_push(50));
    CHECK(ring.try_pop(out) && out == 20);
    CHECK(ring.try_pop(out) && out == 30);
    CHECK(ring.try_pop(out) && out == 40);
    CHECK(ring.try_pop(out) && out == 50);
    CHECK(!ring.try_pop(out));
}

static void test_mpmc_concurrent() {
    constexpr std::size_t kProducers = 4;
    constexpr std::size_t kConsumers = 4;
    constexpr std::size_t kPerProducer = 5000;
    constexpr std::size_t kTotal = kProducers * kPerProducer;
    causalstream::LockFreeMpmcRing<std::uint64_t, 1024> ring;
    std::atomic<std::size_t> pushed{0};
    std::atomic<std::size_t> popped{0};
    std::atomic<std::uint64_t> checksum{0};

    std::vector<std::thread> producers;
    std::vector<std::thread> consumers;
    for (std::size_t p = 0; p < kProducers; ++p) {
        producers.emplace_back([&, p]() {
            for (std::size_t i = 0; i < kPerProducer; ++i) {
                const std::uint64_t v = p * kPerProducer + i + 1;
                while (!ring.try_push(v)) {
                }
                pushed.fetch_add(1, std::memory_order_relaxed);
            }
        });
    }
    for (std::size_t c = 0; c < kConsumers; ++c) {
        consumers.emplace_back([&]() {
            std::uint64_t out = 0;
            for (;;) {
                if (ring.try_pop(out)) {
                    checksum.fetch_add(out, std::memory_order_relaxed);
                    if (popped.fetch_add(1, std::memory_order_relaxed) + 1 >= kTotal) {
                        return;
                    }
                } else if (popped.load(std::memory_order_relaxed) >= kTotal) {
                    return;
                }
            }
        });
    }
    for (auto& t : producers) t.join();
    for (auto& t : consumers) t.join();
    CHECK(pushed.load() == kTotal);
    CHECK(popped.load() == kTotal);
    const std::uint64_t expected = (static_cast<std::uint64_t>(kTotal) * (kTotal + 1ULL)) / 2ULL;
    CHECK(checksum.load() == expected);
}

static void test_c_abi_ring() {
    void* handle = causal_ring_create();
    CHECK(handle != nullptr);
    CHECK(causal_ring_push(handle, 7, 123, 0.8F, 0.2F) == 1);
    std::uint64_t cell = 0;
    std::uint64_t ts = 0;
    float signal = 0.0F;
    float uplift = 0.0F;
    CHECK(causal_ring_pop(handle, &cell, &ts, &signal, &uplift) == 1);
    CHECK(cell == 7 && ts == 123);
    CHECK(signal > 0.79F && signal < 0.81F);
    CHECK(uplift > 0.19F && uplift < 0.21F);
    CHECK(causal_ring_pop(handle, &cell, &ts, &signal, &uplift) == 0);
    causal_ring_destroy(handle);
}

int main() {
    test_spsc_fifo_and_capacity();
    test_spsc_wraparound();
    test_mpmc_sequential_and_full();
    test_mpmc_concurrent();
    test_c_abi_ring();
    std::cout << "C++20 ring tests passed: 5/5\n";
    return 0;
}
