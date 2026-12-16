#pragma once

#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <memory>

namespace causalstream {

// Fixed 64-byte cache-line constant avoids compiler/flag-dependent ABI skew (-Winterference-size).
inline constexpr std::size_t kCacheLineSize = 64;

/**
 * Wait-free Single-Producer Single-Consumer (SPSC) ring buffer.
 * Capacity must be a power of two. Zero heap allocations after construction.
 */
template <typename T, std::size_t Capacity>
class LockFreeSpscRing {
    static_assert((Capacity & (Capacity - 1)) == 0 && Capacity >= 2,
                  "Capacity must be a power of two >= 2");

public:
    bool try_push(const T& item) noexcept {
        const std::size_t head = head_.load(std::memory_order_relaxed);
        const std::size_t next = (head + 1) & kMask;
        if (next == cached_tail_) {
            cached_tail_ = tail_.load(std::memory_order_acquire);
            if (next == cached_tail_) {
                return false;
            }
        }
        buffer_[head] = item;
        head_.store(next, std::memory_order_release);
        return true;
    }

    bool try_pop(T& out) noexcept {
        const std::size_t tail = tail_.load(std::memory_order_relaxed);
        if (tail == cached_head_) {
            cached_head_ = head_.load(std::memory_order_acquire);
            if (tail == cached_head_) {
                return false;
            }
        }
        out = buffer_[tail];
        tail_.store((tail + 1) & kMask, std::memory_order_release);
        return true;
    }

private:
    static constexpr std::size_t kMask = Capacity - 1;

    alignas(kCacheLineSize) std::atomic<std::size_t> head_{0};
    alignas(kCacheLineSize) std::size_t cached_tail_{0};
    alignas(kCacheLineSize) std::atomic<std::size_t> tail_{0};
    alignas(kCacheLineSize) std::size_t cached_head_{0};
    alignas(kCacheLineSize) std::array<T, Capacity> buffer_{};
};

/**
 * Bounded Vyukov Lock-Free Multi-Producer Multi-Consumer (MPMC) ring buffer.
 * Pre-allocates slot array once at construction (zero hot-path allocations).
 */
template <typename T, std::size_t Capacity>
class LockFreeMpmcRing {
    static_assert((Capacity & (Capacity - 1)) == 0 && Capacity >= 2,
                  "Capacity must be a power of two >= 2");

    struct alignas(kCacheLineSize) Cell {
        std::atomic<std::size_t> sequence{0};
        T data{};
    };

public:
    LockFreeMpmcRing() : cells_(std::make_unique<Cell[]>(Capacity)) {
        for (std::size_t i = 0; i < Capacity; ++i) {
            cells_[i].sequence.store(i, std::memory_order_relaxed);
        }
    }

    bool try_push(const T& item) noexcept {
        Cell* cell = nullptr;
        std::size_t pos = enqueue_pos_.load(std::memory_order_relaxed);
        for (;;) {
            cell = &cells_[pos & kMask];
            const std::size_t seq = cell->sequence.load(std::memory_order_acquire);
            const auto diff = static_cast<std::intptr_t>(seq) - static_cast<std::intptr_t>(pos);
            if (diff == 0) {
                if (enqueue_pos_.compare_exchange_weak(pos, pos + 1, std::memory_order_relaxed)) {
                    break;
                }
            } else if (diff < 0) {
                return false;
            } else {
                pos = enqueue_pos_.load(std::memory_order_relaxed);
            }
        }
        cell->data = item;
        cell->sequence.store(pos + 1, std::memory_order_release);
        return true;
    }

    bool try_pop(T& out) noexcept {
        Cell* cell = nullptr;
        std::size_t pos = dequeue_pos_.load(std::memory_order_relaxed);
        for (;;) {
            cell = &cells_[pos & kMask];
            const std::size_t seq = cell->sequence.load(std::memory_order_acquire);
            const auto diff =
                static_cast<std::intptr_t>(seq) - static_cast<std::intptr_t>(pos + 1);
            if (diff == 0) {
                if (dequeue_pos_.compare_exchange_weak(pos, pos + 1, std::memory_order_relaxed)) {
                    break;
                }
            } else if (diff < 0) {
                return false;
            } else {
                pos = dequeue_pos_.load(std::memory_order_relaxed);
            }
        }
        out = cell->data;
        cell->sequence.store(pos + Capacity, std::memory_order_release);
        return true;
    }

private:
    static constexpr std::size_t kMask = Capacity - 1;

    std::unique_ptr<Cell[]> cells_;
    alignas(kCacheLineSize) std::atomic<std::size_t> enqueue_pos_{0};
    alignas(kCacheLineSize) std::atomic<std::size_t> dequeue_pos_{0};
};

}  // namespace causalstream
