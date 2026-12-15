#include "lockfree_ring.hpp"

#include <cstdint>

struct CFeatureEvent {
    std::uint64_t cell_id;
    std::uint64_t timestamp_ns;
    float signal_score;
    float uplift_weight;
};

using RingHandle = geocausal::LockFreeSpscRing<CFeatureEvent, 4096>;

extern "C" {
void* geo_ring_create() {
    return new RingHandle();
}

void geo_ring_destroy(void* ptr) {
    delete static_cast<RingHandle*>(ptr);
}

int geo_ring_push(void* ptr, std::uint64_t cell_id, std::uint64_t ts_ns, float signal, float uplift) {
    auto* ring = static_cast<RingHandle*>(ptr);
    return ring->try_push(CFeatureEvent{cell_id, ts_ns, signal, uplift}) ? 1 : 0;
}

int geo_ring_pop(
    void* ptr, std::uint64_t* cell_id, std::uint64_t* ts_ns, float* signal, float* uplift
) {
    auto* ring = static_cast<RingHandle*>(ptr);
    CFeatureEvent ev{};
    if (!ring->try_pop(ev)) {
        return 0;
    }
    *cell_id = ev.cell_id;
    *ts_ns = ev.timestamp_ns;
    *signal = ev.signal_score;
    *uplift = ev.uplift_weight;
    return 1;
}
}
