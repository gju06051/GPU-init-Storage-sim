#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace gdio_agile {

struct SimQueue {
    void* sq;
    void* cq;
    volatile unsigned* sq_doorbell;
    volatile unsigned* cq_doorbell;
    unsigned qid;
};

// Host-side storage for the upstream AGILE queue pairs. Construct before
// launching the CQ service and close only after the last completion is consumed.
class SimTransport {
public:
    SimTransport(unsigned queue_count, unsigned depth, const std::string& image_spec = {});
    ~SimTransport();
    SimTransport(const SimTransport&) = delete;
    SimTransport& operator=(const SimTransport&) = delete;

    const SimQueue& queue(unsigned index) const { return queues_.at(index); }
    void close();

private:
    std::vector<SimQueue> queues_;
    void* allocation_ = nullptr;
    std::uint64_t id_ = 0;
    int (*unregister_)(std::uint64_t) = nullptr;
};

}  // namespace gdio_agile
