#ifndef BAM_WARP_TRACE_H
#define BAM_WARP_TRACE_H

class warp_inst_t;
class kernel_info_t;
class gpgpu_context;

namespace bam_warp_trace {
// The passive trace is selected once at process startup. Both hot paths skip
// allocation, timestamp reads and PC lookups when tracing is disabled.
extern const bool enabled;
void issue(gpgpu_context &context, const warp_inst_t &inst,
           const kernel_info_t &kernel, unsigned sm, unsigned long long cycle);
void release(unsigned sm, unsigned warp, unsigned reg, unsigned long long cycle);
}

#endif
