#include "gids_control_phase_trace.h"

#include <cstring>

int main(int argc, char **argv) {
  gids_control_phase_trace_t &trace = gids_control_phase_trace_t::instance();
  const bool pending = argc > 1 && std::strcmp(argv[1], "pending") == 0;
  const bool invalid = argc > 1 && std::strcmp(argv[1], "invalid") == 0;
  for (unsigned long long id = 1; id <= 4; ++id) {
    trace.record("control", id, "created", 10, 0, 0, 4096);
    trace.record("control", id, "admitted", 12, 0, 0, 4096);
    trace.record("control", id, "atomic_acquire", 12, 0, 0, 4096);
    trace.record("control", id, "first_issue", 13, 0, 0, 4096);
    trace.record("control", id, "atomic_read_response", 20, 0, 0, 4096);
    trace.record("control", id, "atomic_write_issue", 21, 0, 0, 4096);
    trace.record("control", id, "atomic_release", 30, 0, 0, 4096);
    trace.record("control", id, "complete", 30, 0, 0, 4096);
    if (!pending)
      trace.record("control", id, "retire", 30, 0, 0, 4096, 0, true, false, 31);
    trace.snapshot(31);
  }
  if (argc > 1 && std::strcmp(argv[1], "control_stress") == 0) {
    for (unsigned long long id = 10; id < 100010; ++id) {
      trace.record("control", id, "created", 100, 0, 0, 4096, 28);
      trace.record("control", id, "link_parent", 100, 0, 17, 4096, 28);
      trace.record("control", id, "admitted", 101, 0, 0, 4096, 28);
      trace.record("control", id, "first_issue", 102, 0, 0, 4096, 28);
      trace.record("control", id, "complete", 200, 0, 0, 4096, 28);
      trace.record("control", id, "retire", 201, 0, 0, 4096, 28, true);
    }
    trace.snapshot(201);
  }
  const bool entities = argc > 1 &&
      (std::strcmp(argv[1], "entities") == 0 ||
       std::strcmp(argv[1], "duplicate_stage") == 0 ||
       std::strcmp(argv[1], "links_overflow") == 0 ||
       std::strcmp(argv[1], "many_entities") == 0 ||
       std::strcmp(argv[1], "entity_pending") == 0 ||
       std::strcmp(argv[1], "interrupted") == 0);
  const bool duplicate_stage = argc > 1 &&
      std::strcmp(argv[1], "duplicate_stage") == 0;
  const bool links_overflow = argc > 1 &&
      std::strcmp(argv[1], "links_overflow") == 0;
  const bool entity_pending = argc > 1 &&
      std::strcmp(argv[1], "entity_pending") == 0;
  const bool many_entities = argc > 1 &&
      std::strcmp(argv[1], "many_entities") == 0;
  if (entities) {
    const unsigned long long count = many_entities ? 256 : 4;
    for (unsigned long long id = 1; id <= count; ++id) {
      trace.record("request", 1000 + id, "admission", 100, 0, 0, 8192);
      trace.record("io_token", 2000 + id, "created", 100);
      trace.record("io_token", 2000 + id, "link_poll_owner", 100,
                   0, 1000 + id);
      if (links_overflow)
        for (unsigned i = 0; i < 16; ++i)
          trace.record("io_token", 2000 + id, "link_parent", 100,
                       0, 3000 + i);
    }
    trace.snapshot(100);
    for (unsigned long long id = 1; id <= count; ++id) {
      trace.record("io_token", 2000 + id, "admission", 101);
      trace.record("io_token", 2000 + id, "submission", 102);
      trace.record("io_token", 2000 + id, "storage_ready", 200,
                   0, 0, 0, 0, false, false, 201);
      trace.record("io_token", 2000 + id, "dma_visible", 210);
      trace.record("io_token", 2000 + id, "cq_visible", 220);
      trace.record("io_token", 2000 + id, "poll", 230);
      trace.record("io_token", 2000 + id, "position_lock", 240);
      if (duplicate_stage)
        trace.record("io_token", 2000 + id, "position_lock", 241);
      trace.record("io_token", 2000 + id, "contiguous_head", 250);
      trace.record("io_token", 2000 + id, "sqhd", 260);
      trace.record("io_token", 2000 + id, "cid_release_control", 270);
      trace.record("io_token", 2000 + id, "cq_resource_release", 280);
      if (!entity_pending) {
        trace.record("io_token", 2000 + id, "cid_release", 281,
                     0, 0, 0, 0, true);
        trace.record("request", 1000 + id, "complete", 300,
                     0, 0, 8192, 0, true);
      }
    }
    trace.snapshot(300);
  }
  if (argc > 1 && std::strcmp(argv[1], "interrupted") == 0) {
    trace.record("request", 9999, "admission", 400, 0, 0, 8192);
    trace.snapshot(401);
    std::_Exit(0);  // Snapshot must survive without singleton/footer teardown.
  }
  if (argc > 1 && std::strcmp(argv[1], "invalid_stage") == 0)
    trace.record("control", 9999, "unsupported_stage", 400);
  if (argc > 1 && std::strcmp(argv[1], "invalid_kind") == 0)
    trace.record("control", 9999, "created", 400, 0, 0, 0, 31);
  if (invalid) trace.record("bad\"label", 9, "created", 50);
  return trace.enabled() ? 0 : 3;
}
