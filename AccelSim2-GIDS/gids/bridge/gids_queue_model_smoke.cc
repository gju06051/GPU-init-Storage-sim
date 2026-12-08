#include "gids_queue_model.h"

#include <cstdlib>
#include <iostream>
#include <string>
#include <vector>

namespace {

bool check(bool condition, const std::string &message) {
  if (condition) return true;
  std::cerr << "CHECK failed: " << message << std::endl;
  return false;
}

std::vector<gids::gpu_memory_request> make_two_warp_same_page() {
  std::vector<gids::gpu_memory_request> requests;
  for (uint32_t lane = 0; lane < 32; ++lane) {
    requests.push_back({7, 0, 0, lane});
  }
  for (uint32_t lane = 0; lane < 32; ++lane) {
    requests.push_back({7, 0, 1, lane});
  }
  return requests;
}

}  // namespace

int main() {
  gids::queue_model_config config;
  config.num_queues = 1;
  config.sq_depth = 2;
  config.cq_depth = 2;
  config.cid_count = 2;
  config.sq_doorbell_cycles = 3;
  config.cq_doorbell_cycles = 2;
  config.completion_poll_cycles = 5;
  config.coalescing = gids::coalescing_scope::warp;
  gids::bam_queue_model model(config);

  bool ok = true;
  auto sub0 = model.submit(0, 10);
  auto sub1 = model.submit(0, 10);
  auto sub2 = model.submit(0, 10);
  ok &= check(sub0.has_value() && sub1.has_value(),
              "first two SQ submissions should be accepted");
  ok &= check(!sub2.has_value(), "third SQ submission should hit SQ depth");
  ok &= check(sub0->cid == 0 && sub1->cid == 1,
              "CID allocation should start at 0 and 1");
  ok &= check(sub0->visible_cycle == 13 && sub1->visible_cycle == 13,
              "SQ doorbell overhead should delay visibility");
  ok &= check(model.sq_occupancy(0) == 2, "SQ occupancy after submissions");

  ok &= check(model.complete_to_cq(0, sub0->cid, 20).has_value(),
              "first completion should enter CQ");
  ok &= check(model.complete_to_cq(0, sub1->cid, 20).has_value(),
              "second completion should enter CQ");
  ok &= check(!model.complete_to_cq(0, sub1->cid, 20).has_value(),
              "third completion should hit CQ depth");
  ok &= check(model.cq_occupancy(0) == 2, "CQ occupancy after completions");

  auto miss = model.poll_completion(0, 99, 30);
  ok &= check(!miss.has_value(), "polling absent CID should miss");
  auto hit = model.poll_completion(0, sub0->cid, 30);
  ok &= check(hit.has_value(), "polling present CID should hit");
  ok &= check(hit->visible_cycle == 35,
              "completion polling overhead should delay observation");
  ok &= check(model.dequeue_completion(0, sub0->cid, hit->visible_cycle),
              "dequeue should release CQ entry and CID");
  ok &= check(model.sq_occupancy(0) == 1 && model.cq_occupancy(0) == 1,
              "dequeue should reduce SQ and CQ occupancy");

  auto sub3 = model.submit(0, 40);
  ok &= check(sub3.has_value() && sub3->cid == 0,
              "released CID should be reused");

  gids::queue_model_config cid_config = config;
  cid_config.sq_depth = 4;
  cid_config.cq_depth = 4;
  cid_config.cid_count = 1;
  gids::bam_queue_model cid_model(cid_config);
  auto cid0 = cid_model.submit(0, 0);
  auto cid1 = cid_model.submit(0, 0);
  ok &= check(cid0.has_value(), "first one-CID submission should pass");
  ok &= check(!cid1.has_value(), "second one-CID submission should stall");
  ok &= check(cid_model.stats().cid_stalls == 1, "CID stall counter");

  gids::bam_queue_model duplicate_model(cid_config);
  auto dup = duplicate_model.submit(0, 0);
  ok &= check(dup.has_value(), "duplicate model submission");
  ok &= check(duplicate_model.complete_to_cq(0, dup->cid, 5).has_value(),
              "first duplicate-model completion");
  ok &= check(!duplicate_model.complete_to_cq(0, dup->cid, 6).has_value(),
              "duplicate completion should be rejected");
  ok &= check(duplicate_model.stats().bad_cid_rejects == 1,
              "duplicate completion rejection counter");

  gids::bam_queue_model cancel_model(config);
  auto cancel0 = cancel_model.submit(0, 0);
  ok &= check(cancel0.has_value(), "cancel model submission");
  ok &= check(cancel_model.cancel_submission(0, cancel0->cid),
              "cancel should release submitted CID");
  auto cancel1 = cancel_model.submit(0, 1);
  ok &= check(cancel1.has_value(), "submit after cancel");
  ok &= check(cancel_model.stats().cancelled_submissions == 1,
              "cancel counter");

  std::vector<gids::gpu_memory_request> requests = make_two_warp_same_page();
  auto none = model.coalesce(requests, gids::coalescing_scope::none);
  auto warp = model.coalesce(requests, gids::coalescing_scope::warp);
  auto block = model.coalesce(requests, gids::coalescing_scope::block);
  ok &= check(none.size() == 64, "no coalescing should keep all lanes");
  ok &= check(warp.size() == 2, "warp coalescing should create two requests");
  ok &= check(block.size() == 1, "block coalescing should create one request");
  ok &= check(warp[0].merged_count == 32 && warp[1].merged_count == 32,
              "warp coalescing merge counts");
  ok &= check(block[0].merged_count == 64, "block coalescing merge count");

  setenv("GIDS_NUM_QUEUES", "3", 1);
  setenv("GIDS_STORAGE_QUEUE_DEPTH", "9", 1);
  setenv("GIDS_SQ_DEPTH", "5", 1);
  setenv("GIDS_CQ_DEPTH", "6", 1);
  setenv("GIDS_CID_COUNT", "4", 1);
  setenv("GIDS_SQ_DOORBELL_CYCLES", "7", 1);
  setenv("GIDS_CQ_DOORBELL_CYCLES", "8", 1);
  setenv("GIDS_CQ_POLL_CYCLES", "11", 1);
  setenv("GIDS_REQUEST_COALESCING", "block", 1);
  gids::queue_model_config env_config = gids::queue_model_config::from_env();
  ok &= check(env_config.num_queues == 3, "env queue count");
  ok &= check(env_config.sq_depth == 5, "env SQ depth");
  ok &= check(env_config.cq_depth == 6, "env CQ depth");
  ok &= check(env_config.cid_count == 4, "env CID count");
  ok &= check(env_config.sq_doorbell_cycles == 7, "env SQ doorbell cycles");
  ok &= check(env_config.cq_doorbell_cycles == 8, "env CQ doorbell cycles");
  ok &= check(env_config.completion_poll_cycles == 11,
              "env poll cycles");
  ok &= check(env_config.coalescing == gids::coalescing_scope::block,
              "env coalescing scope");

  const auto &stats = model.stats();
  ok &= check(stats.sq_full_stalls == 1, "SQ full stall counter");
  ok &= check(stats.cq_full_stalls == 1, "CQ full stall counter");
  ok &= check(stats.sq_doorbells == 3, "SQ doorbell count");
  ok &= check(stats.cq_doorbells == 1, "CQ doorbell count");
  ok &= check(stats.cq_poll_attempts == 2 && stats.cq_poll_hits == 1 &&
                  stats.cq_poll_misses == 1,
              "poll counters");
  ok &= check(stats.completion_poll_cycles == 10, "poll cycle counter");
  ok &= check(stats.coalescing_saved_requests == 125,
              "coalescing saved request counter");

  std::cout << "gids_queue_model_smoke "
            << (ok ? "PASS" : "FAIL")
            << " submitted=" << stats.submitted
            << " sq_full_stalls=" << stats.sq_full_stalls
            << " cq_full_stalls=" << stats.cq_full_stalls
            << " cid_stalls=" << cid_model.stats().cid_stalls
            << " poll_attempts=" << stats.cq_poll_attempts
            << " coalescing_saved=" << stats.coalescing_saved_requests
            << std::endl;
  return ok ? 0 : 1;
}
