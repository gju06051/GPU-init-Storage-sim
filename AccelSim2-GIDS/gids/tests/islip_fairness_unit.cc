#include "local_interconnect.h"

#include <array>
#include <cstdlib>
#include <iostream>
#include <vector>

// Refill the granted input immediately so every listed requester stays eligible.
static void check_grants(Interconnect_type net, const std::vector<unsigned>& ports,
                         unsigned destination, unsigned grant_cycles) {
  inct_config config{16, 16, 2, iSLIP, 0, grant_cycles};
  xbar_router router(0, net, 4, 4, config);
  std::array<unsigned, 8> packets{};
  for (unsigned port : ports) {
    packets[port] = port;
    router.Push(port, destination, &packets[port], 1);
  }

  for (unsigned turn = 0; turn < 16 * ports.size() * grant_cycles; ++turn) {
    router.Advance();
    auto* winner = static_cast<unsigned*>(router.Pop(destination));
    const unsigned expected = ports[(turn / grant_cycles) % ports.size()];
    if (!winner || *winner != expected) {
      std::cerr << "Grant " << turn << " expected input " << expected << ", got "
                << (winner ? static_cast<int>(*winner) : -1) << '\n';
      std::exit(EXIT_FAILURE);
    }
    router.Push(*winner, destination, winner, 1);
  }
}

int main() {
  check_grants(REQ_NET, {0, 1, 2, 3}, 4, 1);
  check_grants(REQ_NET, {1, 3}, 4, 1);
  check_grants(REPLY_NET, {4, 5, 6, 7}, 0, 1);
  check_grants(REQ_NET, {0, 1, 2, 3}, 4, 2);
}
