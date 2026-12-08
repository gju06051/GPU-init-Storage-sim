#include "gids_storage_registry.h"

#include <cassert>
#include <cstdint>
#include <limits>
#include <thread>
#include <vector>

using gids::api::storage_registration;
using gids::api::storage_registry;

int main() {
  const std::uint64_t automatic = std::numeric_limits<std::uint64_t>::max();
  std::uint64_t offset = 123, id = 456;
  storage_registry registry;
  assert(registry.register_window(0x1000, 128, automatic, &offset, &id) == 2);
  assert(registry.unregister_window(1) == 2);
  assert(!registry.configure(0));
  assert(registry.configure(4096));
  assert(registry.configure(4096));
  assert(!registry.configure(512));
  assert(registry.page_size() == 4096);

  std::uint64_t generation = 0;
  std::vector<storage_registration> windows;
  assert(registry.snapshot_if_changed(&generation, &windows));
  assert(generation == 1 && windows.empty());
  assert(!registry.snapshot_if_changed(&generation, &windows));
  assert(!registry.snapshot_if_changed(nullptr, &windows));
  assert(!registry.snapshot_if_changed(&generation, nullptr));

  assert(registry.register_window(0, 128, automatic, &offset, &id) == 1);
  assert(registry.register_window(0x1000, 0, automatic, &offset, &id) == 1);
  assert(registry.register_window(0x1000, 128, 1, &offset, &id) == 1);
  assert(registry.register_window(automatic, 2, automatic, &offset, &id) == 1);
  assert(registry.register_window(0x1000, automatic, automatic, &offset, &id) == 1);
  assert(registry.register_window(0x1000, 128, automatic, nullptr, &id) == 1);
  assert(registry.register_window(0x1000, 128, automatic, &offset, nullptr) == 1);
  assert(registry.register_window(0x1000, 128, automatic, &id, &id) == 1);
  assert(offset == 123 && id == 456);
  assert(!registry.snapshot_if_changed(&generation, &windows));

  assert(registry.register_window(0x1000, 128, automatic, &offset, &id) == 0);
  assert(offset == 0 && id == 1);
  const std::uint64_t first_id = id;
  assert(registry.snapshot_if_changed(&generation, &windows));
  assert(generation == 2 && windows.size() == 1);
  assert(windows[0].address == 0x1000 && windows[0].bytes == 128);
  assert(windows[0].storage_offset == 0 && windows[0].registration_id == first_id);
  assert(registry.register_window(0x107f, 128, automatic, &offset, &id) == 1);
  assert(registry.register_window(0xfff, 2, automatic, &offset, &id) == 1);
  assert(registry.register_window(0x1000, 128, 8192, &offset, &id) == 1);
  assert(registry.register_window(0x2000, 128, 0, &offset, &id) == 1);
  // Adjacent physical ranges do not overlap; partial logical pages are reserved.
  assert(registry.register_window(0x1080, 4097, automatic, &offset, &id) == 0);
  assert(offset == 4096 && id == 2);
  assert(registry.register_window(0x4000, 128, 8192, &offset, &id) == 1);
  assert(registry.register_window(0x4000, 128, 16384, &offset, &id) == 0);
  assert(offset == 16384 && id == 3);
  assert(registry.register_window(0x5000, 128, automatic, &offset, &id) == 0);
  assert(offset == 20480 && id == 4);

  // Removal is visible immediately, without cycles, file size or wall time.
  assert(registry.snapshot_if_changed(&generation, &windows));
  const std::uint64_t old_generation = generation;
  assert(registry.unregister_window(first_id) == 0);
  assert(registry.snapshot_if_changed(&generation, &windows));
  assert(generation == old_generation + 1 && windows.size() == 3);
  assert(registry.unregister_window(first_id) == 1);
  assert(registry.unregister_window(0) == 1);
  assert(!registry.snapshot_if_changed(&generation, &windows));
  // Reusing virtual memory never reuses its retired logical cache identity.
  assert(registry.register_window(0x1000, 128, 0, &offset, &id) == 1);
  assert(registry.register_window(0x1000, 128, automatic, &offset, &id) == 0);
  assert(offset == 24576 && id == 5);

  storage_registry limits;
  assert(limits.configure(4096));
  const std::uint64_t last_page = automatic - (automatic % 4096);
  assert(limits.register_window(0x1000, 1, last_page, &offset, &id) == 1);
  assert(limits.register_window(0x1000, 4096, last_page - 4096, &offset, &id) == 0);
  assert(limits.register_window(0x3000, 1, automatic, &offset, &id) == 1);
  assert(limits.register_window(0x3000, 4096, 0, &offset, &id) == 0);

  storage_registry parallel;
  assert(parallel.configure(4096));
  std::vector<std::thread> workers;
  for (std::uint64_t worker = 0; worker < 8; ++worker) {
    workers.emplace_back([&, worker]() {
      for (std::uint64_t item = 0; item < 8; ++item) {
        std::uint64_t local_offset = 0, local_id = 0;
        assert(parallel.register_window(0x100000 + (worker * 8 + item) * 4096,
                                        128, automatic, &local_offset,
                                        &local_id) == 0);
        assert(local_id != 0 && local_offset % 4096 == 0);
      }
    });
  }
  for (auto &worker : workers) worker.join();
  generation = 0;
  assert(parallel.snapshot_if_changed(&generation, &windows));
  assert(generation == 65 && windows.size() == 64);
  for (std::size_t i = 0; i < windows.size(); ++i) {
    assert(windows[i].storage_offset == i * 4096);
    assert(windows[i].registration_id == i + 1);
    assert(parallel.unregister_window(windows[i].registration_id) == 0);
  }
  assert(parallel.snapshot_if_changed(&generation, &windows));
  assert(generation == 129 && windows.empty());
  return 0;
}
