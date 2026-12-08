#include "gids_async.h"
#include <cassert>
int main() {
  gids_async_tokens t;
  auto a = t.submit(0, 2, 10, false), b = t.submit(0, 2, 10, false);
  assert(a && b && a != b);
  assert(t.submit(0, 2, 10, false) == 0);
  assert(t.poll(0, a, 10, true) == 0); // pending never frees a CID
  assert(t.submit(0, 2, 11, false) == 0);
  auto q = t.submit(1, 2, 10, false);
  assert(t.poll(1, a, 10, true) == -1); // wrong QP, same CID and owner
  assert(t.poll(0, a, 11, true) == -1); // foreign owner
  assert(t.complete(0, b)); assert(!t.complete(0, b)); // exactly once
  assert(t.poll(0, b, 10, false) == 1); // query retains ownership
  auto c = t.submit(0, 2, 11, false);
  assert((c & 65535) == (b & 65535) && c != b);
  assert(t.poll(0, b, 11, true) == -1); // new CID owner cannot consume old result
  assert(t.poll(0, b, 10, true) == 1); // completion survives physical CID reuse
  assert(t.poll(0, b, 10, true) == -1);
  assert(!t.complete(0, b)); // late completion cannot mark the new generation
  assert(t.poll(0, b, 10, false) == -1);
  assert(t.complete(0, c) && t.poll(0, c, 11, true) == 1);
  assert(t.complete(0, a) && t.poll(0, a, 10, true) == 1);
  assert(t.complete(1, q) && t.poll(1, q, 10, true) == 1);
  assert(t.submit(0, 1, 10, false) == gids_async_tokens::error); // geometry is immutable
  assert(t.submit(2, 0, 10, false) == gids_async_tokens::error);
  assert(t.submit(2, 65536, 10, false) == gids_async_tokens::error);
  gids_async_tokens wrap;
  uint64_t old = 0;
  for (unsigned i = 0; i < 65535; ++i) {
    auto token = wrap.submit(0, 1, 1, true);
    assert(token && token != gids_async_tokens::error && token != old);
    assert(wrap.complete(0, token) && wrap.poll(0, token, 1, true) == 1);
    old = token;
  }
  assert(wrap.submit(0, 1, 1, true) == gids_async_tokens::error); // no silent wrap/ABA
  assert(wrap.submit(0, 1, 2, true) == gids_async_tokens::error); // new owner cannot reset generation
  auto extended = wrap.submit(0, 1, 1, false);
  assert(extended && extended != old && extended != gids_async_tokens::error);
}
