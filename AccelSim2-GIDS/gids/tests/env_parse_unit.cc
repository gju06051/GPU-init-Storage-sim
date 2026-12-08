#include "gids_env_parse.h"

#include <cassert>
#include <cstdio>

// Exercises the value parsers behind gids_backend_t::env_bool/env_u32/env_u64
// exactly as the backend calls them (getenv value in, verdict out).  The
// backend turns INVALID into an abort with a message; EMPTY means "default".

namespace {

using gids::env::parse_bool;
using gids::env::parse_u64;

void test_bool_accepts_every_historical_spelling_in_any_case() {
  const char *const true_values[] = {"1", "true", "TRUE", "True", "tRuE",
                                     "yes", "YES", "Yes", "on", "ON", "On"};
  const char *const false_values[] = {"0", "false", "FALSE", "False", "no",
                                      "NO", "No", "off", "OFF", "Off"};
  for (const char *value : true_values)
    assert(parse_bool(value) == gids::env::BOOL_TRUE);
  for (const char *value : false_values)
    assert(parse_bool(value) == gids::env::BOOL_FALSE);
  // Surrounding whitespace is tolerated like the integer parser's tail.
  assert(parse_bool(" 1") == gids::env::BOOL_TRUE);
  assert(parse_bool("off ") == gids::env::BOOL_FALSE);
  assert(parse_bool("\tyes\n") == gids::env::BOOL_TRUE);
}

void test_bool_empty_means_default_and_garbage_is_rejected() {
  assert(parse_bool(NULL) == gids::env::BOOL_EMPTY);
  assert(parse_bool("") == gids::env::BOOL_EMPTY);
  assert(parse_bool("   ") == gids::env::BOOL_EMPTY);
  const char *const invalid[] = {"2", "yess", "enable", "t", "y", "n",
                                 "true1", "1 0", "on/off", "null", "-1"};
  for (const char *value : invalid)
    assert(parse_bool(value) == gids::env::BOOL_INVALID);
}

void test_u64_accepts_historical_numeric_forms() {
  unsigned long long out = 7;
  assert(parse_u64("0", &out) == gids::env::U64_VALUE && out == 0);
  assert(parse_u64("4096", &out) == gids::env::U64_VALUE && out == 4096);
  assert(parse_u64("0x1000", &out) == gids::env::U64_VALUE && out == 4096);
  assert(parse_u64("0X10", &out) == gids::env::U64_VALUE && out == 16);
  assert(parse_u64("010", &out) == gids::env::U64_VALUE && out == 8);  // octal
  assert(parse_u64("+12", &out) == gids::env::U64_VALUE && out == 12);
  assert(parse_u64(" 64", &out) == gids::env::U64_VALUE && out == 64);
  assert(parse_u64("64 ", &out) == gids::env::U64_VALUE && out == 64);
  assert(parse_u64("64\t\n", &out) == gids::env::U64_VALUE && out == 64);
  assert(parse_u64("18446744073709551615", &out) == gids::env::U64_VALUE &&
         out == 18446744073709551615ULL);
  // strtoull wraps a negative value; the historical parser accepted it and
  // the stricter one must not change accepted values.
  assert(parse_u64("-1", &out) == gids::env::U64_VALUE &&
         out == 18446744073709551615ULL);
}

void test_u64_empty_means_default_and_trailing_garbage_is_rejected() {
  unsigned long long out = 7;
  assert(parse_u64(NULL, &out) == gids::env::U64_EMPTY);
  assert(parse_u64("", &out) == gids::env::U64_EMPTY);
  assert(parse_u64("  ", &out) == gids::env::U64_EMPTY);
  assert(out == 7);  // untouched on EMPTY
  const char *const invalid[] = {"64MiB", "64k", "1e6", "4096.0", "0x",
                                 "12 34", "abc", "auto", "none", "1,024",
                                 "0x10g"};
  for (const char *value : invalid) {
    out = 7;
    assert(parse_u64(value, &out) == gids::env::U64_INVALID);
    assert(out == 7);  // untouched on INVALID
  }
}

}  // namespace

int main() {
  test_bool_accepts_every_historical_spelling_in_any_case();
  test_bool_empty_means_default_and_garbage_is_rejected();
  test_u64_accepts_historical_numeric_forms();
  test_u64_empty_means_default_and_trailing_garbage_is_rejected();
  std::puts("env_parse_unit: ok");
  return 0;
}
