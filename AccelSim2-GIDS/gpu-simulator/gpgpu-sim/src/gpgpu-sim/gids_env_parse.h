#ifndef GIDS_ENV_PARSE_H
#define GIDS_ENV_PARSE_H

#include <cctype>
#include <cstdlib>
#include <cstring>

namespace gids {
namespace env {

// Pure value parsers behind gids_backend_t::env_*.  They never read the
// environment or abort, so a header unit test can cover every accepted and
// rejected spelling; the backend turns a rejection into a clear abort.
// An empty value always means "use the compiled default".

enum bool_parse_t { BOOL_EMPTY, BOOL_TRUE, BOOL_FALSE, BOOL_INVALID };

inline const char *skip_spaces(const char *text) {
  while (*text && std::isspace(static_cast<unsigned char>(*text))) ++text;
  return text;
}

inline bool only_spaces(const char *text) { return *skip_spaces(text) == 0; }

inline bool equals_ignore_case(const char *text, unsigned length,
                               const char *token) {
  if (std::strlen(token) != length) return false;
  for (unsigned i = 0; i < length; ++i) {
    if (std::tolower(static_cast<unsigned char>(text[i])) != token[i])
      return false;
  }
  return true;
}

// Accepts true/false, yes/no, on/off and 1/0 in any letter case, with
// surrounding whitespace.  Anything else non-empty is BOOL_INVALID.
inline bool_parse_t parse_bool(const char *value) {
  if (!value) return BOOL_EMPTY;
  const char *begin = skip_spaces(value);
  if (!*begin) return BOOL_EMPTY;
  const char *end = begin + std::strlen(begin);
  while (end > begin && std::isspace(static_cast<unsigned char>(end[-1])))
    --end;
  const unsigned length = static_cast<unsigned>(end - begin);
  static const char *const true_tokens[] = {"1", "true", "yes", "on"};
  static const char *const false_tokens[] = {"0", "false", "no", "off"};
  for (const char *token : true_tokens)
    if (equals_ignore_case(begin, length, token)) return BOOL_TRUE;
  for (const char *token : false_tokens)
    if (equals_ignore_case(begin, length, token)) return BOOL_FALSE;
  return BOOL_INVALID;
}

enum u64_parse_t { U64_EMPTY, U64_VALUE, U64_INVALID };

// strtoull with base 0 (decimal, 0x hex, leading-0 octal), exactly as the
// historical parser, but the whole value must be consumed: "64MiB", "1e6"
// or "abc" are U64_INVALID instead of silently becoming 64, 1 or the default.
// Trailing whitespace stays accepted.
inline u64_parse_t parse_u64(const char *value, unsigned long long *out) {
  if (!value || !*skip_spaces(value)) return U64_EMPTY;
  char *end = NULL;
  unsigned long long parsed = std::strtoull(value, &end, 0);
  if (end == value) return U64_INVALID;
  if (!only_spaces(end)) return U64_INVALID;
  *out = parsed;
  return U64_VALUE;
}

}  // namespace env
}  // namespace gids

#endif
