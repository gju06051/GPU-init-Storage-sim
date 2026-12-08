#!/usr/bin/env python3
"""Map the PTX lines GPGPU-Sim runs to source lines and inlined functions.

GPGPU-Sim's PTX parser rejects -lineinfo's extended `.loc ..., function_name
L, inlined_at F L C` lines and `.section .debug_str`, so simulated binaries
are built without line information. This tool compiles a twin of each module
with `-ptx -lineinfo` and the same options, checks that every function of
the twin has the same instruction sequence as the PTX the simulator parsed,
and then maps a (PTX file, line) of the simulator to the twin's `.loc`: the
source file and line, the innermost inlined function and its call site.

    python3 ptx_lineinfo_map.py check SIM.ptx TWIN.ptx
    python3 ptx_lineinfo_map.py where SIM.ptx TWIN.ptx LINE...

The module API (parse, Mapper) is used by analyze_bottleneck_breakdown.py.
"""
from __future__ import annotations

import re
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path

FUNC_RE = re.compile(r"^\s*(?:\.visible\s+|\.weak\s+|\.extern\s+)*\.(entry|func)\b(.*)$")
LOC_RE = re.compile(r"^\s*\.loc\s+(\d+)\s+(\d+)\s+(\d+)"
                    r"(?:\s*,\s*function_name\s+(\S+?)\s*,\s*inlined_at\s+(\d+)\s+(\d+)\s+(\d+))?")
FILE_RE = re.compile(r'^\s*\.file\s+(\d+)\s+"([^"]*)"')
LABEL_RE = re.compile(r"^\s*[$%\w.]+:\s*$")


def is_library(path):
    """A CUDA toolkit or system header (libcu++ atomics, intrinsics)."""
    return path is None or "/cuda-" in path or path.startswith("/usr/") or "/cuda/" in path


@dataclass
class Loc:
    file: str
    line: int
    func_label: str | None = None
    call_file: str | None = None
    call_line: int | None = None
    # the latest .loc before this one, in the same function, in a project file
    # (the caller's line when nvcc emits a library .loc without inlined_at)
    project: "Loc | None" = None


@dataclass
class Ptx:
    path: Path
    # function name -> [(ptx line number, normalized instruction text, Loc or None)]
    funcs: dict[str, list[tuple[int, str, Loc | None]]] = field(default_factory=dict)
    line_to_inst: dict[int, tuple[str, int]] = field(default_factory=dict)  # line -> (function, ordinal)
    strings: dict[str, str] = field(default_factory=dict)                 # debug-string label -> text


def _func_name(header: str) -> str | None:
    # ".visible .entry NAME(" / ".func (.param .b32 func_retval0) NAME(" / ".func NAME("
    rest = re.sub(r"^\s*\(\s*\.param[^)]*\)\s*", "", header)
    m = re.match(r"\s*([\w$.]+)\s*\(?", rest)
    return m.group(1) if m else None


def parse(path: Path) -> Ptx:
    """Functions, their instructions (in order) and each instruction's latest .loc."""
    out = Ptx(Path(path))
    lines = Path(path).read_text(errors="replace").splitlines()
    # .file directives may follow the functions that use them
    files: dict[int, str] = {int(m.group(1)): m.group(2) for m in map(FILE_RE.match, lines) if m}
    i, n = 0, len(lines)
    while i < n:
        raw = lines[i]
        s = raw.strip()
        if FILE_RE.match(raw):
            i += 1
            continue
        if s.startswith(".section") and ".debug_str" in s:
            i = _parse_strings(lines, i, out.strings)
            continue
        m = FUNC_RE.match(raw)
        if m:
            name = _func_name(m.group(2))
            # find the body's opening brace (or a ';' declaration)
            j = i
            while j < n and "{" not in lines[j] and not lines[j].rstrip().endswith(";"):
                j += 1
            if j >= n or "{" not in lines[j]:
                i = j + 1
                continue
            depth, insts, loc, project = 0, [], None, None
            k = j
            while k < n:
                t = lines[k]
                if k > j or t.strip() != "{":
                    st = t.strip()
                    lm = LOC_RE.match(t)
                    if lm:
                        fl, ln, _c, lab, cf, cl, _cc = lm.groups()
                        loc = Loc(files.get(int(fl), fl), int(ln), lab,
                                  files.get(int(cf), cf) if cf else None, int(cl) if cl else None,
                                  project)
                        if not is_library(loc.file):
                            project = loc
                    elif (st and not st.startswith(("//", ".", "{", "}")) and not LABEL_RE.match(st)
                          and st.endswith(";")):
                        text = re.sub(r"\s+", " ", st.split("//")[0]).strip()
                        out.line_to_inst[k + 1] = (name, len(insts))
                        insts.append((k + 1, text, loc))
                depth += t.count("{") - t.count("}")
                if depth <= 0 and k >= j:
                    break
                k += 1
            out.funcs[name] = insts
            i = k + 1
            continue
        i += 1
    return out


def _parse_strings(lines, i, strings):
    """`.section .debug_str { $L__info_stringN: .b8 95,90,...,0 ... }` -> label -> text."""
    label, buf = None, []
    i += 1
    while i < len(lines):
        s = lines[i].strip()
        if s.startswith("}"):
            break
        m = re.match(r"^([$\w.]+):\s*(.*)$", s)
        if m:
            if label is not None:
                strings[label] = bytes(buf).split(b"\0")[0].decode(errors="replace")
            label, buf = m.group(1), []
            s = m.group(2)
        bm = re.match(r"^\.b8\s+(.*?);?$", s)
        if bm:
            buf.extend(int(v) for v in bm.group(1).replace(";", "").split(",") if v.strip())
        i += 1
    if label is not None:
        strings[label] = bytes(buf).split(b"\0")[0].decode(errors="replace")
    return i + 1


def check(sim: Ptx, twin: Ptx) -> list[str]:
    """Functions whose instruction sequences differ (empty list: equivalent)."""
    bad = []
    for name, insts in sim.funcs.items():
        other = twin.funcs.get(name)
        if other is None or [t for _, t, _ in insts] != [t for _, t, _ in other]:
            bad.append(name)
    return bad


def demangle(names):
    names = list(names)
    if not names:
        return {}
    try:
        out = subprocess.run(["c++filt"], input="\n".join(names), capture_output=True, text=True,
                             check=True).stdout.splitlines()
    except (OSError, subprocess.CalledProcessError):
        out = names
    return dict(zip(names, out))


class Mapper:
    """(simulator PTX path, line) -> source location and innermost inlined function."""

    def __init__(self, pairs):
        # pairs: [(simulator PTX path, twin PTX path)]
        self.sim, self.twin = {}, {}
        for s, t in pairs:
            self.sim[Path(s).name] = parse(Path(s))
            self.twin[Path(s).name] = parse(Path(t))
        labels = set()
        for tw in self.twin.values():
            labels.update(tw.strings.values())
        self.names = demangle(sorted(labels))
        self._idx = {}

    def _index(self, key):
        """(file, line) -> most common (function label, call file, call line) of the twin's .loc there."""
        if key in self._idx:
            return self._idx[key]
        from collections import Counter
        idx = {}
        for insts in self.twin[key].funcs.values():
            for _, _, loc in insts:
                if loc:
                    idx.setdefault((loc.file, loc.line), Counter())[(loc.func_label, loc.call_file, loc.call_line)] += 1
        self._idx[key] = {k: c.most_common(1)[0][0] for k, c in idx.items()}
        return self._idx[key]

    @staticmethod
    def library(path):
        return is_library(path)

    def resolve(self, ptx_file, line, max_depth=12):
        """(enclosing PTX function, first non-library frame's demangled function or None, file, line).

        A frame inside a CUDA/libcu++ header is replaced by its call site, whose
        function is the most common inlined function of the .loc lines there."""
        return self.resolve_chain(ptx_file, line, max_depth)[:4]

    def resolve_chain(self, ptx_file, line, max_depth=12, callers=4):
        """resolve()'s four values plus the project callers above that frame,
        innermost first: [(demangled function or None, file, line of the call)].

        A .loc records one level of inlining (its function and that function's
        call site), so the levels above come from the same inlined copy: the
        nearest earlier instruction of the PTX function whose .loc names the
        caller. A call line's function is the inlined function whose .loc
        lines in that file span it most tightly."""
        key = Path(ptx_file).name
        sim, twin = self.sim.get(key), self.twin.get(key)
        func, loc, inl = self.where(ptx_file, line)
        if loc is None:
            return func, None, None, None, []
        ordinal = sim.line_to_inst[line][1]
        insts = twin.funcs.get(func) or []
        idx = self._index(key)
        label, f, ln, cf, cl = loc.func_label, loc.file, loc.line, loc.call_file, loc.call_line
        for _ in range(max_depth):
            if not self.library(f):
                break
            if cf is None:  # no call site recorded: the caller's latest project line
                if loc.project is not None:
                    p = loc.project
                    label, f, ln, cf, cl = p.func_label, p.file, p.line, p.call_file, p.call_line
                break
            f, ln = cf, cl
            if not self.library(f):  # the exact project line that called the library code
                label = self._function_at(key, f, ln)
                cf, cl = self._site_of(key, insts, ordinal, label)
                break
            label, cf, cl = idx.get((f, ln), (None, None, None))
        name = self._name(twin, label)
        chain = []
        while cf is not None and len(chain) < callers:
            clabel = self._function_at(key, cf, cl)
            chain.append((self._name(twin, clabel) or func, cf, cl))
            cf, cl = self._site_of(key, insts, ordinal, clabel) if clabel else (None, None)
        return func, name, f, ln, chain

    def _function_at(self, key, f, ln, slack=12):
        """The inlined function whose .loc lines in file f span line ln most tightly; a
        function's last call often has no .loc of its own, so a range ending at most
        `slack` lines before ln counts too (the nearest such end)."""
        ranges = self._ranges(key)[0].get(f, ())
        inside = [(hi - lo, lab) for lo, hi, lab in ranges if lo <= ln <= hi]
        if inside:
            return min(inside)[1]
        before = [(ln - hi, lab) for lo, hi, lab in ranges if hi < ln <= hi + slack]
        return min(before)[1] if before else None

    def _site_of(self, key, insts, ordinal, label, reach=4000):
        """Call site of the inlined copy of `label` that holds instruction `ordinal`."""
        for j in range(ordinal, max(-1, ordinal - reach), -1):
            loc = insts[j][2]
            if loc and loc.func_label == label:
                return loc.call_file, loc.call_line
        return self._ranges(key)[1].get(label, (None, None))

    def _name(self, twin, label):
        return self.names.get(twin.strings.get(label, ""), twin.strings.get(label)) if label else None

    def _ranges(self, key):
        """file -> [(first line, last line, function label)] of each inlined function's
        .loc lines, and function label -> its most common call site (file, line)."""
        if ("ranges", key) in self._idx:
            return self._idx[("ranges", key)]
        from collections import Counter
        span, sites = {}, {}
        for insts in self.twin[key].funcs.values():
            for _, _, loc in insts:
                if loc and loc.func_label:
                    lo, hi = span.get((loc.file, loc.func_label), (loc.line, loc.line))
                    span[(loc.file, loc.func_label)] = (min(lo, loc.line), max(hi, loc.line))
                    if loc.call_file:
                        sites.setdefault(loc.func_label, Counter())[(loc.call_file, loc.call_line)] += 1
        ranges = {}
        for (f, lab), (lo, hi) in span.items():
            ranges.setdefault(f, []).append((lo, hi, lab))
        out = (ranges, {lab: c.most_common(1)[0][0] for lab, c in sites.items()})
        self._idx[("ranges", key)] = out
        return out

    def mismatches(self):
        return {k: check(self.sim[k], self.twin[k]) for k in self.sim}

    def where(self, ptx_file: str, line: int):
        """(kernel or .func name, Loc of the twin's instruction, demangled inlined function or None)."""
        key = Path(ptx_file).name
        sim, twin = self.sim.get(key), self.twin.get(key)
        if not sim or line not in sim.line_to_inst:
            return None, None, None
        func, ordinal = sim.line_to_inst[line]
        insts = twin.funcs.get(func) or []
        if ordinal >= len(insts):
            return func, None, None
        loc = insts[ordinal][2]
        inl = None
        if loc and loc.func_label:
            inl = self.names.get(twin.strings.get(loc.func_label, ""), twin.strings.get(loc.func_label))
        return func, loc, inl


def main(argv):
    if len(argv) < 3 or argv[0] not in ("check", "where"):
        print(__doc__)
        return 2
    sim, twin = parse(Path(argv[1])), parse(Path(argv[2]))
    if argv[0] == "check":
        bad = check(sim, twin)
        print(f"{len(sim.funcs)} functions, {sum(len(v) for v in sim.funcs.values())} instructions; "
              f"{len(bad)} differ" + (": " + ", ".join(bad[:5]) if bad else ""))
        return 1 if bad else 0
    m = Mapper([(argv[1], argv[2])])
    for line in map(int, argv[3:]):
        print(line, m.where(argv[1], line))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
