"""Tables as aligned text, Markdown or CSV, and the reduction of repeated
runs to median [min-max]."""
import csv
import io
import statistics

FORMATS = ("text", "md", "csv")


def fmt(v, spec=".4g"):
    """A cell: '-' for None, numbers with SPEC, anything else as text."""
    if v is None:
        return "-"
    if isinstance(v, bool) or not isinstance(v, (int, float)) or (isinstance(v, int) and spec in (".4g", "auto")):
        return str(v)
    if spec == "auto":
        spec = ".4g" if abs(v) < 1e5 else ".3e"
    return format(v, spec)


def reduce(vals):
    """(median, min, max, n) of the numeric values, None if there are none."""
    vals = [v for v in vals if isinstance(v, (int, float)) and not isinstance(v, bool)]
    if not vals:
        return None
    return statistics.median(vals), min(vals), max(vals), len(vals)


def spread(vals, spec=".4g"):
    """'median [min-max]' of repeated values; the median alone when they agree."""
    r = reduce(vals)
    if r is None:
        return "-"
    med, lo, hi, n = r
    if n == 1 or lo == hi:
        return fmt(med, spec)
    sep = ".." if lo < 0 else "-"
    return f"{fmt(med, spec)} [{fmt(lo, spec)}{sep}{fmt(hi, spec)}]"


def group(recs, keyf):
    """{key: [records]} in first-seen order; records whose key fails are skipped."""
    out = {}
    for r in recs:
        try:
            k = keyf(r)
        except (KeyError, TypeError, AttributeError):
            continue
        out.setdefault(k, []).append(r)
    return out


def _numeric(cell):
    try:
        float(cell.split()[0].rstrip("x%"))
        return True
    except (ValueError, IndexError):
        return cell == "-"


class Table:
    def __init__(self, title, cols, notes=None):
        self.title, self.cols, self.rows, self.notes = title, list(cols), [], list(notes or [])

    def add(self, *cells):
        self.rows.append([fmt(c) for c in cells])

    def note(self, text):
        if text not in self.notes:
            self.notes.append(text)

    def render(self, form="text"):
        right = [i > 0 and all(_numeric(r[i]) for r in self.rows if i < len(r)) for i in range(len(self.cols))]
        if form == "csv":
            buf = io.StringIO()
            w = csv.writer(buf, lineterminator="\n")
            w.writerow(self.cols)
            w.writerows(self.rows)
            return f"# {self.title}\n" + buf.getvalue() + "".join(f"# {n}\n" for n in self.notes)
        if form == "md":
            esc = lambda c: str(c).replace("|", "\\|")
            out = [f"### {self.title}", "", "| " + " | ".join(esc(c) for c in self.cols) + " |",
                   "| " + " | ".join("---:" if r else "---" for r in right) + " |"]
            out += ["| " + " | ".join(esc(c) for c in row) + " |" for row in self.rows]
            return "\n".join(out + ([""] + [f"- {n}" for n in self.notes] if self.notes else [])) + "\n"
        width = [max([len(c)] + [len(r[i]) for r in self.rows if i < len(r)]) for i, c in enumerate(self.cols)]
        line = lambda cells: "  ".join(c.rjust(width[i]) if right[i] else c.ljust(width[i])
                                       for i, c in enumerate(cells)).rstrip()
        out = [f"## {self.title}", line(self.cols)] + [line(r) for r in self.rows]
        return "\n".join(out + [f"  {n}" for n in self.notes]) + "\n"


def render(tables, form="text"):
    return "\n".join(t.render(form) for t in tables if t is not None)
