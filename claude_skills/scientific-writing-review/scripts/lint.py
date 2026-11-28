#!/usr/bin/env python3
"""Mechanical style checks for scientific writing (LaTeX / Markdown / text).

Implements the regex-checkable rules in ../references/minutiae.md (Shorttle's
"Minutiae" plus a few Knapen et al. 2022 points). Every hit is a *candidate*:
a human (or Claude) must check it in context.

Usage:
    lint.py FILE [FILE ...] [--rules W,T1,F] [--bib refs.bib]

Output: one line per hit,  path:line  [RULE]  message  | snippet
"""

import argparse
import os
import re
import sys
from collections import defaultdict

# --------------------------------------------------------------------------- #
# Configuration
# --------------------------------------------------------------------------- #

UNITS = (
    r"(?:km|cm|mm|nm|um|µm|μm|m|s|ms|yr|kyr|Myr|Gyr|Ga|Ma|ka|K|bar|mbar|"
    r"µbar|μbar|Pa|hPa|kPa|MPa|GPa|kg|g|mg|mol|mmol|J|kJ|W|eV|keV|MeV|Hz|"
    r"kHz|MHz|GHz|AU|au|pc|kpc|Mpc|ppm|ppb|ppmv|wt\\?%|M_\\oplus|R_\\oplus)"
)

DISPLAY_ENVS = (
    "equation", "equation*", "align", "align*", "gather", "gather*",
    "multline", "multline*", "eqnarray", "eqnarray*", "displaymath",
)
SKIP_PROSE_ENVS = DISPLAY_ENVS + (
    "table", "table*", "tabular", "tabular*", "deluxetable", "deluxetable*",
    "verbatim", "lstlisting", "minted", "tikzpicture", "figure", "figure*",
    "thebibliography",
)
FIG_ENVS = ("figure", "figure*", "wrapfigure")
# Code/drawing environments: no prose rules at all.
CODE_ENVS = ("tikzpicture", "axis", "pgfpicture", "verbatim", "lstlisting", "minted",
             "Verbatim", "comment", "filecontents", "keywords")

# Simple line-level rules: (id, regex, message). Applied to prose with math masked.
LINE_RULES = [
    ("W1", r"\b(Firstly|Secondly|Thirdly|Fourthly|Lastly)\b",
     "use First/Second/Third/Finally"),
    ("W2", r"\bi\.e\.(?!,)|\be\.g\.(?!,)", "i.e./e.g. should be followed by a comma"),
    ("W2", r"(?<![\w.\\])(ie|eg)(?=[\s,])", "write i.e., / e.g., with full stops and comma"),
    ("W3", r"\b(Moreover|Furthermore|Additionally|In addition)\b",
     "empty connector: try deleting it"),
    ("W4", r"\b(very|extremely|highly|quite|really|incredibly)\b",
     "intensifier: give a magnitude or cut"),
    ("W5", r"\b(certainly plausible|may possibly|might possibly|could potentially|"
           r"may potentially|possibly could|perhaps may|seems? to suggest|"
           r"appears? to indicate)\b", "stacked hedge: pick one level of certainty"),
    ("W6", r"\b(impossible)\b", "'impossible': do you mean impractical or unlikely?"),
    ("W7", r"\b([Ww]e (?:would )?argue)\b", "don't announce arguing; just state it"),
    ("W10", r"\bdata (is|was|has|shows|suggests|indicates)\b", "'data' is plural"),
    ("W11", r"\bamount of (?!gas\b|mass\b|stress\b|biomass\b|flux\b)(\w+s)\b",
     "countable noun? use 'number of'"),
    ("W12", r"\b(advises?|advised|recommends?|recommended)\s+to\s+(?!be\b)\w+",
     "advise/recommend + gerund or clause, not infinitive"),
    ("U1", r"(?<![\w.\-$])\d+(?:\.\d+)?-\d+(?:\.\d+)?(?![\w.\-])",
     "numeric range: use en dash (--)"),
    ("U2", r"(?<![\d.])(?<=\w)\s+(?:-|--)\s+(?!\d)\w", "parenthetical dash: use em dash (---)"),
    ("U3", r"\b\w+, \w+(?: \w+)? (?:and|or) \w+\b",
     "list without serial comma? (low confidence)"),
]

UNIT_TEXT_RE = re.compile(r"(?<![\w.])\d+(?:\.\d+)?(?:\s+|~|(?=[a-zA-Zµμ]))" + UNITS + r"(?![\w])")
UNIT_MATH_RE = re.compile(r"\d\s*\\(?:mathrm|rm|text|textrm)\s*\{?\s*" + UNITS)
SUB_TEXT_RE = re.compile(r"_\{([A-Za-z]{2,})\}|_([A-Za-z]{2,})\b")
CHEM_MATH_RE = re.compile(r"(?<![\\A-Za-z])((?:[A-Z][a-z]?_?\{?\d*\}?){1,4}[A-Z][a-z]?_\{?\d+\}?|"
                          r"[A-Z][a-z]?_\{?\d+\}?(?:[A-Z][a-z]?(?:_\{?\d+\}?)?)*)")
MATHRM_STRIP_RE = re.compile(r"\\(?:mathrm|text|textrm|rm|operatorname|mathit|mathbf|"
                             r"textit|textbf|ce|chem|SI|si|qty|unit)\s*\{[^{}]*\}")

BARE_THIS_RE = re.compile(
    r"^(This|These|It)\s+(is|was|are|were|can|could|may|might|will|would|show|shows|"
    r"showed|mean|means|meant|suggest|suggests|suggested|implies|imply|indicate|"
    r"indicates|lead|leads|led|result|results|allow|allows|give|gives|has|have|"
    r"make|makes|demonstrate|demonstrates|highlight|highlights|reflect|reflects)\b")
# "It is" with a dummy subject ("It is clear that") is not ambiguous; skip it.
DUMMY_IT_RE = re.compile(r"^It\s+(is|was)\s+\w+\s+(that|to|whether)\b")

UNCITED_RE = re.compile(
    r"\b(has|have) been (shown|defined|proposed|suggested|argued|demonstrated|"
    r"reported|found|observed|established)|\bit is (widely |generally |commonly )?"
    r"(thought|accepted|believed|known|assumed)|\bprevious (studies|work|research)|"
    r"\b(many|several|numerous) (studies|authors|works)\b", re.I)
CITE_RE = re.compile(r"\\[a-zA-Z]*cite[a-zA-Z]*\*?(?:\[[^\]]*\]){0,2}\{([^}]*)\}")

ABBREV = ["e.g.", "i.e.", "et al.", "Fig.", "Figs.", "Eq.", "Eqs.", "Sect.", "Sec.",
          "Ref.", "Refs.", "approx.", "cf.", "vs.", "ca.", "No.", "Tab.", "resp.",
          "Dr.", "Prof.", "St."]

# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #

class Hits:
    def __init__(self, allowed):
        self.allowed = allowed
        self.items = []
        self.seen = set()

    def add(self, path, line, rule, msg, snippet=""):
        if self.allowed and not any(rule == a or rule.startswith(a) for a in self.allowed):
            return
        key = (path, line, rule)
        if key in self.seen:
            return
        self.seen.add(key)
        snippet = re.sub(r"\s+", " ", snippet).strip()
        if len(snippet) > 90:
            snippet = snippet[:87] + "..."
        self.items.append((path, line, rule, msg, snippet))


def strip_comment(line):
    return re.sub(r"(?<!\\)%.*$", "", line)


def mask_inline_math(line):
    """Replace $...$ and \\(...\\) with spaces; return (masked, [math segments])."""
    segs = []
    out = list(line)
    for m in re.finditer(r"(?<!\\)\$(?!\$)(.+?)(?<!\\)\$|\\\((.+?)\\\)", line):
        segs.append(m.group(1) if m.group(1) is not None else m.group(2))
        for i in range(m.start(), m.end()):
            out[i] = " "
    return "".join(out), segs


def mask_latex_args(text):
    """Blank out arguments of \\cite, \\ref, \\label, \\url, etc. so they don't trip rules."""
    def blank(m):
        return " " * len(m.group(0))
    text = re.sub(r"\\(?:[a-zA-Z]*cite[a-zA-Z]*|[cC]?ref|autoref|eqref|label|url|href|"
                  r"includegraphics|input|include|bibliography\w*|begin|end|"
                  r"documentclass|usepackage|SI|si|qty|unit|ce)\*?(?:\[[^\]]*\])*\{[^}]*\}",
                  blank, text)
    return text


def check_math(path, ln, seg, hits):
    """T1/T2 checks inside a math segment."""
    if UNIT_MATH_RE.search(seg) and not re.search(r"\\,\s*\\(?:mathrm|rm|text)", seg):
        hits.add(path, ln, "T1", "number + unit in math without \\,", seg)
    seg = re.sub(r"\\(?:label|ref|eqref|tag)\{[^}]*\}", " ", seg)
    stripped = MATHRM_STRIP_RE.sub(" ", seg)
    for m in SUB_TEXT_RE.finditer(stripped):
        word = m.group(1) or m.group(2)
        if word in ("max", "min", "ij", "xy", "xx", "yy", "zz", "xz", "yz"):
            continue
        hits.add(path, ln, "T2", f"text subscript '{word}' should be \\mathrm", seg)
    for m in CHEM_MATH_RE.finditer(stripped):
        hits.add(path, ln, "T2", f"chemical formula '{m.group(0)}' in italic maths: use \\mathrm", seg)


# --------------------------------------------------------------------------- #
# Main per-file lint
# --------------------------------------------------------------------------- #

def lint_file(path, hits, bibfile=None):
    with open(path, encoding="utf-8", errors="replace") as fh:
        raw = fh.read().splitlines()
    is_tex = path.endswith((".tex", ".ltx"))

    lines = [strip_comment(l) for l in raw] if is_tex else raw[:]

    # Skip preamble if there is one.
    start = 0
    if is_tex:
        for i, l in enumerate(lines):
            if r"\begin{document}" in l:
                start = i + 1
                break

    env_stack = []
    paragraphs = []          # list of [(lineno, text)]
    cur_para = []
    fig_labels = []          # (label, lineno) in order of appearance
    refs_order = []          # (label, lineno) first-ref order
    seen_refs = set()
    in_fig = False
    eq_block = []            # lines of current display maths
    last_eq_end = None       # (lineno, ended_with_comma)
    cites = []               # (lineno, [keys])

    def flush_para():
        nonlocal cur_para
        if cur_para:
            paragraphs.append(cur_para)
        cur_para = []

    for idx in range(start, len(lines)):
        ln = idx + 1
        line = lines[idx]
        if is_tex and r"\end{document}" in line:
            break

        # ---- environment tracking --------------------------------------- #
        begins = re.findall(r"\\begin\{([^}]+)\}", line) if is_tex else []
        ends = re.findall(r"\\end\{([^}]+)\}", line) if is_tex else []
        opens_display = is_tex and (any(b in DISPLAY_ENVS for b in begins)
                                    or re.match(r"\s*\\\[", line))
        for b in begins:
            env_stack.append(b)
            if b in FIG_ENVS:
                in_fig = True
        in_display = any(e in DISPLAY_ENVS for e in env_stack) or (
            is_tex and eq_block and not re.search(r"\\\]", "".join(eq_block[-1:])))

        # labels & refs
        if is_tex:
            for lab in re.findall(r"\\label\{([^}]+)\}", line):
                if in_fig:
                    fig_labels.append((lab, ln))
            for grp in re.findall(r"\\(?:[cC]ref|autoref|ref|subref)\*?\{([^}]+)\}", line):
                for lab in grp.split(","):
                    lab = lab.strip()
                    if lab and lab not in seen_refs:
                        seen_refs.add(lab)
                        refs_order.append((lab, ln))
            for m in CITE_RE.finditer(line):
                cites.append((ln, [k.strip() for k in m.group(1).split(",") if k.strip()]))

        # ---- display maths ------------------------------------------------ #
        if opens_display or in_display or (eq_block and is_tex):
            eq_block.append(line)
            for seg in [re.sub(r"\\(begin|end)\{[^}]+\}", "", line)]:
                if seg.strip():
                    check_math(path, ln, seg, hits)
            closes = any(e in DISPLAY_ENVS for e in ends) or re.search(r"\\\]\s*$", line)
            if closes:
                body = "\n".join(eq_block)
                body = re.sub(r"\\(begin|end)\{[^}]+\}|\\\[|\\\]|\\label\{[^}]*\}|"
                              r"\\nonumber|\\notag", "", body)
                body = body.rstrip().rstrip("\\").rstrip()
                ended = body[-1:] if body else ""
                if ended and ended not in ",.;:" and not body.endswith(("\\,.", "\\,,")):
                    hits.add(path, ln, "T3", "displayed equation has no closing punctuation",
                             body.splitlines()[-1] if body else "")
                last_eq_end = (ln, ended == ",")
                eq_block = []
            for e in ends:
                if e in env_stack:
                    env_stack.remove(e)
            continue

        for e in ends:
            if e in env_stack:
                env_stack.remove(e)
            if e in FIG_ENVS:
                in_fig = False

        # ---- T4: blank line after equation, sentence continues ------------- #
        if last_eq_end is not None:
            if line.strip() == "":
                if last_eq_end[1]:
                    hits.add(path, last_eq_end[0], "T4",
                             "equation ends with ',' but is followed by a blank line")
                    last_eq_end = None
                else:
                    last_eq_end = (last_eq_end[0], None)  # remember blank seen
            else:
                if last_eq_end[1] is None and re.match(r"\s*[a-z]", line):
                    hits.add(path, ln, "T4",
                             "text continues in lower case after a blank line following an equation",
                             line)
                last_eq_end = None

        if any(e in CODE_ENVS for e in env_stack) or (is_tex and re.match(
                r"\s*\\(draw|node|path|fill|filldraw|coordinate|addplot)\b", line)):
            continue

        # ---- line-level prose rules ------------------------------------- #
        masked, segs = mask_inline_math(line) if is_tex else (line, [])
        for seg in segs:
            check_math(path, ln, seg, hits)
        text = mask_latex_args(masked) if is_tex else masked
        if not is_tex:
            text = re.sub(r"`[^`]*`", lambda m: " " * len(m.group(0)), text)
            text = re.sub(r"^\s*[-*+]\s", "  ", text)  # markdown bullets
        for rid, rx, msg in LINE_RULES:
            for m in re.finditer(rx, text):
                if rid == "U2" and ("---" in text[m.start():m.end()] or "&" in text):
                    continue
                hits.add(path, ln, rid, msg, line.strip())
        # drop TeX lengths (p{3cm}, width=2cm, [2.5mm]) before the unit check
        t1text = re.sub(r"(?<=[{=\[,])\s*-?\d+(?:\.\d+)?(?:cm|mm|pt|em|ex|in)\b", " ", text)
        if is_tex and UNIT_TEXT_RE.search(t1text):
            hits.add(path, ln, "T1", "number and unit: use a thin space \\,", line.strip())

        # ---- paragraph collection for sentence-level checks -------------- #
        prose_ok = not any(e in SKIP_PROSE_ENVS for e in env_stack)
        stripped = line.strip()
        if stripped == "" or (is_tex and re.match(r"\\(section|subsection|subsubsection|"
                                                  r"paragraph|chapter|begin|end|item|"
                                                  r"caption|maketitle)\b", stripped)) \
                or (not is_tex and stripped.startswith("#")):
            flush_para()
            continue
        if prose_ok:
            cur_para.append((ln, line))
    flush_para()

    # ---- sentence / paragraph checks ------------------------------------- #
    for para in paragraphs:
        buf, offsets = "", []
        for ln, t in para:
            if is_tex:
                t, _ = mask_inline_math(t)
                t = re.sub(r"\\[a-zA-Z]*cite[a-zA-Z]*\*?(?:\[[^\]]*\])*\{[^}]*\}", " CITE ", t)
                t = re.sub(r"\\(?:emph|textit|textbf|textrm|text)\{([^}]*)\}", r"\1", t)
                t = re.sub(r"\\[a-zA-Z]+\*?(?:\[[^\]]*\])*(?:\{[^}]*\})?", " ", t)
                t = t.replace("~", " ").replace("{", "").replace("}", "")
            offsets.append((len(buf), ln))
            buf += t + " "
        work = buf
        for a in ABBREV:
            work = work.replace(a, a.replace(".", "\x00"))
        sents = []
        pos = 0
        for m in re.finditer(r"[.!?](?=\s+[A-Z(\\\"'`])", work):
            sents.append((pos, work[pos:m.end()]))
            pos = m.end()
        if work[pos:].strip():
            sents.append((pos, work[pos:]))

        def line_of(off):
            l = offsets[0][1]
            for o, ln in offsets:
                if o <= off:
                    l = ln
            return l

        real = [(o, s.replace("\x00", ".").strip()) for o, s in sents if len(s.split()) >= 3]
        if len(real) > 7:
            hits.add(path, para[0][0], "L2", f"paragraph has {len(real)} sentences",
                     real[0][1])
        for o, s in real:
            lead = len(work[o:]) - len(work[o:].lstrip())
            ln = line_of(o + lead)
            nwords = len(s.split())
            if nwords > 35:
                hits.add(path, ln, "L1", f"sentence has {nwords} words", s)
            if BARE_THIS_RE.match(s) and not DUMMY_IT_RE.match(s):
                hits.add(path, ln, "W9", "bare 'This/These/It': name the noun", s)
            if UNCITED_RE.search(s) and "CITE" not in s and not re.search(r"\(\D*\d{4}\)", s):
                hits.add(path, ln, "C2", "refers to others' work but has no citation", s)

    # ---- figures ---------------------------------------------------------- #
    if is_tex and fig_labels:
        ref_pos = {lab: i for i, (lab, _) in enumerate(refs_order)}
        for lab, ln in fig_labels:
            if lab not in ref_pos:
                hits.add(path, ln, "F1", f"figure '{lab}' is never referenced")
        referenced = [(ref_pos[l], l, ln) for l, ln in fig_labels if l in ref_pos]
        # labels in document order; their first-ref ranks should increase
        for (r1, l1, _), (r2, l2, ln2) in zip(referenced, referenced[1:]):
            if r2 < r1:
                hits.add(path, ln2, "F2",
                         f"figure '{l2}' is first referenced before '{l1}' but appears after it")

    # ---- citation order ---------------------------------------------------- #
    if is_tex and cites:
        years = load_bib_years(path, lines, bibfile)
        for ln, keys in cites:
            ys = []
            for k in keys:
                y = years.get(k)
                if y is None:
                    m = re.search(r"(19|20)\d{2}", k)
                    y = int(m.group(0)) if m else None
                ys.append(y)
            known = [y for y in ys if y is not None]
            if len(known) >= 2 and known != sorted(known):
                hits.add(path, ln, "C1", "citations not in oldest-to-newest order: "
                         + ", ".join(f"{k}({y})" for k, y in zip(keys, ys)))


def load_bib_years(texpath, lines, bibfile):
    cands = []
    if bibfile:
        cands.append(bibfile)
    d = os.path.dirname(os.path.abspath(texpath))
    for l in lines:
        for grp in re.findall(r"\\(?:bibliography|addbibresource)\{([^}]+)\}", l):
            for b in grp.split(","):
                b = b.strip()
                cands.append(os.path.join(d, b if b.endswith(".bib") else b + ".bib"))
    years = {}
    for b in cands:
        if not os.path.exists(b):
            continue
        with open(b, encoding="utf-8", errors="replace") as fh:
            txt = fh.read()
        for m in re.finditer(r"@\w+\s*\{\s*([^,\s]+)\s*,(.*?)(?=\n@|\Z)", txt, re.S):
            ym = re.search(r"\byear\s*=\s*[{\"]?\s*(\d{4})", m.group(2), re.I) or \
                 re.search(r"\bdate\s*=\s*[{\"]?\s*(\d{4})", m.group(2), re.I)
            if ym:
                years[m.group(1)] = int(ym.group(1))
    return years


def expand_inputs(path, seen=None):
    """Return [path] plus any \\input/\\include'd files (recursively)."""
    seen = seen or set()
    if path in seen or not os.path.exists(path):
        return []
    seen.add(path)
    out = [path]
    if path.endswith(".tex"):
        d = os.path.dirname(os.path.abspath(path))
        with open(path, encoding="utf-8", errors="replace") as fh:
            for l in fh:
                l = strip_comment(l)
                for f in re.findall(r"\\(?:input|include|subfile)\{([^}]+)\}", l):
                    f = os.path.join(d, f if f.endswith(".tex") else f + ".tex")
                    out += expand_inputs(os.path.normpath(f), seen)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("files", nargs="+")
    ap.add_argument("--rules", help="comma-separated rule IDs or prefixes, e.g. W,T1,F2")
    ap.add_argument("--bib", help="BibTeX file for citation-order check (C1)")
    ap.add_argument("--no-follow", action="store_true", help="don't follow \\input/\\include")
    args = ap.parse_args()

    allowed = [r.strip() for r in args.rules.split(",")] if args.rules else None
    hits = Hits(allowed)
    files = []
    for f in args.files:
        if os.path.isdir(f):
            for root, _, names in os.walk(f):
                files += [os.path.join(root, n) for n in sorted(names)
                          if n.endswith((".tex", ".md", ".txt"))]
        elif args.no_follow:
            files.append(f)
        else:
            files += expand_inputs(f)
    for f in dict.fromkeys(files):
        lint_file(f, hits, args.bib)

    counts = defaultdict(int)
    for path, line, rule, msg, snip in sorted(hits.items, key=lambda h: (h[0], h[1], h[2])):
        counts[rule] += 1
        print(f"{path}:{line}  [{rule}]  {msg}" + (f"  | {snip}" if snip else ""))
    if counts:
        print("\n# summary: " + ", ".join(f"{k}={v}" for k, v in sorted(counts.items())),
              file=sys.stderr)


if __name__ == "__main__":
    main()
