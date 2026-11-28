#!/usr/bin/env python3
"""Full-text access for the literature-review skill: PDF -> paragraphs + figures.

IDs are SciX bibcodes (2018PNAS..115.4105K) or Zotero item keys (zotero:ABCD1234).

  fulltext.py fetch ID                 # get the PDF (Zotero -> pdf_dir -> arXiv/ADS/publisher/Unpaywall)
  fulltext.py index ID                 # fetch if needed; split into paragraphs, sections, captions
  fulltext.py find ID [ID ...] --q "words or \\"phrases\\"" [--regex] [--top 8] [--context 1]
  fulltext.py find --library "zotero search words" --q "..."   # search your matching Zotero papers
  fulltext.py figure ID N              # crop figure N (+ full page) to PNG; prints paths + caption
  fulltext.py page ID P                # render page P to PNG
  fulltext.py outline ID               # sections, figure captions, paragraph counts

Paragraph ids are "p<page>.<n>". Every result says where the PDF came from.
"""

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import xml.etree.ElementTree as ET
from urllib.parse import unquote

import requests

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import (UA, arxiv_id, cache_path, clean_html, config, die, emit,  # noqa: E402
                    or_query, safe_name, scix_get, short_authors, zotero_base,
                    zotero_headers)

INDEX_VERSION = 4
STOP_SECTIONS = re.compile(r"^(\d+\.?\s*)?(references|bibliography|acknowledge?ments?|"
                           r"literature cited|data availability|author contributions)\b", re.I)
# A caption: "Figure 3." / "Fig. 3 |" / "FIG. 3:" / "Figure 3 Schematic ..." -- but not the
# in-text sentence "Figure 3 shows ...".
CAPTION_RE = re.compile(r"^(?:Figure|Fig\.|FIG\.|FIGURE)\s*(\d+)[a-z]?(?:\s*[.:|—–]|\s+(?=[A-Z(]))\s*")
TABLE_RE = re.compile(r"^(?:Table|TABLE)\s*(\d+|[IVX]+)\b[.:]?\s*")
FIGREF_RE = re.compile(r"\b(?:Fig(?:ure)?s?\.?|FIG\.?)\s*(\d+)", re.I)
HEADING_RE = re.compile(r"^((\d+(\.\d+)*\.?)|[IVX]+\.|[A-H]\.)\s+[A-Z][^.]{1,90}$")


def looks_like_heading(t: str) -> bool:
    words = t.split()
    if not 1 <= len(words) <= 12 or CAPTION_RE.match(t) or "=" in t:
        return False
    if re.fullmatch(r"(\d+\.?\s+)?(Abstract|Introduction|Background|Methods?|Materials and "
                    r"Methods|Model|Models|Observations|Data|Results|Discussion|Conclusions?|"
                    r"Summary|Results and Discussion|Discussion and Conclusions|References|"
                    r"Acknowledge?ments|Appendix( [A-Z])?|Supplementary Information|"
                    r"Methods Summary|Data Availability)", t.strip()):
        return True
    if not (HEADING_RE.match(t) or (t.isupper() and len(words) <= 8)):
        return False
    body = re.sub(r"^((\d+(\.\d+)*\.?)|[IVX]+\.|[A-H]\.)\s+", "", t)
    letters = sum(ch.isalpha() or ch in " -:,?'&" for ch in body)
    return (letters >= 0.9 * len(body) and any(len(w) >= 4 and w.isalpha() for w in
                                               re.findall(r"[^\W\d_]+", body)))


# --------------------------------------------------------------------------- #
# Identity & storage
# --------------------------------------------------------------------------- #

def paper_dir(pid: str) -> str:
    d = cache_path("papers", safe_name(pid), "x")
    return os.path.dirname(d)


def resolve(pid: str) -> dict:
    """Return {'id', 'bibcode', 'zotero_key', 'attachment', 'title', 'cite', 'doi'}."""
    from zotero import load_cache, pdf_attachment
    c = load_cache()
    info = {"id": pid, "bibcode": "", "zotero_key": "", "attachment": "", "title": "",
            "cite": "", "doi": ""}
    item = None
    if pid.startswith("zotero:"):
        item = c["items"].get(pid.split(":", 1)[1])
        if not item:
            die(f"{pid} not in Zotero cache (run zotero.py sync)")
    else:
        info["bibcode"] = pid
        item = next((i for i in c["items"].values() if i.get("bibcode") == pid), None)
    if item:
        info.update(zotero_key=item["key"], attachment=pdf_attachment(c, item["key"]),
                    title=item["title"], doi=item["doi"],
                    cite=f"{short_authors([a + ',' for a in item['authors']])} {item['year']}")
        info["bibcode"] = info["bibcode"] or item.get("bibcode", "")
    return info


# --------------------------------------------------------------------------- #
# Fetching PDFs
# --------------------------------------------------------------------------- #

def _is_pdf(path: str) -> bool:
    with open(path, "rb") as fh:
        return fh.read(5) == b"%PDF-"


def _download(url: str, dest: str, headers: dict = None) -> bool:
    try:
        r = requests.get(url, headers=headers or UA, timeout=60, stream=True,
                         allow_redirects=True)
        if r.status_code != 200:
            return False
        tmp = dest + ".part"
        with open(tmp, "wb") as fh:
            for chunk in r.iter_content(65536):
                fh.write(chunk)
        if not _is_pdf(tmp):
            os.remove(tmp)
            return False
        os.replace(tmp, dest)
        return True
    except requests.RequestException:
        return False


def _scix_record(bibcode: str) -> dict:
    res = scix_get("/search/query", {"q": or_query("bibcode", [bibcode]),
                                     "fl": "bibcode,title,author,year,doi,identifier,pub",
                                     "rows": 1})
    docs = res["response"]["docs"]
    return docs[0] if docs else {}


def _make_filename(doc: dict) -> str:
    """Same naming scheme as research-assistant/library.py."""
    authors = doc.get("author", [])
    first = re.sub(r"[^\w-]", "", authors[0].split(",")[0].strip()) if authors else "Unknown"
    title = re.sub(r"<[^>]+>", "", (doc.get("title") or [""])[0])
    snip = re.sub(r"[^\w-]", "_", "_".join(title.split()[:5]))
    snip = re.sub(r"_+", "_", snip).strip("_")
    return f"{first}_{doc.get('year', 'XXXX')}_{snip}.pdf"


def _esources(bibcode: str) -> list:
    try:
        j = scix_get(f"/resolver/{bibcode}/esource", {})
    except requests.HTTPError:
        return []
    links = j.get("links", {}).get("records", []) if isinstance(j.get("links"), dict) else []
    order = {"EPRINT_PDF": 0, "ADS_PDF": 1, "PUB_PDF": 2, "AUTHOR_PDF": 3}
    links = [l for l in links if l.get("link_type", "").split("|")[-1] in order]
    links.sort(key=lambda l: order[l["link_type"].split("|")[-1]])
    return [l["url"] for l in links if l.get("url")]


def fetch(pid: str) -> dict:
    info = resolve(pid)
    d = paper_dir(pid)
    dest = os.path.join(d, "paper.pdf")
    meta_path = os.path.join(d, "source.json")
    if os.path.exists(dest) and os.path.exists(meta_path):
        with open(meta_path) as fh:
            return {**info, **json.load(fh), "pdf": dest, "status": "cached"}

    tried, source = [], None
    # 1. Zotero stored attachment
    if info["attachment"]:
        tried.append("zotero")
        url = f"{zotero_base()}/items/{info['attachment']}/file"
        if _download(url, dest, zotero_headers()):
            source = "zotero"
    doc = {}
    if not source and info["bibcode"]:
        doc = _scix_record(info["bibcode"])
        info["title"] = info["title"] or clean_html((doc.get("title") or [""])[0])
        info["doi"] = info["doi"] or (doc.get("doi") or [""])[0]
        info["cite"] = info["cite"] or f"{short_authors(doc.get('author'))} {doc.get('year', '')}"
    # 2. Local pdf_dir (research-assistant library)
    pdf_dir = config().get("pdf_dir")
    if not source and pdf_dir and os.path.isdir(pdf_dir) and doc:
        tried.append("pdf_dir")
        names = {_make_filename(doc)}
        ax = arxiv_id(doc)
        if ax:
            names.add(ax.replace("/", "_") + ".pdf")
        for n in names:
            p = os.path.join(pdf_dir, n)
            if os.path.exists(p) and _is_pdf(p):
                shutil.copyfile(p, dest)
                source = "pdf_dir"
                break
    # 3. arXiv directly
    if not source and doc and arxiv_id(doc):
        tried.append("arxiv")
        if _download(f"https://arxiv.org/pdf/{arxiv_id(doc)}", dest):
            source = "arxiv"
    # 4. ADS link resolver (ADS-hosted scans, publisher PDFs when open)
    if not source and info["bibcode"]:
        for url in _esources(info["bibcode"]):
            tried.append(url.split("/")[2])
            if _download(url, dest):
                source = "ads:" + url.split("/")[2]
                break
    # 5. Nature from DOI, then Unpaywall
    doi = info["doi"]
    if not source and doi.startswith("10.1038/"):
        tried.append("nature")
        if _download(f"https://www.nature.com/articles/{doi.split('10.1038/')[-1]}.pdf", dest):
            source = "nature"
    if not source and doi:
        tried.append("unpaywall")
        try:
            r = requests.get(f"https://api.unpaywall.org/v2/{unquote(doi)}",
                             params={"email": config().get("unpaywall_email", "")}, timeout=15)
            if r.ok:
                locs = [r.json().get("best_oa_location") or {}] + (r.json().get("oa_locations") or [])
                for loc in locs:
                    if loc.get("url_for_pdf") and _download(loc["url_for_pdf"], dest):
                        source = "unpaywall"
                        break
        except requests.RequestException:
            pass

    if not source:
        return {**info, "status": "no_pdf", "tried": tried,
                "hint": "use scix.py snippets for full-text passages, or add the PDF to Zotero"}
    meta = {"source": source, "title": info["title"], "cite": info["cite"], "doi": info["doi"]}
    with open(meta_path, "w") as fh:
        json.dump(meta, fh)
    return {**info, **meta, "pdf": dest, "status": "downloaded"}


# --------------------------------------------------------------------------- #
# Indexing
# --------------------------------------------------------------------------- #

def _pages_lines(pdf: str) -> list:
    """[(page_no, width, height, [blocks]); block = [line dicts]] from pdftotext -bbox-layout."""
    x = subprocess.run(["pdftotext", "-bbox-layout", pdf, "-"], capture_output=True,
                       text=True, errors="replace").stdout
    x = re.sub(r"<!DOCTYPE[^>]*>", "", x)
    x = re.sub(r'\sxmlns="[^"]*"', "", x)
    x = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f]", "", x)
    root = ET.fromstring(x)
    pages = []
    for pn, page in enumerate(root.iter("page"), 1):
        blocks = []
        for b in page.iter("block"):
            lines = []
            for l in b.iter("line"):
                words = [w.text or "" for w in l.iter("word")]
                if not words:
                    continue
                lines.append({"x0": float(l.get("xMin")), "y0": float(l.get("yMin")),
                              "x1": float(l.get("xMax")), "y1": float(l.get("yMax")),
                              "text": " ".join(words)})
            if lines:
                blocks.append(lines)
        pages.append((pn, float(page.get("width")), float(page.get("height")), blocks))
    return pages


def _join(lines: list) -> str:
    out = ""
    for l in lines:
        t = l["text"].strip()
        if out.endswith("-") and t[:1].islower():
            out = out[:-1] + t            # re-join hyphenated line break
        else:
            out = (out + " " + t) if out else t
    return out


def _split_block(lines: list) -> list:
    """Split a pdftotext block into paragraphs using indent / gap / short-last-line cues."""
    if len(lines) == 1:
        return [lines]
    left = sorted(l["x0"] for l in lines)[len(lines) // 4]
    right = max(l["x1"] for l in lines)
    heights = sorted(l["y1"] - l["y0"] for l in lines)
    lh = heights[len(heights) // 2] or 10
    paras, cur = [], [lines[0]]
    for prev, l in zip(lines, lines[1:]):
        indent = l["x0"] - left > 0.6 * lh and len(l["text"].split()) > 2
        gap = l["y0"] - prev["y1"] > 0.9 * lh
        short = prev["x1"] < right - 2.5 * lh and prev["text"].rstrip()[-1:] in ".:!?"
        if indent or gap or short:
            paras.append(cur)
            cur = []
        cur.append(l)
    paras.append(cur)
    return paras


def build_index(pdf: str) -> dict:
    pages = _pages_lines(pdf)
    raw = []  # dicts with page, bbox, text
    for pn, w, h, blocks in pages:
        for b in blocks:
            for para in _split_block(b):
                raw.append({"page": pn, "x0": min(l["x0"] for l in para),
                            "y0": min(l["y0"] for l in para),
                            "x1": max(l["x1"] for l in para), "y1": max(l["y1"] for l in para),
                            "text": _join(para), "pw": w, "ph": h})

    # Drop running headers/footers: short lines repeated on many pages, page numbers
    norm = lambda t: re.sub(r"\d+", "#", t.lower())[:60]
    counts = {}
    for r in raw:
        if len(r["text"]) < 90:
            counts[norm(r["text"])] = counts.get(norm(r["text"]), 0) + 1
    npages = len(pages) or 1
    raw = [r for r in raw if not (len(r["text"]) < 90 and counts.get(norm(r["text"]), 0)
                                  >= max(3, npages // 3))
           and not re.fullmatch(r"\s*\d{1,4}\s*", r["text"])]

    # Merge "Figure 1" label blocks with the caption that follows; merge paragraphs that
    # continue across columns/pages (no sentence end + next starts lower-case).
    merged = []
    for r in raw:
        if merged:
            p = merged[-1]
            if re.fullmatch(r"(Figure|Fig\.|FIG\.|Table|TABLE)\s*\d+[.:]?", p["text"].strip()):
                p["text"] += " " + r["text"]
                p["y1"] = max(p["y1"], r["y1"])
                continue
            if (len(p["text"].split()) > 8 and p["text"].rstrip()[-1:] not in ".:!?"
                    and r["text"][:1].islower() and not CAPTION_RE.match(p["text"])):
                p["text"] = (p["text"][:-1] + r["text"]) if p["text"].endswith("-") \
                    else p["text"] + " " + r["text"]
                p.setdefault("cont", []).append(r["page"])
                continue
        merged.append(dict(r))

    paragraphs, figures, tables = [], {}, {}
    section, stop, counter = "", False, {}
    for r in merged:
        t = r["text"].strip()
        words = t.split()
        is_heading = looks_like_heading(t)
        if is_heading or STOP_SECTIONS.match(t) and len(words) <= 4:
            section = t
            stop = bool(STOP_SECTIONS.match(re.sub(r"^\d+(\.\d+)*\.?\s*", "", t)) or
                        STOP_SECTIONS.match(t))
            continue
        cm, tm = CAPTION_RE.match(t), TABLE_RE.match(t)
        kind = "caption" if cm else ("table" if tm else "text")
        if kind == "text" and len(words) < 8:
            continue  # figure-internal labels, axis ticks, stray fragments
        counter[r["page"]] = counter.get(r["page"], 0) + 1
        pid = f"p{r['page']}.{counter[r['page']]}"
        entry = {"id": pid, "page": r["page"], "section": section, "kind": kind, "text": t,
                 "bbox": [round(r["x0"]), round(r["y0"]), round(r["x1"]), round(r["y1"])],
                 "excluded": stop}
        if r.get("cont"):
            entry["continues_on"] = sorted(set(r["cont"]))
        if cm and cm.group(1) not in figures:
            figures[cm.group(1)] = {"fig": int(cm.group(1)), "page": r["page"], "para": pid,
                                    "caption": t, "bbox": entry["bbox"],
                                    "page_size": [r["pw"], r["ph"]]}
        if tm and tm.group(1) not in tables:
            tables[tm.group(1)] = {"table": tm.group(1), "page": r["page"], "para": pid,
                                   "caption": t[:400]}
        paragraphs.append(entry)

    # In-text references to figures
    for p in paragraphs:
        if p["kind"] == "text" and not p["excluded"]:
            refs = sorted({int(n) for n in FIGREF_RE.findall(p["text"])})
            if refs:
                p["figrefs"] = refs
                for n in refs:
                    if str(n) in figures:
                        figures[str(n)].setdefault("referenced_in", []).append(p["id"])
    return {"version": INDEX_VERSION, "pages": len(pages), "paragraphs": paragraphs,
            "figures": [figures[k] for k in sorted(figures, key=int)],
            "tables": list(tables.values())}


def index(pid: str, quiet: bool = True) -> dict:
    d = paper_dir(pid)
    ipath = os.path.join(d, "index.json")
    if os.path.exists(ipath):
        with open(ipath) as fh:
            idx = json.load(fh)
        if idx.get("version") == INDEX_VERSION:
            return idx
    f = fetch(pid)
    if f["status"] == "no_pdf":
        return {"status": "no_pdf", **f}
    idx = build_index(f["pdf"])
    idx["meta"] = {k: f.get(k, "") for k in ("id", "bibcode", "zotero_key", "title", "cite",
                                             "doi", "source")}
    with open(ipath, "w") as fh:
        json.dump(idx, fh)
    return idx


# --------------------------------------------------------------------------- #
# Searching
# --------------------------------------------------------------------------- #

def _terms(q: str):
    phrases = re.findall(r'"([^"]+)"', q)
    rest = re.sub(r'"[^"]+"', " ", q)
    stop = {"the", "and", "for", "with", "that", "this", "from", "what", "which", "are",
            "how", "does", "into", "onto", "between", "over", "than", "about", "is", "of"}
    words = [w for w in re.findall(r"[\w\-^+]+", rest.lower()) if len(w) > 2 and w not in stop]
    return [p.lower() for p in phrases], words


def _stem(w: str) -> str:
    for suf in ("ations", "ation", "ings", "ing", "ies", "es", "s", "ed"):
        if w.endswith(suf) and len(w) - len(suf) >= 4:
            return w[: -len(suf)]
    return w


def score(text: str, phrases, words, rx) -> float:
    t = text.lower()
    if rx:
        return float(len(rx.findall(text)))
    s, distinct = 0.0, 0
    for p in phrases:
        n = t.count(p)
        s += 3 * n
        distinct += n > 0
    for w in words:
        n = len(re.findall(r"\b" + re.escape(_stem(w)), t))
        s += min(n, 5)
        distinct += n > 0
    total = len(phrases) + len(words)
    if not total:
        return 0.0
    coverage = distinct / total
    if coverage < 0.5:
        return 0.0
    return s * coverage ** 2


def find(ids: list, q: str, top: int, context: int, use_regex: bool, include_excluded: bool):
    phrases, words = _terms(q)
    rx = re.compile(q, re.I) if use_regex else None
    hits, skipped = [], []
    indexes = {}
    for pid in ids:
        idx = index(pid)
        if idx.get("status") == "no_pdf":
            skipped.append({"id": pid, "reason": "no_pdf", "tried": idx.get("tried")})
            continue
        indexes[pid] = idx
        for i, p in enumerate(idx["paragraphs"]):
            if p["excluded"] and not include_excluded:
                continue
            s = score(p["text"], phrases, words, rx)
            if s > 0:
                hits.append((s * (1.2 if p["kind"] == "caption" else 1.0), pid, i))
    hits.sort(key=lambda h: -h[0])
    out = []
    for s, pid, i in hits[:top]:
        idx = indexes[pid]
        paras = idx["paragraphs"]
        p = paras[i]
        res = {"paper": idx["meta"], "score": round(s, 2), "id": p["id"], "page": p["page"],
               "section": p["section"], "kind": p["kind"], "text": p["text"]}
        if p.get("continues_on"):
            res["continues_on"] = p["continues_on"]
        if context:
            res["before"] = [q2["text"] for q2 in paras[max(0, i - context):i]
                             if q2["kind"] == "text"]
            res["after"] = [q2["text"] for q2 in paras[i + 1:i + 1 + context]
                            if q2["kind"] == "text"]
        figs = set(p.get("figrefs", []))
        cm = CAPTION_RE.match(p["text"])
        if cm:
            figs.add(int(cm.group(1)))
        if figs:
            res["figures"] = [{"fig": f["fig"], "page": f["page"], "caption": f["caption"][:500]}
                              for f in idx["figures"] if f["fig"] in figs]
        out.append(res)
    return {"query": q, "papers_searched": len(indexes), "skipped": skipped, "hits": out}


# --------------------------------------------------------------------------- #
# Rendering
# --------------------------------------------------------------------------- #

def render(pdf: str, page: int, out_png: str, dpi: int = 110, crop=None) -> str:
    base = out_png[:-4]
    cmd = ["pdftoppm", "-png", "-r", str(dpi), "-f", str(page), "-l", str(page),
           "-singlefile"]
    if crop:
        x, y, w, h = [int(v * dpi / 72) for v in crop]
        cmd += ["-x", str(x), "-y", str(y), "-W", str(w), "-H", str(h)]
    subprocess.run(cmd + [pdf, base], check=True, capture_output=True)
    return base + ".png"


def figure_crop(idx: dict, fig: dict):
    """Estimate the figure's region: from the last body paragraph above the caption
    (overlapping horizontally) down to the caption's bottom edge."""
    pw, ph = fig["page_size"]
    cx0, cy0, cx1, cy1 = fig["bbox"]
    wide = (cx1 - cx0) > 0.55 * pw
    x0, x1 = (18, pw - 18) if wide else (max(0, cx0 - 12), min(pw, cx1 + 12))
    top = 30.0
    for p in idx["paragraphs"]:
        if p["page"] != fig["page"] or p["kind"] != "text":
            continue
        bx0, by0, bx1, by1 = p["bbox"]
        overlaps = bx0 < x1 and bx1 > x0
        if overlaps and by1 <= cy0 - 5 and len(p["text"]) > 200:
            top = max(top, by1 + 4)
    if cy0 - top < 60:  # figure probably on the previous page or below caption
        return None
    return (x0, top, x1 - x0, min(ph, cy1 + 6) - top)


def cmd_figure(a):
    idx = index(a.id)
    if idx.get("status") == "no_pdf":
        emit(idx); return
    fig = next((f for f in idx["figures"] if f["fig"] == a.n), None)
    pdf = os.path.join(paper_dir(a.id), "paper.pdf")
    d = os.path.join(paper_dir(a.id), "figs")
    os.makedirs(d, exist_ok=True)
    if not fig:
        emit({"error": f"no caption for figure {a.n} found",
              "figures": [f["fig"] for f in idx["figures"]]}); return
    page_png = render(pdf, fig["page"], os.path.join(d, f"page{fig['page']}.png"), a.dpi)
    crop = figure_crop(idx, fig)
    crop_png = render(pdf, fig["page"], os.path.join(d, f"fig{a.n}.png"), max(a.dpi, 150),
                      crop) if crop else None
    emit({"paper": idx["meta"], "fig": a.n, "page": fig["page"], "caption": fig["caption"],
          "image": crop_png or page_png, "page_image": page_png,
          "cropped": bool(crop_png), "referenced_in": fig.get("referenced_in", [])})


def cmd_page(a):
    f = fetch(a.id)
    if f["status"] == "no_pdf":
        emit(f); return
    d = os.path.join(paper_dir(a.id), "figs")
    os.makedirs(d, exist_ok=True)
    emit({"image": render(f["pdf"], a.page, os.path.join(d, f"page{a.page}.png"), a.dpi)})


def cmd_outline(a):
    idx = index(a.id)
    if idx.get("status") == "no_pdf":
        emit(idx); return
    secs = []
    for p in idx["paragraphs"]:
        if not secs or secs[-1]["section"] != (p["section"] or "(start)"):
            secs.append({"section": p["section"] or "(start)", "first": p["id"], "n": 0,
                         "excluded": p["excluded"]})
        secs[-1]["n"] += 1
    emit({"paper": idx["meta"], "pages": idx["pages"], "sections": secs,
          "figures": [{"fig": f["fig"], "page": f["page"], "caption": f["caption"][:200]}
                      for f in idx["figures"]],
          "tables": [{"table": t["table"], "page": t["page"], "caption": t["caption"][:150]}
                     for t in idx["tables"]]})


def cmd_find(a):
    ids = list(a.ids)
    if a.library:
        from zotero import load_cache, pdf_attachment
        c = load_cache()
        _, words = _terms(a.library)
        scored = []
        for it in c["items"].values():
            hay = (it["title"] + " " + it["abstract"] + " " + " ".join(it["tags"])).lower()
            n = sum(1 for w in words if _stem(w) in hay)
            if n and n >= max(1, len(words) // 2) and pdf_attachment(c, it["key"]):
                scored.append((n, it))
        scored.sort(key=lambda s: -s[0])
        ids += [it["bibcode"] or f"zotero:{it['key']}" for _, it in scored[:a.max_papers]]
    if not ids:
        die("give paper IDs or --library WORDS")
    emit(find(list(dict.fromkeys(ids)), a.q, a.top, a.context, a.regex, a.include_refs))


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("fetch"); p.add_argument("id")
    p.set_defaults(fn=lambda a: emit(fetch(a.id)))
    p = sub.add_parser("index"); p.add_argument("id")
    p.set_defaults(fn=lambda a: emit({k: v for k, v in index(a.id).items() if k != "paragraphs"}
                                     | {"n_paragraphs": len(index(a.id).get("paragraphs", []))}))
    p = sub.add_parser("find"); p.add_argument("ids", nargs="*")
    p.add_argument("--q", required=True)
    p.add_argument("--library", help="pick papers from your Zotero cache matching these words")
    p.add_argument("--max-papers", type=int, default=12)
    p.add_argument("--top", type=int, default=8)
    p.add_argument("--context", type=int, default=1)
    p.add_argument("--regex", action="store_true")
    p.add_argument("--include-refs", action="store_true",
                   help="also search references/acknowledgements")
    p.set_defaults(fn=cmd_find)
    p = sub.add_parser("figure"); p.add_argument("id"); p.add_argument("n", type=int)
    p.add_argument("--dpi", type=int, default=110); p.set_defaults(fn=cmd_figure)
    p = sub.add_parser("page"); p.add_argument("id"); p.add_argument("page", type=int)
    p.add_argument("--dpi", type=int, default=110); p.set_defaults(fn=cmd_page)
    p = sub.add_parser("outline"); p.add_argument("id"); p.set_defaults(fn=cmd_outline)
    a = ap.parse_args()
    try:
        a.fn(a)
    except requests.HTTPError as e:
        die(f"HTTP error {e.response.status_code}: {e.response.text[:300]}")


if __name__ == "__main__":
    main()
