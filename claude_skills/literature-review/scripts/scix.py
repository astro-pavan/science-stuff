#!/usr/bin/env python3
"""SciX / ADS search CLI for the literature-review skill. Prints compact JSON.

  scix.py search "<ADS query>" [--rows 20] [--sort "citation_count desc"] [--refereed]
  scix.py get BIBCODE [BIBCODE ...]
  scix.py cites BIBCODE [--rows 20]          # papers citing BIBCODE
  scix.py refs  BIBCODE [--rows 50]          # papers BIBCODE cites
  scix.py snippets "<ADS query>" --terms "<phrase>" [--rows 10]
      full-text passages around <phrase> (uses body highlighting)

Any search/snippets call can be restricted to a set of bibcodes (e.g. your Zotero
library) with --within FILE (one bibcode per line, or "zotero" for the cached library).
"""

import argparse
import os
import sys

import requests

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import (SCIX_URL, arxiv_id, clean_html, config, die, emit,  # noqa: E402
                    or_query, scix_get, short_authors)

LIST_FIELDS = "id,bibcode,title,author,year,pub,citation_count,doi,identifier,abstract,doctype"
FULL_FIELDS = LIST_FIELDS + ",volume,issue,page,pubdate,keyword,property,aff,read_count"


def compact(doc: dict, abstract_chars: int = 600) -> dict:
    abstract = clean_html(doc.get("abstract", ""))
    if abstract_chars and len(abstract) > abstract_chars:
        abstract = abstract[:abstract_chars].rsplit(" ", 1)[0] + " …"
    out = {
        "bibcode": doc.get("bibcode"),
        "cite": f"{short_authors(doc.get('author'))} {doc.get('year', '')}",
        "title": clean_html((doc.get("title") or [""])[0]),
        "pub": doc.get("pub", ""),
        "citations": doc.get("citation_count", 0),
        "doi": (doc.get("doi") or [""])[0],
        "arxiv": arxiv_id(doc),
        "ads": f"https://ui.adsabs.harvard.edu/abs/{doc.get('bibcode')}",
    }
    if abstract_chars is not None:
        out["abstract"] = abstract
    return out


def within_bibcodes(spec: str) -> list:
    if spec == "zotero":
        from zotero import load_cache
        return [it["bibcode"] for it in load_cache()["items"].values() if it.get("bibcode")]
    with open(spec) as fh:
        return [l.strip() for l in fh if l.strip()]


def query(q: str, fields: str, rows: int, sort: str = None, within: list = None,
          extra: dict = None) -> dict:
    params = {"q": q, "fl": fields, "rows": rows}
    if sort:
        params["sort"] = sort
    if extra:
        params.update(extra)
    if within:
        # bigquery: search restricted to an uploaded bibcode list (max 2000)
        headers = {"Authorization": "Bearer " + config()["scix_api_token"],
                   "Content-Type": "big-query/csv"}
        r = requests.post(f"{SCIX_URL}/search/bigquery", params=params, headers=headers,
                          data="bibcode\n" + "\n".join(within[:2000]), timeout=60)
        r.raise_for_status()
        return r.json()
    return scix_get("/search/query", params)


def cmd_search(a):
    q = a.query + (" property:refereed" if a.refereed else "")
    res = query(q, LIST_FIELDS, a.rows, a.sort, within_bibcodes(a.within) if a.within else None)
    docs = res["response"]["docs"]
    emit({"query": q, "found": res["response"]["numFound"],
          "results": [compact(d, None if a.no_abstract else (0 if a.full_abstract else 600))
                      for d in docs]})


def cmd_get(a):
    q = or_query("bibcode", a.bibcodes)
    res = query(q, FULL_FIELDS, len(a.bibcodes))
    out = []
    for d in res["response"]["docs"]:
        c = compact(d, 0)
        c.update({"authors": d.get("author", []), "volume": d.get("volume", ""),
                  "issue": d.get("issue", ""), "page": (d.get("page") or [""])[0],
                  "pubdate": d.get("pubdate", ""), "keywords": d.get("keyword", []),
                  "doctype": d.get("doctype", "")})
        out.append(c)
    emit({"results": out})


def _relation(a, op):
    q = f'{op}(bibcode:"{a.bibcode}")'
    res = query(q, LIST_FIELDS, a.rows, a.sort)
    emit({"query": q, "found": res["response"]["numFound"],
          "results": [compact(d, None if a.no_abstract else 300) for d in res["response"]["docs"]]})


def _hl(q: str, bibcodes: list, n: int) -> dict:
    """Highlights for specific bibcodes; {bibcode: [snippets]}."""
    res = query(f"({q}) {or_query('bibcode', bibcodes)}", "id,bibcode", len(bibcodes),
                extra={"hl": "true", "hl.fl": "body", "hl.snippets": n})
    hl = res.get("highlighting", {})
    return {d["bibcode"]: hl.get(str(d["id"]), {}).get("body", [])
            for d in res["response"]["docs"]}


def cmd_snippets(a):
    # NB: SciX highlighting is budget-limited server-side: asking for many/long fragments
    # (hl.fragsize, hl.snippets > 3) often returns *empty* highlights. Keep it small and
    # re-query papers that came back empty in small groups.
    terms = a.terms.strip()
    body = terms if terms.startswith(("body:", "(")) else f'body:"{terms}"'
    q = f"{a.query} {body}".strip() if a.query else body
    extra = {"hl": "true", "hl.fl": "body", "hl.snippets": a.snippets}
    res = query(q, LIST_FIELDS, a.rows, a.sort, within_bibcodes(a.within) if a.within else None,
                extra)
    hl = res.get("highlighting", {})
    docs = res["response"]["docs"]
    snips = {d["bibcode"]: hl.get(str(d.get("id")), {}).get("body", []) for d in docs}
    for _ in range(2):
        empty = [b for b, v in snips.items() if not v]
        for i in range(0, len(empty), 2):
            try:
                snips.update({k: v for k, v in _hl(q, empty[i:i + 2], a.snippets).items() if v})
            except requests.HTTPError:
                pass
    out = []
    for d in docs:
        c = compact(d, None)
        c["snippets"] = [clean_html(x) for x in snips.get(d["bibcode"], [])]
        if not c["snippets"]:
            c["note"] = "matched in full text but SciX returned no snippet; use fulltext.py find"
        c["source"] = "scix-snippet"
        out.append(c)
    emit({"query": q, "found": res["response"]["numFound"], "results": out})


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    def common(p, rows=20, sort="score desc"):
        p.add_argument("--rows", type=int, default=rows)
        p.add_argument("--sort", default=sort,
                       help='e.g. "citation_count desc", "date desc", "score desc"')
        p.add_argument("--no-abstract", action="store_true")

    p = sub.add_parser("search"); p.add_argument("query"); common(p)
    p.add_argument("--refereed", action="store_true")
    p.add_argument("--full-abstract", action="store_true")
    p.add_argument("--within", help='bibcode list file, or "zotero"')
    p.set_defaults(fn=cmd_search)

    p = sub.add_parser("get"); p.add_argument("bibcodes", nargs="+"); p.set_defaults(fn=cmd_get)

    p = sub.add_parser("cites"); p.add_argument("bibcode"); common(p, 20, "citation_count desc")
    p.set_defaults(fn=lambda a: _relation(a, "citations"))
    p = sub.add_parser("refs"); p.add_argument("bibcode"); common(p, 50, "citation_count desc")
    p.set_defaults(fn=lambda a: _relation(a, "references"))

    p = sub.add_parser("snippets"); p.add_argument("query", nargs="?", default="")
    p.add_argument("--terms", required=True, help='full-text phrase, or a raw body:(...) clause')
    p.add_argument("--snippets", type=int, default=2, help="per paper; keep <= 3")
    p.add_argument("--within", help='bibcode list file, or "zotero"')
    common(p, 10)
    p.set_defaults(fn=cmd_snippets)

    a = ap.parse_args()
    try:
        a.fn(a)
    except requests.HTTPError as e:
        die(f"SciX HTTP error: {e.response.status_code} {e.response.text[:300]}")


if __name__ == "__main__":
    main()
