#!/usr/bin/env python3
"""Zotero CLI for the literature-review skill. Prints compact JSON.

  zotero.py sync                         # incremental cache of the whole library
  zotero.py library [--q WORDS] [--collection NAME] [--tag T] [--any] [--limit 50]
  zotero.py collections
  zotero.py check BIBCODE [BIBCODE ...]  # already in Zotero? (by bibcode or DOI)
  zotero.py add BIBCODE [...] --collection NAME [--create-collection] [--tags a,b]
                [--note TEXT | --notes notes.json] [--file-existing] [--dry-run]

Reads only, except `add` (creates items/notes/collections; with --file-existing it also
adds already-present items to the collection). Never deletes anything.
"""

import argparse
import html
import json
import os
import re
import sys

import requests

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import (cache_path, clean_html, die, emit, or_query,  # noqa: E402
                    scix_get, short_authors, zotero_base, zotero_headers)

CACHE_FILE = cache_path("zotero.json")


# --------------------------------------------------------------------------- #
# Cache
# --------------------------------------------------------------------------- #

def load_cache() -> dict:
    try:
        with open(CACHE_FILE) as fh:
            return json.load(fh)
    except FileNotFoundError:
        return {"version": 0, "items": {}, "attachments": {}, "collections": {}}


def save_cache(c: dict):
    tmp = CACHE_FILE + ".tmp"
    with open(tmp, "w") as fh:
        json.dump(c, fh)
    os.replace(tmp, CACHE_FILE)


def _paged(url: str, params: dict):
    start = 0
    while True:
        p = dict(params, start=start, limit=100)
        r = requests.get(url, params=p, headers=zotero_headers(), timeout=60)
        r.raise_for_status()
        batch = r.json()
        yield r, batch
        start += len(batch)
        if not batch or start >= int(r.headers.get("Total-Results", 0)):
            break


def _parse_item(d: dict) -> dict:
    extra = d.get("extra", "") or ""
    bib = re.search(r"ADS Bibcode:\s*(\S+)", extra)
    arx = re.search(r"arXiv:\s*(\d{4}\.\d{4,5})", extra + " " + d.get("url", "") + " "
                    + d.get("archiveID", "")) or re.search(r"arxiv\.org/abs/(\d{4}\.\d{4,5})",
                                                           d.get("url", ""))
    creators = [c.get("lastName") or c.get("name", "") for c in d.get("creators", [])
                if c.get("creatorType", "author") in ("author", "editor")]
    year = re.search(r"\d{4}", d.get("date", "") or "")
    return {
        "key": d["key"], "version": d.get("version"), "type": d.get("itemType"),
        "title": d.get("title", ""), "authors": creators,
        "year": year.group(0) if year else "",
        "pub": d.get("publicationTitle") or d.get("repository") or d.get("proceedingsTitle", ""),
        "doi": (d.get("DOI") or "").strip(),
        "arxiv": arx.group(1) if arx else "",
        "bibcode": bib.group(1) if bib else "",
        "bibcode_source": "extra" if bib else "",
        "abstract": (d.get("abstractNote") or "")[:1500],
        "collections": d.get("collections", []),
        "tags": [t["tag"] for t in d.get("tags", [])],
    }


def _safe_query(q: str, fl: str) -> dict:
    try:
        return scix_get("/search/query", {"q": q, "fl": fl, "rows": 100})
    except requests.HTTPError as e:
        print(f"warning: SciX lookup failed ({e.response.status_code}); "
              "some bibcodes left unresolved", file=sys.stderr)
        return {"response": {"docs": []}}


def _resolve_bibcodes(items: list):
    """Fill in missing bibcodes via SciX DOI / arXiv lookups (batched)."""
    by_doi = {it["doi"].lower(): it for it in items if not it["bibcode"] and it["doi"]}
    by_arx = {it["arxiv"]: it for it in items
              if not it["bibcode"] and not it["doi"] and it["arxiv"]}
    dois = list(by_doi)
    for i in range(0, len(dois), 40):
        chunk = dois[i:i + 40]
        res = _safe_query(or_query("doi", chunk), "bibcode,doi")
        for doc in res["response"]["docs"]:
            for d in doc.get("doi", []) or []:
                it = by_doi.get(d.lower())
                if it and not it["bibcode"]:
                    it["bibcode"], it["bibcode_source"] = doc["bibcode"], "scix-doi"
    arxs = list(by_arx)
    for i in range(0, len(arxs), 40):
        chunk = arxs[i:i + 40]
        res = _safe_query(or_query("identifier", [f"arXiv:{x}" for x in chunk]),
                          "bibcode,identifier")
        for doc in res["response"]["docs"]:
            for ident in doc.get("identifier", []) or []:
                it = by_arx.get(ident.replace("arXiv:", ""))
                if it and not it["bibcode"]:
                    it["bibcode"], it["bibcode_source"] = doc["bibcode"], "scix-arxiv"


def sync(quiet: bool = False) -> dict:
    c = load_cache()
    base = zotero_base()
    since = c.get("version", 0)
    changed, new_version = [], since
    for r, batch in _paged(f"{base}/items", {"since": since, "format": "json"}):
        new_version = int(r.headers.get("Last-Modified-Version", new_version))
        for it in batch:
            d = it["data"]
            t = d.get("itemType")
            if t == "attachment":
                if d.get("contentType") == "application/pdf" and d.get("parentItem") \
                        and d.get("linkMode") in ("imported_file", "imported_url"):
                    c["attachments"][d["key"]] = {"parent": d["parentItem"],
                                                  "filename": d.get("filename", "")}
                else:
                    c["attachments"].pop(d["key"], None)
            elif t in ("note", "annotation"):
                continue
            else:
                changed.append(_parse_item(d))
    if since:
        r = requests.get(f"{base}/deleted", params={"since": since},
                         headers=zotero_headers(), timeout=30)
        r.raise_for_status()
        for k in r.json().get("items", []):
            c["items"].pop(k, None)
            c["attachments"].pop(k, None)
    for it in changed:
        c["items"][it["key"]] = it
    save_cache(c)  # keep the (slow) Zotero download even if SciX lookups fail
    _resolve_bibcodes(changed)
    cols = {}
    for _, batch in _paged(f"{base}/collections", {}):
        for col in batch:
            d = col["data"]
            cols[d["key"]] = {"name": d["name"], "parent": d.get("parentCollection") or None,
                              "n": col["meta"].get("numItems", 0)}
    c["collections"] = cols
    c["version"] = new_version
    save_cache(c)
    items = c["items"].values()
    summary = {"library_version": new_version, "updated_items": len(changed),
               "total_items": len(c["items"]),
               "with_bibcode": sum(1 for i in items if i.get("bibcode")),
               "with_pdf": len({a["parent"] for a in c["attachments"].values()}),
               "collections": len(cols)}
    if not quiet:
        emit(summary)
    return c


# --------------------------------------------------------------------------- #
# Queries on the cache
# --------------------------------------------------------------------------- #

def pdf_attachment(c: dict, item_key: str) -> str:
    for k, a in c["attachments"].items():
        if a["parent"] == item_key:
            return k
    return ""


def find_collection(c: dict, name_or_key: str):
    if name_or_key in c["collections"]:
        return name_or_key
    matches = [k for k, v in c["collections"].items()
               if v["name"].lower() == name_or_key.lower()]
    return matches[0] if matches else None


def row(c: dict, it: dict) -> dict:
    return {"key": it["key"], "cite": f"{short_authors([a + ',' for a in it['authors']])} "
                                      f"{it['year']}",
            "title": clean_html(it["title"]), "pub": it["pub"], "bibcode": it["bibcode"],
            "doi": it["doi"],
            "collections": [c["collections"].get(k, {}).get("name", k) for k in it["collections"]],
            "tags": [t for t in it["tags"] if not t.isdigit()][:6],
            "pdf": bool(pdf_attachment(c, it["key"]))}


def cmd_library(a):
    c = load_cache() if a.no_sync else sync(quiet=True)
    items = list(c["items"].values())
    if a.collection:
        ck = find_collection(c, a.collection)
        if not ck:
            die(f"no collection named {a.collection!r}")
        keep = {ck} | {k for k, v in c["collections"].items() if v["parent"] == ck}
        items = [i for i in items if keep & set(i["collections"])]
    if a.tag:
        items = [i for i in items if a.tag.lower() in (t.lower() for t in i["tags"])]
    scored = []
    words = [w.lower() for w in re.findall(r"[\w\-]+", a.q or "") if len(w) > 2]
    for it in items:
        if words:
            hay = " ".join([it["title"], it["abstract"], " ".join(it["tags"]), it["pub"],
                            " ".join(it["authors"])]).lower()
            hits = sum(1 for w in words if w in hay)
            title_hits = sum(1 for w in words if w in it["title"].lower())
            if (a.any and hits == 0) or (not a.any and hits < len(words)):
                continue
            scored.append((hits + title_hits, it))
        else:
            scored.append((0, it))
    scored.sort(key=lambda s: (-s[0], -(int(s[1]["year"] or 0))))
    emit({"matched": len(scored), "results": [row(c, it) for _, it in scored[:a.limit]]})


def cmd_collections(a):
    c = sync(quiet=True)
    out = []
    def walk(parent, depth):
        for k, v in sorted(c["collections"].items(), key=lambda kv: kv[1]["name"].lower()):
            if v["parent"] == parent:
                out.append({"key": k, "name": ("  " * depth) + v["name"], "items": v["n"]})
                walk(k, depth + 1)
    walk(None, 0)
    emit(out)


def lookup(c: dict, bibcode: str, doi: str = ""):
    for it in c["items"].values():
        if it.get("bibcode") == bibcode or (doi and it.get("doi", "").lower() == doi.lower()):
            return it
    return None


def _scix_records(bibcodes: list) -> dict:
    q = or_query("bibcode", bibcodes)
    fl = ("bibcode,title,author,pubdate,year,pub,volume,issue,page,doi,identifier,abstract,"
          "doctype,keyword")
    res = scix_get("/search/query", {"q": q, "fl": fl, "rows": len(bibcodes)})
    return {d["bibcode"]: d for d in res["response"]["docs"]}


def cmd_check(a):
    c = sync(quiet=True)
    recs = _scix_records(a.bibcodes)
    out = []
    for b in a.bibcodes:
        d = recs.get(b, {})
        it = lookup(c, b, (d.get("doi") or [""])[0])
        out.append({"bibcode": b, "in_zotero": bool(it),
                    **({"key": it["key"], "collections": row(c, it)["collections"]} if it else {}),
                    **({} if d else {"warning": "bibcode not found in SciX"})})
    emit(out)


# --------------------------------------------------------------------------- #
# Adding items
# --------------------------------------------------------------------------- #

DOCTYPE_MAP = {"article": "journalArticle", "eprint": "preprint",
               "inproceedings": "conferencePaper", "abstract": "conferencePaper",
               "book": "book", "inbook": "bookSection", "phdthesis": "thesis",
               "mastersthesis": "thesis", "techreport": "report", "software": "computerProgram"}
_templates = {}


def template(item_type: str) -> dict:
    if item_type not in _templates:
        r = requests.get("https://api.zotero.org/items/new", params={"itemType": item_type},
                         timeout=15)
        r.raise_for_status()
        _templates[item_type] = r.json()
    return dict(_templates[item_type])


def to_zotero(d: dict, collection: str, tags: list) -> dict:
    from common import arxiv_id
    doi = (d.get("doi") or [""])[0]
    arx = arxiv_id(d)
    itype = DOCTYPE_MAP.get(d.get("doctype", "article"), "journalArticle")
    if itype == "journalArticle" and "arXiv" in d.get("pub", "") and not doi:
        itype = "preprint"
    t = template(itype)
    creators = []
    for au in d.get("author", []):
        if "," in au:
            last, first = au.split(",", 1)
            creators.append({"creatorType": "author", "lastName": last.strip(),
                             "firstName": first.strip()})
        else:
            creators.append({"creatorType": "author", "name": au})
    pubdate = (d.get("pubdate") or "").replace("-00", "")
    extra = [f"ADS Bibcode: {d['bibcode']}"] + ([f"arXiv:{arx}"] if arx else [])
    values = {
        "title": clean_html((d.get("title") or [""])[0]).replace("**", ""),
        "creators": creators, "date": pubdate, "abstractNote": clean_html(d.get("abstract", "")),
        "publicationTitle": d.get("pub", ""), "proceedingsTitle": d.get("pub", ""),
        "volume": d.get("volume", ""), "issue": d.get("issue", ""),
        "pages": (d.get("page") or [""])[0], "DOI": doi,
        "url": f"https://doi.org/{doi}" if doi else
               (f"https://arxiv.org/abs/{arx}" if arx else
                f"https://ui.adsabs.harvard.edu/abs/{d['bibcode']}"),
        "repository": "arXiv" if itype == "preprint" else "",
        "archiveID": f"arXiv:{arx}" if (itype == "preprint" and arx) else "",
        "libraryCatalog": "NASA ADS", "extra": "\n".join(extra),
        "tags": [{"tag": x} for x in tags], "collections": [collection] if collection else [],
    }
    for k, v in values.items():
        if k in t and v:
            t[k] = v
    return t


def _post(base: str, payload: list) -> dict:
    r = requests.post(f"{base}/items", json=payload,
                      headers=zotero_headers({"Content-Type": "application/json"}), timeout=60)
    r.raise_for_status()
    return r.json()


def cmd_add(a):
    c = sync(quiet=True)
    base = zotero_base()
    notes = {}
    if a.notes:
        with open(a.notes) as fh:
            notes = json.load(fh)
    elif a.note:
        if len(a.bibcodes) != 1:
            die("--note works with a single bibcode; use --notes FILE for several")
        notes = {a.bibcodes[0]: a.note}

    ck = find_collection(c, a.collection) if a.collection else None
    plan = {"collection": a.collection, "collection_exists": bool(ck), "create": [],
            "already_present": [], "not_found": []}
    if a.collection and not ck and not a.create_collection:
        close = [v["name"] for v in c["collections"].values()
                 if a.collection.lower() in v["name"].lower()
                 or v["name"].lower() in a.collection.lower()]
        die(f"no collection {a.collection!r}; pass --create-collection or use one of: {close}")

    recs = _scix_records(a.bibcodes)
    for b in a.bibcodes:
        d = recs.get(b)
        if not d:
            plan["not_found"].append(b)
            continue
        it = lookup(c, b, (d.get("doi") or [""])[0])
        if it:
            plan["already_present"].append({"bibcode": b, "key": it["key"],
                                            "in_collection": bool(ck and ck in it["collections"])})
        else:
            plan["create"].append({"bibcode": b, "title": clean_html(d["title"][0]),
                                   "cite": f"{short_authors(d.get('author'))} {d.get('year')}"})
    if a.dry_run:
        emit({"dry_run": True, **plan})
        return

    if a.collection and not ck:
        r = requests.post(f"{base}/collections", json=[{"name": a.collection}],
                          headers=zotero_headers({"Content-Type": "application/json"}), timeout=30)
        r.raise_for_status()
        ck = list(r.json()["successful"].values())[0]["key"]
        plan["created_collection"] = ck

    tags = [t.strip() for t in (a.tags or "").split(",") if t.strip()]
    to_create = [p["bibcode"] for p in plan["create"]]
    created, failed = {}, {}
    for i in range(0, len(to_create), 50):
        chunk = to_create[i:i + 50]
        res = _post(base, [to_zotero(recs[b], ck, tags) for b in chunk])
        for idx, v in res.get("successful", {}).items():
            created[chunk[int(idx)]] = v["key"]
        for idx, v in res.get("failed", {}).items():
            failed[chunk[int(idx)]] = v.get("message")

    filed = []
    if a.file_existing and ck:
        for p in plan["already_present"]:
            if p["in_collection"]:
                continue
            it = c["items"][p["key"]]
            r = requests.patch(f"{base}/items/{p['key']}",
                               json={"collections": it["collections"] + [ck]},
                               headers=zotero_headers({"If-Unmodified-Since-Version":
                                                       str(it["version"])}), timeout=30)
            if r.status_code == 204:
                filed.append(p["bibcode"])
            else:
                failed[p["bibcode"]] = f"could not add to collection ({r.status_code})"

    note_keys = {}
    note_payload = []
    for b, text in notes.items():
        parent = created.get(b) or next((p["key"] for p in plan["already_present"]
                                         if p["bibcode"] == b), None)
        if parent:
            body = "".join(f"<p>{html.escape(par)}</p>" for par in text.split("\n") if par.strip())
            note_payload.append((b, {"itemType": "note", "parentItem": parent, "note": body,
                                     "tags": [{"tag": "literature-review"}]}))
    if note_payload:
        res = _post(base, [p for _, p in note_payload])
        for idx, v in res.get("successful", {}).items():
            note_keys[note_payload[int(idx)][0]] = v["key"]

    sync(quiet=True)
    emit({"collection": a.collection, "collection_key": ck, "created": created,
          "already_present": [p["bibcode"] for p in plan["already_present"]],
          "filed_existing": filed, "notes": note_keys, "failed": failed,
          "not_found": plan["not_found"]})


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("sync").set_defaults(fn=lambda a: sync())
    p = sub.add_parser("library")
    p.add_argument("--q", help="words to match in title/abstract/tags/authors")
    p.add_argument("--any", action="store_true", help="match any word (default: all)")
    p.add_argument("--collection"); p.add_argument("--tag")
    p.add_argument("--limit", type=int, default=50)
    p.add_argument("--no-sync", action="store_true")
    p.set_defaults(fn=cmd_library)
    sub.add_parser("collections").set_defaults(fn=cmd_collections)
    p = sub.add_parser("check"); p.add_argument("bibcodes", nargs="+"); p.set_defaults(fn=cmd_check)
    p = sub.add_parser("add"); p.add_argument("bibcodes", nargs="+")
    p.add_argument("--collection"); p.add_argument("--create-collection", action="store_true")
    p.add_argument("--tags"); p.add_argument("--note"); p.add_argument("--notes")
    p.add_argument("--file-existing", action="store_true",
                   help="add already-present items to the collection too")
    p.add_argument("--dry-run", action="store_true")
    p.set_defaults(fn=cmd_add)
    a = ap.parse_args()
    try:
        a.fn(a)
    except requests.HTTPError as e:
        die(f"HTTP error {e.response.status_code} from {e.response.url.split('?')[0]}: "
            f"{e.response.text[:300]}")


if __name__ == "__main__":
    main()
