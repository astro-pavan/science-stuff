"""Shared helpers for the literature-review skill scripts.

Config lives OUTSIDE any repo, at ~/.config/literature-review/config.yaml (chmod 600):
    scix_api_token, zotero_api_key, zotero_user_id, unpaywall_email, pdf_dir
"""

import json
import os
import re
import sys
import time

import requests
import yaml

CONFIG_PATH = os.path.expanduser(
    os.environ.get("LITREVIEW_CONFIG", "~/.config/literature-review/config.yaml"))
CACHE_DIR = os.path.expanduser(
    os.environ.get("LITREVIEW_CACHE", "~/.cache/literature-review"))

SCIX_URL = "https://api.adsabs.harvard.edu/v1"
ZOTERO_URL = "https://api.zotero.org"
UA = {"User-Agent": "Mozilla/5.0 (X11; Linux x86_64; rv:128.0) Gecko/20100101 Firefox/128.0"}

_config = None


def config() -> dict:
    global _config
    if _config is None:
        try:
            with open(CONFIG_PATH) as fh:
                _config = yaml.safe_load(fh) or {}
        except FileNotFoundError:
            die(f"config not found: {CONFIG_PATH}. Create it with scix_api_token, "
                "zotero_api_key, zotero_user_id, unpaywall_email, pdf_dir.")
        if "pdf_dir" in _config:
            _config["pdf_dir"] = os.path.expanduser(_config["pdf_dir"])
    return _config


def cache_path(*parts) -> str:
    p = os.path.join(CACHE_DIR, *parts)
    os.makedirs(os.path.dirname(p), exist_ok=True)
    return p


def safe_name(s: str) -> str:
    """Filesystem-safe version of a bibcode or Zotero key."""
    return re.sub(r"[^\w.+-]", "_", s)


def die(msg: str, code: int = 1):
    print(json.dumps({"error": msg}), file=sys.stdout)
    sys.exit(code)


def emit(obj):
    print(json.dumps(obj, ensure_ascii=False, indent=1))


def clean_html(text: str) -> str:
    if not text:
        return ""
    text = re.sub(r"<SUP>(.*?)</SUP>", r"^\1", text, flags=re.I)
    text = re.sub(r"<SUB>(.*?)</SUB>", r"_\1", text, flags=re.I)
    text = re.sub(r"</?em>", "**", text)  # highlight markers -> markdown bold
    return re.sub(r"<[^>]+>", "", text)


def short_authors(authors: list) -> str:
    """'Smith, J.; Jones, K.; ...' -> 'Smith et al.' / 'Smith & Jones'."""
    last = [a.split(",")[0].strip() for a in (authors or []) if a]
    if not last:
        return "Unknown"
    if len(last) == 1:
        return last[0]
    if len(last) == 2:
        return f"{last[0]} & {last[1]}"
    return f"{last[0]} et al."


def arxiv_id(doc: dict) -> str:
    for ident in doc.get("identifier", []) or []:
        m = re.match(r"(?:arXiv:)?(\d{4}\.\d{4,5}|[a-z\-]+(?:\.[A-Z]{2})?/\d{7})$", ident)
        if m:
            return m.group(1)
    m = re.search(r"arXiv(\d{4})(\d{4,5})", doc.get("bibcode", ""))
    return f"{m.group(1)}.{m.group(2)}" if m else ""


# --------------------------------------------------------------------------- #
# SciX (ADS) API
# --------------------------------------------------------------------------- #

def scix_get(path: str, params: dict, retries: int = 3) -> dict:
    headers = {"Authorization": "Bearer " + config()["scix_api_token"]}
    for attempt in range(retries):
        r = requests.get(f"{SCIX_URL}{path}", params=params, headers=headers, timeout=30)
        if r.status_code == 429:
            reset = int(r.headers.get("X-RateLimit-Reset", time.time() + 60))
            die(f"SciX rate limit reached; resets at {time.ctime(reset)}")
        if r.status_code >= 500 and attempt < retries - 1:
            time.sleep(2 * (attempt + 1))
            continue
        r.raise_for_status()
        remaining = r.headers.get("X-RateLimit-Remaining")
        if remaining is not None and int(remaining) < 200:
            print(f"warning: only {remaining} SciX queries left today", file=sys.stderr)
        return r.json()
    r.raise_for_status()


def or_query(field: str, values) -> str:
    """field:"a" OR field:"b" (ADS rejects field:("a" OR "b") with quoted values)."""
    vals = [str(v).replace('"', '') for v in values]
    return "(" + " OR ".join(f'{field}:"{v}"' for v in vals) + ")"


def scix_post(path: str, payload: dict) -> dict:
    headers = {"Authorization": "Bearer " + config()["scix_api_token"],
               "Content-Type": "application/json"}
    r = requests.post(f"{SCIX_URL}{path}", json=payload, headers=headers, timeout=30)
    r.raise_for_status()
    return r.json()


# --------------------------------------------------------------------------- #
# Zotero API
# --------------------------------------------------------------------------- #

def zotero_base() -> str:
    uid = config().get("zotero_user_id")
    if not uid or not str(uid).isdigit():
        r = requests.get(f"{ZOTERO_URL}/keys/{config()['zotero_api_key']}", timeout=15)
        r.raise_for_status()
        uid = r.json()["userID"]
    return f"{ZOTERO_URL}/users/{uid}"


def zotero_headers(extra: dict = None) -> dict:
    h = {"Zotero-API-Key": config()["zotero_api_key"], "Zotero-API-Version": "3"}
    if extra:
        h.update(extra)
    return h
