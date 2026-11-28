# SciX / ADS query cheat sheet

Use these with `scix.py search "<query>"` and as the optional query of `scix.py snippets`.

## Fields
| Field | Example | Notes |
|---|---|---|
| `abs:` | `abs:"seafloor weathering"` | title + abstract + keywords. The best default for topics. |
| `title:` | `title:"water world"` | |
| `body:` | `body:"ice-albedo feedback"` | full text. Combine with `abs:` to stay on-topic. |
| `full:` | `full:"carbonate-silicate"` | title + abstract + body + acknowledgements. |
| `author:` / `first_author:` | `author:"Abbot, D"` | "Last, F" form. `^Abbot` also means first author. |
| `year:` | `year:2018-2026` | ranges are allowed |
| `bibcode:` | `bibcode:"2018PNAS..115.4105K"` | |
| `doi:` / `identifier:` | `doi:"10.3847/..."`, `identifier:"arXiv:2306.12345"` | |
| `bibstem:` | `bibstem:(ApJ OR PSJ OR AJ)` | journal abbreviations |
| `keyword:` | `keyword:"habitable zone"` | |
| `property:` | `property:refereed`, `property:openaccess` | `--refereed` adds the first one |
| `doctype:` | `doctype:article`, `doctype:eprint` | |
| `collection:` | `collection:astronomy` / `earthscience` / `physics` | |

**Quoting gotcha:** ADS rejects `field:("a" OR "b")` when the values are quoted. Write
`(field:"a" OR field:"b")` instead. The scripts do this for you.

## Operators
- AND is implicit between terms. Use `OR`, `NOT` / `-term`, and parentheses.
- `"exact phrase"`, wildcard `weather*`, and proximity `abs:"seafloor weathering"~3`.
- `=abs:"ocean"` turns off synonym expansion.

## Second-order operators (snowballing)
| Operator | Meaning |
|---|---|
| `citations(bibcode:"X")` | papers that cite X (`scix.py cites X`) |
| `references(bibcode:"X")` | papers X cites (`scix.py refs X`) |
| `useful(abs:"...")` | papers frequently cited by the papers matching the query: **key background papers** |
| `reviews(abs:"...")` | papers that cite many of the matching papers, usually **reviews** |
| `similar(bibcode:"X")` | papers with similar text |
| `trending(abs:"...")` | papers currently being read by people who read the matching papers |

These work on a query, so `useful(abs:"seafloor weathering" abs:exoplanet)` finds the
classic papers a subfield relies on.

## Sorting
`--sort "citation_count desc"` (classics), `"date desc"` (recent), `"score desc"`
(relevance, the default), `"read_count desc"` (currently popular).

## Quota
5000 queries per day. `scix.py` warns when fewer than 200 remain. Reuse results
within a session, and keep `--rows` modest (10–25).
