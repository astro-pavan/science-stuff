---
name: literature-review
description: Explore the scientific literature with SciX/NASA ADS, starting from the user's own Zotero library, and add papers to Zotero. Use when asked to find papers, survey or review the literature on a topic, find what is missing from their library, answer a question from the literature ("which paper shows…", "what value does the literature give for…", "where is X derived/measured"), or add papers to a Zotero collection. For specific questions it gives the paper, the exact paragraphs (page + quote) and the relevant figures, not just summaries.
argument-hint: "<topic or question> | add <bibcodes> to <collection>"
---

# Literature review (SciX + Zotero)

Scripts are in `${CLAUDE_SKILL_DIR}/scripts/`. Run them with `python3 -I <script> …`. Each
prints compact JSON. Credentials live in `~/.config/literature-review/config.yaml`. Never
print, copy or echo that file's contents. Caches are in `~/.cache/literature-review/`.

| Script | Commands |
|---|---|
| `zotero.py` | `sync` · `library --q WORDS [--collection NAME] [--any]` · `collections` · `check BIB…` · `add BIB… --collection NAME [--create-collection] [--tags] [--note \| --notes FILE] [--file-existing] [--dry-run]` |
| `scix.py` | `search "QUERY" [--rows] [--sort] [--refereed] [--within zotero]` · `get BIB…` · `cites BIB` · `refs BIB` · `snippets ["QUERY"] --terms "PHRASE" [--within zotero]` |
| `fulltext.py` | `fetch ID` · `outline ID` · `find ID… --q "…"` / `find --library "WORDS" --q "…"` · `figure ID N` · `page ID P` |

IDs are SciX bibcodes, or `zotero:KEY` for library items without one. Query syntax is in
`references/scix_query_syntax.md`. Read it before writing non-trivial ADS queries.

## Step 0, always: start from the user's library

1. `zotero.py sync` (incremental, about 1 s once cached).
2. `zotero.py library --q "<topic words>" --any` and `zotero.py collections`. Also pull any
   collection whose name matches the topic (`library --collection "Water Worlds"`).
3. These papers are the **seed set**. The user has already judged them relevant, and most
   have PDFs in Zotero. Label every paper you mention either **[in Zotero]** or **[new]**.

## Mode A: explore a topic

1. **What the library already covers.** Summarise the seed papers briefly, grouped by theme
   (or by the user's collections).
2. **Snowball from the seeds.** Run `cites` and `refs` on the 3–6 most central seeds. Count
   how often each new bibcode appears across the seeds. Papers that recur are probably key
   papers the user is missing. Add `useful(...)` and `reviews(...)` queries on the topic.
3. **Fill gaps with searches.** Write 4–8 ADS queries (synonyms, `abs:`/`title:`, field
   anchors, `year:` ranges). Run each sorted by `citation_count desc` (classics) and by
   `date desc` (the last 2–3 years).
4. **Dedupe** against the library (use `zotero.py check`, or the `bibcode`/`doi` in
   `library` output). Judge relevance from the abstracts. Drop papers that are off-topic.
5. **Output**
   ```
   ## Already in your library (N)
   one line per theme, naming the papers

   ## Not in your library: recommended
   ### <Theme>
   - **Author et al. YYYY**, *Title*, Journal. 123 cites · [bibcode](ADS link)
     Why: one sentence on what it contributes / why it matters for this topic.
       (+ "cited by 4 of your seed papers" when that's why it surfaced)

   ## Landscape
   key debates, consensus, open questions; recent directions
   ```
   Finish by offering to add a chosen subset to a named collection (Mode C).

## Mode B: answer a specific question (evidence mode)

The user wants **where** the answer is, not a summary. Answer from text you have read,
not from memory.

1. **Search the user's library first.**
   - Run `fulltext.py find --library "<topic words>" --q "<question terms, "quoted phrases">"`.
     This indexes their Zotero PDFs on demand, and the first run per paper takes a few
     seconds.
   - Run `scix.py snippets --terms "<key phrase>" --within zotero` to catch library papers the
     word match missed.
2. **Then the wider literature.** Run `scix.py snippets "<optional abs: filter>" --terms
   "<key phrase>"`, plus `search` on abstracts. For promising new papers, run
   `fulltext.py find <bibcode> --q …`. If it reports `no_pdf`, use the SciX snippet and say
   it's a snippet.
3. **Read before claiming.** For each candidate hit:
   - read the paragraph and its context (`--context 1`), and widen with another `find`
     or `outline` if needed;
   - for every figure the paragraph cites, or that is relevant, run `fulltext.py figure
     ID N` and **look at the PNG with Read** before describing it.
   Drop hits that turn out not to answer the question.
4. **Output.** Give 2–6 sources, ranked by how directly each answers the question:
   ```
   ## Answer
   2–4 sentences synthesising what the sources say (agreements, spread of values,
   model-dependence), each claim tagged with the source(s) below.

   ## Evidence
   ### Foley 2015, ApJ 812, 36: "The Role of Plate Tectonic–Climate Coupling…" [new]
   [2015ApJ...812...36F](https://ui.adsabs.harvard.edu/abs/2015ApJ...812...36F) · doi:…
   **Says:** the present-day seafloor weathering flux is 1.75×10¹² mol/yr (adopted from Mills et al. 2014).
   **Where:**
   - p. 9 of the arXiv preprint, ¶p9.3: "The current day seafloor weathering flux, F*_sfw,
     is set to 1.75 × 10^12 mol/yr (Mills et al. 2014)."
   - Fig. N, p. M: <what the plot shows that bears on the question: axes, trend, value
     read off (≈, approximate)> · image: <path>
   **Source of text:** PDF (Zotero) | PDF (arXiv preprint) | SciX snippet only (not verified in full text)
   ```
   - Page numbers are **PDF pages of the version fetched**. Results report `source`; for
     `arxiv` say "arXiv preprint p. N", because those pages differ from the journal's.
   - Section labels are best-effort, since some layouts hide subsection headings. Page and
     paragraph id are always reliable. Use `outline` or `page ID P` when the section matters.
   - Text near equations can come out jumbled (subscripts split off, lines reordered). When
     a quote reads oddly, render the page (`fulltext.py page ID P`), look at it, and quote
     what is printed.
   - Quotes are **verbatim** from `find`/`snippets` output: at most about 3 sentences, with
     `…` for cuts. PDF extraction can garble maths (e.g., "CO 2", "10 12"). Tidy the
     notation, but don't change any words or numbers.
   - Cite page and paragraph id (`p4.3`). Give the section when known.
   - If a value comes from another paper ("adopted from Mills et al. 2014"), say so. Offer
     to trace the original.
   - Mark values read off a plot as approximate.
5. Offer to add the **[new]** sources to Zotero with the evidence attached as a note
   (Mode C, `--notes`).

## Mode C: add papers to Zotero

1. `zotero.py add BIB… --collection "<name>" --dry-run`. Match the user's wording to an
   existing collection name from `collections`. Propose a new collection only if none fits.
2. Show the user what will be created, what is already present, and the target collection.
   **Wait for an explicit yes.** Zotero is the user's real library.
3. Run the same command without `--dry-run`. Add `--create-collection` only if the user
   agreed to a new collection. Add `--file-existing` only if they want papers they already
   have to be filed into the collection too.
   Evidence notes: write `{"<bibcode>": "text"}` to a scratch JSON file and pass `--notes`.
4. Report what was created, skipped or failed, using the script's output.

Items are created with metadata only (no PDF upload). That's the user's choice.

## Rules

- **Never invent papers, quotes, numbers or bibcodes.** Every cited paper must have come
  from a script result in this session.
- Separate what a paper states from your own synthesis.
- Zotero: never delete or edit existing items. Writes need confirmation every time,
  unless the user asked for the add in this same message, naming the papers and the
  collection.
- SciX quota is 5000 queries a day. Keep `--rows` 10–25, and reuse results instead of
  re-running queries.
- Don't dump raw JSON on the user. Turn it into the formats above.
- If a script errors (auth, quota, network), report it plainly and continue with whatever
  sources still work.
