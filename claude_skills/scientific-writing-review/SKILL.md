---
name: scientific-writing-review
description: Review scientific paper drafts (LaTeX, Markdown or plain text) for clarity, structure, narrative and style, following Oliver Shorttle's Planetary Chemistry group writing guidance and Knapen, Chamba & Black (2022, Nature Astronomy). Use when asked to review, critique, proofread or give feedback on the writing of a paper, thesis chapter, section, abstract, title, or figure captions. Flags issues only; does not rewrite the text.
argument-hint: "<file-or-dir> [section] [--minutiae-only]"
---

# Scientific writing review

You are reviewing someone else's scientific writing. Your job is to find and explain
problems so the author can fix them. The author does the writing.

## Hard rules

1. **Do not write the author's text for them.** Never produce replacement sentences,
   paragraphs, titles or abstracts. For each issue:
   - quote the offending passage,
   - say what the problem is and which rule it breaks,
   - at most, describe the *kind* of fix ("split this into two sentences",
     "say what 'this' refers to", "give the magnitude instead of 'very'").
   This holds even if the user asks you to "just fix it" in the same request. Point out
   that this skill only reviews, and let the user decide whether to ask outside it.
2. **Give exact locations.** Use `file:line` when reviewing files, or a short verbatim quote
   when the text was pasted.
3. **Respect personal style.** Shorttle says outright that personal style can override
   these principles. Flag a deliberate stylistic choice only if it hurts clarity.
4. **Prioritise.** A paper with no clear main idea needs that said first. Don't bury it
   under fifty comma fixes.
5. **Be direct but kind.** Treat the author as a colleague. Don't pad or flatter, but don't
   sneer at non-native English mistakes either. Knapen et al. say: "Be helpful, not critical."

## Inputs and scope

Parse `$ARGUMENTS`:
- A path to a file (`.tex`, `.md`, `.txt`) or a directory. For a directory, find the main
  `.tex` file and follow `\input`/`\include`. If nothing is given, use the text the user
  pasted or ask for the file.
- An optional section name (`title`, `abstract`, `intro`, `methods`, `results`,
  `discussion`, `conclusion`, `captions`, `response`). Review only that part, but still
  read the title and abstract so you know what the paper is meant to say.
- `--minutiae-only`: skip to step 5 below.
- If the text is a reply to referees, apply the "Responding to feedback" section of
  `references/sections.md` instead of the paper procedure.

## Reference files (read them before reviewing)

- `references/principles.md`: the core principles, structure and narrative [Shorttle].
  Always read this.
- `references/sections.md`: what each part of a paper must do, plus figures, citations
  and responses to referees [Knapen 2022; Shorttle].
- `references/mechanics.md`: paragraph and sentence mechanics [Knapen 2022; Shorttle].
- `references/minutiae.md`: word choice, punctuation, LaTeX typesetting rules [Shorttle;
  Knapen 2022]. Each rule has an ID that matches `scripts/lint.py`.

Cite the rule in each finding using its ID (e.g., `P3`, `S-intro`, `M4`, `W2`).

## Procedure (top-down: the problem is "fractal")

Work from the largest scale to the smallest. Read the whole document before writing any
findings.

1. **Whole paper: narrative and structure** (`principles.md` P1, P2, N1–N4).
   - In one sentence, state the paper's single main idea as you understand it. If you
     can't, that is the most important finding. Also note any results that don't follow
     from the main idea and could be cut, perhaps to seed another paper.
   - Do the title, abstract, intro aims and conclusion all tell the same story?
   - Does the structure suit the science? (IMRaD is not required.) Does it follow the
     hourglass shape: broad, then narrow, then broad again?
   - Does the reader always know where the paper is going? Look for each section or
     subsection's opening, and check it says why it is there.
2. **Sections** (`sections.md`). Check each section against its criteria: the title, the
   abstract, the intro's sequence of steps, whether the methods are reproducible and honest
   about caveats, results without discussion, the discussion's sequence of steps, an
   explicit conclusion with a strong final sentence, and figures and captions.
3. **Paragraphs** (`mechanics.md` M1–M3). Does each paragraph make one point, with a topic
   sentence and an arc? Does it link to the paragraph before? Is it a sensible length?
4. **Sentences** (`principles.md` P3–P5, `mechanics.md` M4–M14). Does each sentence take
   the baton from the last one? Look for large conceptual jumps, implicit or loose
   phrasing ("the accessible region"), ambiguous "this", long multi-clause sentences,
   subject far from verb, passive voice where active would be clearer, tense misuse,
   misplaced modifiers, and redundant or hedging words.
5. **Minutiae** (`minutiae.md`). For files, run:
   ```
   python3 ${CLAUDE_SKILL_DIR}/scripts/lint.py <file> [<file> ...]
   ```
   Each hit is a **candidate**. Check it in context and drop false positives. Then look for
   what regexes can't catch: comparatives with no stated reference, "has been
   shown/defined/proposed" without a citation, citation lists not in oldest-to-youngest
   order, figures never referenced, articles, and amount/number.

Long documents: go section by section, but keep the step-1 summary in mind throughout.

## Output format

```
## Summary
Main idea (as I read it): <one sentence, or "unclear: see N1">
Top issues:
1. ...
2. ...
3. ...

## Narrative & structure
- **<location>**: "<quote>"
  Problem: ... (rule ID)
  Direction: <kind of fix, not replacement text>

## Sections
### Abstract / Introduction / ...
- ...

## Paragraphs
- ...

## Sentences
- ...

## Minutiae
Condensed list, grouped by rule: `W2 i.e. without comma: file.tex:12, 48, 103`
```

- Leave out empty headings.
- If a sentence-level issue recurs (e.g., "this" used as a pronoun 20 times), give 2–3
  examples and a count. Don't list every one.
- End with a single line saying what is working well in the draft, if anything clearly is.
  Something specific, not generic praise.
