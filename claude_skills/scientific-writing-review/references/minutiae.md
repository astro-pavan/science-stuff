# Minutiae: words, punctuation, typesetting

Mostly from Shorttle's "Minutiae" section, with a few points from Knapen et al. (2022).
The rule IDs match the tags printed by `scripts/lint.py`. Lint hits are candidates only.
Check each one in context.

## Words

| ID | Rule | Source |
|----|------|--------|
| W1 | "Firstly, Secondly, Thirdly" → "First, Second, Third". Same meaning, simpler. | Shorttle |
| W2 | "i.e." and "e.g." take full stops and a following comma ("i.e.,", "e.g.,"), as they stand for "that is," and "for example,". Flag "ie", "eg", and either one with no comma after it. | Shorttle |
| W3 | "Moreover", "Furthermore", "In addition", "Additionally": empty connectors. Try deleting them. Usually the sentence still works. | Shorttle |
| W4 | "very", "extremely", "highly", "quite", "really": give a magnitude or cut the word. | Shorttle P5 |
| W5 | Hedge stacking: "certainly plausible", "may possibly", "could potentially", "it is likely that … may". Choose one level of certainty. | Shorttle P5 |
| W6 | "impossible" usually means impractical or unlikely. Use the accurate word. | Shorttle |
| W7 | "We argue that …": don't announce an argument, just say what you think. (Shorttle prefers "suggest" to "argue".) | Shorttle |
| W8 | Comparatives ("more", "less", "higher", "faster", "-er than") must say what they are compared against. Not regex-checkable; check by eye. | Shorttle |
| W9 | Bare "This"/"These"/"It" at the start of a sentence, followed by a verb, with no noun. See M6. | Knapen; Shorttle P3c |
| W10 | "data is/was/has/shows" → "data are/were/have/show". See M15. | Knapen |
| W11 | "amount of" + countable noun → "number of". See M18. | Knapen |
| W12 | "advise/recommend to [verb]" → gerund or clause. See M19. | Knapen |

## Punctuation

| ID | Rule | Source |
|----|------|--------|
| U1 | A numeric range takes an en dash (LaTeX `--`): `1--10`, not `1-10`. | Shorttle |
| U2 | Parenthetical dashes take an em dash (LaTeX `---`), not ` - ` or ` -- `. Don't overuse them (M14). | Shorttle |
| U3 | Lists of three or more take the serial (Oxford) comma: "A, B, and C". Without it, B and C read as linked. Better still, be explicit ("independently varied three parameters"). | Shorttle |

## LaTeX typesetting

| ID | Rule | Source |
|----|------|--------|
| T1 | A thin space `\,` separates a number from its unit: `10\,km`, not `10 km` or `10km`. (Or `\SI{}{}` / `\qty{}{}` from siunitx, which is fine.) | Shorttle |
| T2 | Units, chemical species and text subscripts in maths take upright font: `\mathrm{H_2O}`, `T_\mathrm{eff}`, not `$H_2O$` or `T_{eff}`. | Shorttle |
| T3 | Displayed equations take punctuation (often a comma or full stop) as part of the sentence. | Shorttle |
| T4 | If the sentence continues after a displayed equation, don't leave a blank line after `\end{equation}`, or LaTeX will indent the text as a new paragraph. | Shorttle |

## Figures and citations (checks the script can help with)

| ID | Rule | Source |
|----|------|--------|
| F1 | Every figure `\label` is `\ref`'d in the text. | Shorttle |
| F2 | Figures appear (by `\label` order) in the order they are first referenced. | Shorttle |
| C1 | A string of citations runs from oldest to newest. Check `\citep{a,b,c}` keys against the years in the bibliography. | Shorttle |
| C2 | "has been shown/defined/proposed/suggested", "it is (widely) thought/accepted", "previous studies/work" must carry a citation. | Shorttle |

## Length heuristics

| ID | Rule | Source |
|----|------|--------|
| L1 | Sentences over about 35 words: check whether they should be split (M7, P3d). | Knapen; Shorttle |
| L2 | Paragraphs over 7 sentences: check whether they hold more than one idea (M2, M3). | Knapen |
