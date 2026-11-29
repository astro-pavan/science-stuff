---
name: scientific-coding
description: Coding guidelines and style for writing scientific code in Python and Julia. Use whenever writing, editing, refactoring or adding tests to Python or Julia code, including scripts, analysis code, simulations, packages and notebooks.
---

# Scientific coding

Read both files below before writing or changing any code:

- `references/guidelines.md`: how to write the code and what to include. Covers scope, simplicity, comments, compatibility, type hints and tests.
- `references/style.md`: which style guides, docstring formats and formatters to use for Python and Julia.

## Order of precedence

1. What the user asks for in the current request.
2. `guidelines.md`.
3. The project's own style config (`pyproject.toml`, `ruff.toml`, `.JuliaFormatter.toml`).
4. `style.md` and the guides it links to.

## Before finishing

Check the changed code against both files:

- Did you add anything the user didn't ask for, such as features, a CLI, dependencies, compatibility shims or extra options? Remove it, or ask about it.
- Is any code unnecessary or duplicated?
- Are inline comments brief and on one line?
- Are function bodies split into paragraphs by single blank lines, one per step?
- After formatting, did any end-of-line comment leave a statement wrapped as `)  # comment`? Move the comment above the statement.
- Did you run the formatter on the files you changed, as `style.md` describes?
