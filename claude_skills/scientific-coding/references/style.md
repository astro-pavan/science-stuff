# Style guide

Follow the guides below. Where they conflict with `guidelines.md`, `guidelines.md` wins.

If a project already has its own style config (`pyproject.toml`, `ruff.toml`, `.JuliaFormatter.toml`), follow that instead.

## Python

- Style: [PEP 8](https://peps.python.org/pep-0008/)
- Project layout and testing: [Scientific Python Development Guide](https://learn.scientific-python.org/development/)
- Docstrings: [numpydoc](https://numpydoc.readthedocs.io/en/latest/format.html)
- Formatting and linting: [Ruff](https://docs.astral.sh/ruff/)

Naming: `snake_case` for functions and variables, `CapWords` for classes, `UPPER_CASE` for constants.

Docstrings: include only the numpydoc sections that add information, usually `Parameters` and `Returns`. Give units and array shapes there.

Type hints: use `numpy.typing.NDArray` for arrays.

Tests: use pytest, in a `tests/` directory.

## Julia

- Style: [SciML Style Guide](https://docs.sciml.ai/SciMLStyle/stable/), which builds on the [Julia manual Style Guide](https://docs.julialang.org/en/v1/manual/style-guide/)
- Docstrings: [Julia documentation conventions](https://docs.julialang.org/en/v1/manual/documentation/)
- Formatting: [JuliaFormatter.jl](https://github.com/domluna/JuliaFormatter.jl) with `style = "sciml"`

Naming: `lowercase` or `snake_case` for functions and variables, `CamelCase` for types and modules. End the names of functions that mutate their arguments with `!`.

Type annotations: annotate only where dispatch needs it. Over-specific types such as `x::Float64` break automatic differentiation and other generic code.

Performance: avoid non-constant global variables and keep functions type-stable. See the [Performance Tips](https://docs.julialang.org/en/v1/manual/performance-tips/).

Docstrings: start with the function signature, then one line saying what the function does. Give units and array shapes.

Tests: use `Test`, in `test/runtests.jl`.

## Both languages

- Name physical constants and parameters. Don't leave magic numbers in the code.
- Put units in docstrings, or in variable names where that keeps things clear (`radius_km`).
- Blank lines inside functions: split a function body into paragraphs, each a group of lines that does one thing (load the data, set up the grid, compute a term, print or return the results). Put a single blank line between paragraphs. Don't put one inside a group of closely related lines. Start a paragraph with a one-line comment when its purpose isn't obvious from the code. Use one blank line at most, and none straight after the signature or docstring. A function short enough to do only one thing needs no blank lines. (PEP 8: "use blank lines in functions, sparingly, to indicate logical sections"; Martin 2008, *Clean Code*, ch. 5.)
- End-of-line comments: if one would push a line over the formatter's line length, put the comment on its own line above the statement instead. Don't let the formatter wrap the statement in brackets to make room for it (`)  # comment`). Check for this after running the formatter.

## Formatting

- Run the formatter only on files you changed, so unrelated code isn't reformatted:
  - Python: `ruff format <files>` then `ruff check <files>`
  - Julia: `julia -e 'using JuliaFormatter; format(["<files>"])'`
- Ask before installing a formatter or adding a formatter config file.
