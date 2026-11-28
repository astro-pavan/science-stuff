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

## Formatting

- Run the formatter only on files you changed, so unrelated code isn't reformatted:
  - Python: `ruff format <files>` then `ruff check <files>`
  - Julia: `julia -e 'using JuliaFormatter; format(["<files>"])'`
- Ask before installing a formatter or adding a formatter config file.
