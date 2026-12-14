# slicerheart_patch Development Guidelines

Read the [README](README.md) and [tests/README.md](tests/README.md) before changing code. This file holds the workflow instructions for coding agents. The repository layout and the packaging (`src/` layout, Hatchling, version from git tags, publishing to PyPI) follow [slicerheart_4dflow](https://github.com/JolleyLab/slicerheart_4dflow). The lint tooling (Ruff, typos, pre-commit) follows [FEBio-Warp](https://github.com/JolleyLab/FEBio-Warp-Python/blob/main/AGENTS.md), which follows Warp and Newton.

Workflows that repeat are written as skills in `.agents/skills/`. At present there is one, a review.

## Environment and tooling

- Use plain Python and pip for development commands, as slicerheart_4dflow does. There is no lockfile; CI installs the latest versions of the dependencies.
  - Set up: `pip install -e ".[test]"` (add the `physics`, `ml`, `ref` or `itk` extras as needed)
  - Run the tests: `python -m pytest`
- Lint and format with Ruff through pre-commit: `pip install pre-commit`, then `pre-commit run --all-files`. Pre-commit skips untracked files, so stage new files (`git add`) before running it. Typos also runs through pre-commit. Do not use Black, isort or flake8, and do not add them as dependencies.
- The package supports Python 3.12 and later.
- The package version comes from the last `v*` git tag (hatch-vcs). Do not write a version number into `pyproject.toml` or the package.
- Keep the `vtk` dependency without a version bound: 3D Slicer registers its own VTK build with pip, and a bound that this build does not meet would make pip install the `vtk` wheel over it.
- Refer to GitHub Actions by their major version tag (`actions/checkout@v6`), as slicerheart_4dflow does.
- The Ruff settings follow FEBio-Warp. Do not change the Ruff version, the line length (120) or the lint rules on their own.

## Where code goes

- `src/slicerheart_patch/` holds the package: `geometric/`, `physics_ml/` and `neural/` for the three approaches, with the shared mesh, metrics, export and VTK interface modules beside them (see the module table in the README).
- `examples/` holds the command-line scripts (synthetic library, benchmark, dataset generation).
- `docs/` holds the documents: `docs/reports/` the study reports, `docs/results/` and `docs/figures/` the CSVs and figures of the committed benchmark run.
- `tests/fixtures/` holds the data files that tests read (the 100-sample slice of the dataset).
- `tests/clinical/` is the place for real baffles exported from the Baffle Planner (see its README).
- Mechanics (constitutive models, membrane and shell elements, solvers on Warp) are developed in [FEBio-Warp](https://github.com/JolleyLab/FEBio-Warp-Python) and used here. Do not develop them here a second time; a mechanics change that is needed here goes to FEBio-Warp first.
- Optional dependencies (Warp, PyTorch, libigl, ITK) are imported where they are used, so that the flattening algorithms work without them.

## Conventions

- Write "Warp", not "NVIDIA Warp", in documents and comments. Capitalize proper names in docstrings and error messages (NumPy, Warp, VTK).
- Never commit patient data or anything derived from it that could identify a patient.

What is kept different from FEBio-Warp on purpose:

- Python 3.12 is the minimum version (Warp and FEBio-Warp are at 3.11), as in slicerheart_4dflow.
- Tests use pytest, not `unittest`.
- Commit subjects use this repository's prefixes: `ENH:`, `BUG:`, `COMP:`, `STYLE:`, `DOC:`.

## Tests

```bash
python -m pytest                                        # everything (about 45 s)
python -m pytest -m "not physics"                       # without the Warp membrane track
python -m pytest -m "not dataset and not benchmark"     # only the flattening algorithms and metrics
python -m pytest --update-baseline                      # accept the current metrics as the new baseline
```

- Markers are declared in `pyproject.toml`: `physics` (Warp membrane track), `dataset` (synthetic surrogate dataset) and `benchmark` (benchmark harness and report). Mark a new test that belongs to one of them.
- Tests run on synthetic shapes only; no data is downloaded. Shared shapes and helpers are in `tests/conftest.py`.
- Skip tests that need an optional dependency when it is missing (`pytest.importorskip`). Do not leave them out.
- Record the numbers behind an assertion through the `metrics` fixture. They are compared with `tests/metrics/baseline.json` (an error metric may not get worse by more than 5 %), and each run writes them to `.test-reports/latest.json`. Run `--update-baseline` and commit the new baseline only when a change improves a metric, or when a worse value is explained in the pull request. See [tests/README.md](tests/README.md).
- Verify that a regression test fails without the fix before committing.
- Use `np.testing.assert_allclose()` instead of `np.allclose()` so failures report the difference.
- Avoid timing-based assertions. They are unreliable on shared CI runners.
- State plainly in the pull request what was and was not run, including whether a GPU was used.

## Docstrings

Follow Google-style docstrings. Document `__init__` parameters in the class docstring, and do not repeat default values from signatures.

## Commits and pull requests

- Create a feature branch named `username/short-description` before committing. Do not commit to `main` unless a maintainer asks for it.
- Start the commit subject with one of the prefixes above and use the imperative mood ("ENH: Add X", not "Added X"). The body explains why.
- Always use `git commit --signoff` (or `-s`) to add a `Signed-off-by` line.
- Run `pre-commit run --all-files` and `python -m pytest` before committing.
- When opening a pull request, use the template in `.github/PULL_REQUEST_TEMPLATE.md`.
- Never push, open a pull request, or set, change or clear reviewers or assignees unless explicitly asked.
