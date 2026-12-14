---
name: review-patch-flattening
description: Use when reviewing a pull request, a branch or a diff of slicerheart_patch, before a maintainer reads it.
---

# Review a change

The standards are in `AGENTS.md`, the README and `tests/README.md`; a review checks the change against them.

1. **Read the stated intent**: the pull request description and its Validation section, and the commit messages. Sketch the smallest change that would meet it, before reading the diff.
2. **Read the whole diff** (`gh pr diff N` for an open pull request; for a merged one, `git diff M^1 M` with M its merge commit; or `git diff main...BRANCH`) and compare it with the sketch. Name what the change has that the sketch does not need.
3. **Each claim rests on a run that happened**: a better metric, a timing, "passes on CPU and GPU". Find the run (the pull request text, a log, a test, a CI artifact). Run a small one again where it is cheap, for example the new test: `python -m pytest tests/test_FILE.py`.
4. **Recorded metrics**: a change to `tests/metrics/baseline.json` is explained in the pull request. An improvement may be accepted; a worse value needs a reason, and the baseline is not updated only to make a test pass. New assertions record their numbers through the `metrics` fixture.
5. **Tests**: do the tests cover what the change reaches, including the callers of shared code (`mesh.py`, `metrics.py`, `tests/conftest.py`)? Does a new test carry the right marker (`physics`, `dataset`, `benchmark`), and is it skipped, not left out, when an optional dependency is missing?
6. **Mechanics belong in FEBio-Warp.** New constitutive models, membrane or shell elements, or solvers are developed in FEBio-Warp and used here, not written here a second time.
7. **Documents**: the README, `tests/README.md` and the reports are updated where the change makes them out of date; modest wording; "Warp", not "NVIDIA Warp"; no patient data.
8. **Report concerns in order of weight**, each with its location (`file:line`), the problem and the evidence. Keep a demonstrated fault apart from a question. Post nothing on GitHub unless asked.
