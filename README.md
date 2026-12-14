# slicerheart_patch

[![PyPI](https://img.shields.io/pypi/v/slicerheart_patch)](https://pypi.org/project/slicerheart_patch/)

Algorithms for planning surgical patches and baffles, for
[SlicerHeart](https://github.com/SlicerHeart/SlicerHeart) virtual surgical planning (DORV baffles,
Mustard/Senning baffles, PAPVR baffles, vascular patches). The package covers the steps from the
planned suture line to the piece of material that is cut in the operating room:

1. **Surface**: generate the 3D baffle surface from a closed suture line and optional interior points.
2. **Flattening**: unfold the 3D surface into a 2D template, with metrics of how much the material
   must stretch.
3. **Relief cuts**: propose darts and gussets where the surface is too curved to flatten well, or
   apply cuts chosen by the user.
4. **Cut pattern**: carry landmarks and guide curves from the 3D surface onto the template, add the
   suture margin and the diameters, and write the pattern at 1:1 scale as SVG, DXF or PDF.

It has no dependency on 3D Slicer: the inputs and outputs are NumPy arrays and `vtkPolyData`.

<img width="789" height="732" alt="Screenshot 2026-10-30 at 7 29 29 PM" src="https://github.com/user-attachments/assets/1f077f12-2875-4f0d-8c6b-1ba0a5267b12" />

https://github.com/user-attachments/assets/6743556b-2460-4e40-983a-345ef8f40174

Flattening is the most studied step. Three approaches to it live in the package
([src/slicerheart_patch](src/slicerheart_patch)):

| folder | approach | status |
|---|---|---|
| `geometric/` | mesh parameterisation (ARAP, LSCM, conformal, membrane, ...), darting, developabilization | benchmarked, ARAP is the default |
| `physics_ml/` | Warp membrane/shell with pressure and material models; forward inflation and adjoint inverse (template from a loaded target) | validated prototype, CPU/GPU |
| `neural/` | learned surrogate (PyTorch) from a synthetic library: boundary curve + surface samples to template outline | feasibility study (Report 4): not recommended for unloaded flattening; candidate for amortising the physics inverse |

Study results are in [`docs/reports/`](docs/reports/); the summary comparing the three is
[`00_summary_geometric_vs_physics_vs_neural.md`](docs/reports/00_summary_geometric_vs_physics_vs_neural.md).

## Features

Surface, relief cuts and cut pattern:

- Baffle surface generation (`surface.py`): the thin-plate-spline surface of the SlicerHeart Baffle Planner (Vigil et al. 2021) from a closed curve and surface points, keeping every rim point; thickening into a closed shell
- Relief cuts (`pattern.py`): cuts proposed at places of concentrated curvature, only when the uncut pattern stretches too much (95th-percentile edge length error above 8 % by default), or given by the user as a rim point and a tip point; the rim opening and the opening angle of each cut are reported
- Mapping (`mapping.py`): points and curves carried between the 3D surface and the template, in both directions
- Cut pattern (`pattern.py`): outline with suture margin, landmarks, guide curves, major and minor diameter and relief cuts, written at 1:1 scale as SVG, DXF (one layer per element) and a dependency-free PDF
- Templates are not mirrored: the template is seen from the side that the surface normals point to

Flattening:

- 17 flattening methods behind one interface, `flatten(mesh, method)`; `flatten_recommended(mesh)` runs the default (ARAP), computes the metrics and proposes darts/gussets when needed
- Metrics that matter for a cut template: principal stretches, edge and suture-line length errors, cumulative suture-line mismatch (mm), template length/width vs exact geodesics, fold-overs, developability
- Uncertainty: inter-method outline spread, mesh-refinement sensitivity
- Darting: curvature-driven dart/gusset proposal, mesh slit, re-flatten
- Developabilization: nearest developable baffle with the suture line fixed
- Template export at 1:1 mm as SVG, DXF (laser cutter) and PDF, with suture-bite offset

Data, interface and evaluation:

- Synthetic library of 30 pediatric baffle shapes, a random generator, and dataset v1 (100 k samples with ARAP/LSCM labels and physics-labelled shards, published as release assets; `examples/generate_dataset.py`)
- `vtk_api`: the VTK interface. `flatten_polydata()` takes an open `vtkPolyData` and returns the flattened `vtkPolyData` with stretch arrays; `flatten_polydata_with_cuts()` does the same for a surface slit along relief cuts
- Benchmark script with Markdown/PDF report; tests run on every pull request

## Installation

```bash
pip install slicerheart_patch
# or, from a clone:
pip install -e ".[test,ref,physics,ml]"
```

In 3D Slicer: `slicer.util.pip_install("slicerheart_patch")`.

## Usage

```python
from slicerheart_patch import TriMesh, flatten, flatten_recommended
from slicerheart_patch import export

mesh = TriMesh.load("baffle.vtp")  # open, single-boundary triangle surface, mm
r = flatten_recommended(mesh)  # ARAP template + metrics (+ darts if needed)
print(r.summary())
outline = export.template_outline(mesh, r.result.uv)
export.write_svg("template.svg", outline, "baffle", suture_offset_mm=1.0)  # also write_dxf, write_pdf

uv = flatten(mesh, "cetm").uv  # any other method: lscm, membrane_stvk, cetm, ...
```

From a suture line to a cut pattern:

```python
from slicerheart_patch import pattern, vtk_api
from slicerheart_patch.surface import tps_patch_surface

surface = tps_patch_surface(curve_points, surface_points)  # vtkPolyData from (n, 3) and (m, 3) arrays, mm
mesh = vtk_api.surface_mesh(surface)
cuts = pattern.propose_relief_cuts(mesh)  # empty when the surface flattens well without cuts
cut_mesh, uv, original_ids, applied = pattern.flatten_with_relief_cuts(mesh, cuts)
pat = pattern.build_pattern(
    cut_mesh, uv, cuts=applied, landmarks_world={"L1": point_1}, suture_margin_mm=2.0, title="baffle"
)
pattern.write_pattern_pdf("pattern.pdf", pat)  # also write_pattern_svg, write_pattern_dxf
```

From any VTK pipeline:

```python
from slicerheart_patch.vtk_api import flatten_polydata

flat_polydata, result, metrics = flatten_polydata(baffle_polydata, "arap", fixed_points_world=pts)
```

Command line:

```bash
python examples/build_library.py output/synthetic_library         # 30-shape synthetic library
python -m slicerheart_patch.evaluate --library output/synthetic_library --out output/eval
python examples/run_benchmark.py --out output/benchmark            # everything + report.md / report.pdf
python examples/generate_dataset.py --out output/dataset --shard 0 --n 10000 --workers 4 --zip   # dataset shard
```

## Modules

| module | content |
|---|---|
| `surface.py` | baffle surface from a closed curve and surface points (thin-plate spline), thickening |
| `pattern.py` | relief cuts (proposed or user-defined), `Pattern`, `build_pattern`, SVG/DXF/PDF pattern writers |
| `mapping.py` | points and curves between the 3D surface and the template |
| `mesh.py` | `TriMesh`: numpy V/F, boundary loop, angle defects, geodesics (pygeodesic), VTK I/O |
| `geometric/methods.py`, `methods_extra.py` | pca_projection, tutte, harmonic, mean_value, lscm (+edge/perimeter scaling), asap, arap, arap_hybrid, spring, membrane_stvk, symmetric_dirichlet, membrane_suture, bff_lite, cetm, exp_map |
| `geometric/darts.py` | dart/gusset proposal, mesh cut, `flatten_with_darts` |
| `geometric/developabilize.py` | nearest developable surface (PyTorch L-BFGS) |
| `metrics.py`, `uncertainty.py` | distortion, suture-line and size metrics; method spread, refinement sensitivity |
| `pipeline.py` | `flatten_recommended` |
| `export.py`, `vtk_api.py`, `clinical.py` | SVG/DXF/PDF export; `vtkPolyData` interface; loader for clinical cases (`tests/clinical/`) |
| `library/` | synthetic shape generators and the 30-shape library |
| `physics_ml/` | Warp membrane, forward inflation, adjoint inverse, random dataset generator |
| `neural/` | surrogate data pipeline, model, training and scaling study |
| `evaluate.py`, `report.py`, `viz.py` | benchmark harness, Markdown/PDF report, figures |

## Reports

- [00 Summary: geometric vs physics vs neural](docs/reports/00_summary_geometric_vs_physics_vs_neural.md)
- [01 Geometric methods, first benchmark](docs/reports/01_geometric_methods_benchmark.md)
- [02 Geometric methods, wider exploration, darting, developabilization](docs/reports/02_geometric_methods_wider_exploration.md)
- [03 Physics track: Warp membrane, pressurised forward model, adjoint inverse](docs/reports/03_physics_ml_warp_membrane_and_inverse.md)
- [04 Neural surrogate feasibility](docs/reports/04_neural_surrogate_feasibility.md)
- [05 Training on dataset v1 and roadmap for the inverse surrogate](docs/reports/05_inverse_surrogate_roadmap.md)
- Dataset v1 record format and provenance: [docs/DATASET.md](docs/DATASET.md)

- Notes on the two other tracks: [docs/PHYSICS_ML.md](docs/PHYSICS_ML.md), [docs/NEURAL_SURROGATE.md](docs/NEURAL_SURROGATE.md)

`docs/results/` holds the CSVs and `docs/figures/` the figures of the committed benchmark run.

## Development

```bash
pip install -e ".[test]"
python -m pytest
pre-commit run --all-files     # Ruff lint and format, typos (pip install pre-commit)
```

About 200 tests run in half a minute on synthetic shapes (analytic surfaces of known curvature
and the synthetic library): isometry on developable surfaces, invariance to the world coordinate
system and mesh ordering, metrics on flattenings with known distortion, darts, the VTK entry
point, template export, baffle surface generation, relief cuts and cut patterns, and the Warp membrane track against closed-form energies and Hencky's
pressurised membrane. Distortion numbers are also compared with `tests/metrics/baseline.json`
so a method cannot silently get worse; see [tests/README.md](tests/README.md).

GitHub Actions runs the tests on every pull request and push to `main` (Python 3.12 and 3.13
on Ubuntu, 3.12 on Windows and macOS, and the VTK version of the current 3D Slicer release)
and attaches a quick benchmark report as an artifact; a `lint` job runs pre-commit and a `build`
job builds the sdist and the wheel. The `benchmark`
workflow runs the full benchmark on demand and on every release and attaches
`benchmark_report_<tag>.pdf` to the release.

## Releasing

Versions are derived from git tags. Publishing a GitHub release with a tag such as `v0.5.0`
runs the tests, builds the sdist and wheel, and uploads them to PyPI
([.github/workflows/publish.yml](.github/workflows/publish.yml)). Releases with other tags
(`dataset-v1`) are not published.
This requires a [PyPI trusted publisher](https://docs.pypi.org/trusted-publishers/) set up for
project `slicerheart_patch`, repository `JolleyLab/slicerheart_patch`, workflow `publish.yml`,
environment `pypi`.

## Clinical cases

`tests/clinical/` is the place for real baffles exported from the Baffle Planner (see
[tests/clinical/README.md](tests/clinical/README.md)); `evaluate.run_benchmark` runs on them unchanged.

## References

See [docs/REFERENCES.md](docs/REFERENCES.md); every entry was verified against OpenAlex. Main ones: Vigil et al.
2021 (Baffle Planner), Kizilski et al. 2025 (patch-planning validation, tolerances, darting),
Levy et al. 2002 (LSCM), Liu et al. 2008 (ARAP), Springborn et al. 2008 (CETM), Sawhney & Crane 2017 (BFF).

## License

MIT. Copyright (c) 2026 JolleyLab
