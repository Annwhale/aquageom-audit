# AquaGeom-Audit

`aquageom-audit` v1.0.0 — Python package for auditing geometric identifiability boundaries in non-visual aquatic monitoring.

Companion code for *AquaGeom-Audit: auditing geometric identifiability boundaries in non-visual aquatic monitoring from turbid trajectories to benthic traces*.

## What is in here

| Path | Contents |
|---|---|
| `aquageom_audit/` | four audit modules (`trajectory_audit`, `calibration_audit`, `benthic_audit`, `mesh_audit`) and the command-line interface |
| `tests/` | seven offline invariant tests, seed 20261202, no external data or GPU needed |
| `scripts/` | reproduction scripts for every benchmark table and figure |
| `pyproject.toml`, `requirements.txt`, `environment.yml` | package metadata and pinned dependency floors |
| `LICENSE` | MIT |

## Install

```bash
pip install -e .            # into an existing Python >= 3.10 environment
# or
conda env create -f environment.yml && conda activate aquageom-audit && pip install -e .
```

Dependencies: numpy, scipy, pandas, scikit-learn, matplotlib, opencv-python-headless (see `requirements.txt`).

## The four audit tiers

| Tier | Module | Regime | What it audits |
|---|---|---|---|
| I | `trajectory_audit` | turbid estuarine trajectories | pixel-grid turning aliasing under body-length arc-length resampling (Δs = 0.15 BL), pause-intermittency rescue, frame-dropout stress, clip-grouped cross-validation |
| II | `calibration_audit` | calibrated underwater tank | lens undistortion with planar checkerboard homography, metric-versus-pixel descriptor shift, zero-shot transfer to another ecosystem |
| III | `benthic_audit` | benthic burrow mesocosms | longitudinal stress plasticity (matched Friedman and paired Wilcoxon with BH-FDR) and leave-one-experiment-out generalisation |
| IV | `mesh_audit` | static cellular traces and 3D relief | null-model lattices M1–M5, spatial autocorrelation and trivalent-vertex diagnostics, pure-3D Hessian ridge curvature |

## Quick check

```bash
pytest -q tests/test_aquageom_audit.py          # 7 passed, deterministic, offline
python -m aquageom_audit.cli self-test          # synthetic invariant self-test
python -m aquageom_audit.cli summary --derived-dir data/derived   # derived summary files present
```

The third command needs the derived tables. They are not in this repository: the per-track and per-container tables are deposited separately in GigaDB under a CC0 licence, and the public benchmark datasets are taken from their original sources.

## Reproduction scripts

`scripts/` regenerates the derived tables and the manuscript figures. The benchmark inputs are not redistributed:

| Input | Where it comes from |
|---|---|
| AAU Brackish annotations and frames | Pedersen et al. (2019); set `AQUAGEOM_BRACKISH_AAU` and `AQUAGEOM_BRACKISH_FRAMES` |
| Nanquan hatchery tank recordings | held by the authors; set `AQUAGEOM_NANQUAN_DIR` |
| Tank calibration parameters | held by the authors; set `AQUAGEOM_CALIB_YAML` |
| Benthic mesocosm burrow data | doi:10.5281/zenodo.15625599, doi:10.5281/zenodo.20311790, doi:10.5281/zenodo.20311830 |
| Crayfish burrow telemetry | doi:10.5061/dryad.c59zw3r85 |
| *Paleodictyon* isp. surface model | doi:10.5281/zenodo.10389172 |

`fetch_public_data.py` downloads the public records into `data/raw/`; the author-held recordings are not downloaded by it.

## Licence

Software in this repository: MIT (see `LICENSE`). Derived data tables are licensed separately (CC0, GigaDB deposit). Third-party datasets stay under their own licences and are not redistributed here.

## Citation

An, F., Ma, X., Shen, N., He, Y., Hao, Y., Jiang, L. and Duan, J. (2026). *AquaGeom-Audit: auditing geometric identifiability boundaries in non-visual aquatic monitoring from turbid trajectories to benthic traces*. Software version 1.0.0, MIT License. https://github.com/Annwhale/aquageom-audit

Archived release (same tree as tag `v1.0.0`): https://doi.org/10.5281/zenodo.25077391
All versions: https://doi.org/10.5281/zenodo.25077390
