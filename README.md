<h1 align="center">Arbor</h1>

<p align="center">
  <b>Finds every artery branching off the abdominal aorta in a CT scan, and measures each one, in about ten seconds on a laptop CPU.</b>
</p>

<p align="center">
  <a href="https://github.com/ripasso/Arbor/actions/workflows/ci.yml"><img src="https://github.com/ripasso/Arbor/actions/workflows/ci.yml/badge.svg" alt="CI"></a>
  <img src="https://img.shields.io/badge/python-3-3776ab" alt="Python 3">
  <img src="https://img.shields.io/badge/approach-classical%20CV%2C%20no%20training%20data-6e7781" alt="Classical computer vision, no training data">
</p>

<p align="center">
  <a href="https://ripasso.github.io/Arbor/"><b>Results site</b></a> ·
  <a href="https://www.youtube.com/watch?v=onATyIupc-U"><b>Demo video</b></a>
</p>

<p align="center">
  <img src="docs/images/results-site.png" alt="Arbor results site: the aortic wall cut open and flattened, with each branch opening visible as a dark mark" width="900">
</p>

Built for the Branchseed challenge (Toralis Labs) with Rastin Abbaspour and Usman Olamide.

---

## The problem

If a branch artery is missed during aortic stent grafting, the graft can cut off blood to a kidney or the gut. Surgeons find these branches by scrolling through hundreds of CT slices and judging by eye. Arbor gives the team a measured list of every branch before they go in.

## What it does

Given a CT angiogram and a binary mask of the abdominal aorta, Arbor reports every artery that leaves the aorta, each as its own instance:

- **Where it starts.** It gives the centre of the opening (ostium) in physical millimetres, not voxel indices.
- **Where to start tracing.** It gives a seed point 5 mm along the vessel and the vessel's initial direction as a unit vector.
- **How big it is.** It gives the local lumen radius.
- **Why.** Every detection is drawn on a flattened map of the aortic wall, and every rejected candidate is logged with the filter that removed it, so a clinician can check each decision.

<p align="center">
  <img src="docs/images/detections.png" alt="Every detected branch shown in its own CT plane, and all 25 aortas flattened side by side with detections marked" width="900">
</p>

## How it works

The core idea is to **cut the aorta open and flatten it**. Once the wall is a 2D map, with depth down the aorta on one axis and clock position on the other, finding branches becomes a matter of reading marks on a map.

```mermaid
flowchart LR
    A["CT volume +<br/>aorta mask"] --> B["Clean mask,<br/>fit centreline"]
    B --> C["Unwrap the wall<br/>into a 2D map"]
    C --> D["Per-scan contrast<br/>threshold ladder"]
    D --> E["Grow outward from<br/>the wall in distance order"]
    E --> F["Split forks, trace<br/>10 mm to first bifurcation"]
    F --> G["Physiological filters<br/>(each refusal logged)"]
    G --> H["prediction.json<br/>+ audit figures"]
```

| Stage | What happens | Code |
|---|---|---|
| Load | Reads NIfTI and sniffs the gzip magic bytes, because part of the dataset ships compressed under a plain `.nii` name | [`bsio.py`](bsio.py) |
| Geometry | Cleans the mask, fits the centreline and rotation-minimising frames, then unwraps the wall | [`aorta.py`](aorta.py) |
| Detection | Aortic brightness runs from about 85 to 580 HU across patients, so a fixed threshold fails. A threshold ladder walks down from the lumen's own brightness, and each bright patch touching the wall becomes a candidate ostium | [`branches.py`](branches.py) |
| Pipeline | Ties geometry and detection together. All filter thresholds live in one `DEFAULTS` dict so they can be stated, argued with and swept | [`pipeline.py`](pipeline.py) |
| Figures and site | Builds the unwrapped maps, CT sprites and the results page, entirely from pipeline output | [`export.py`](export.py), [`publish.py`](publish.py) |
| Evaluation | Scores a filter setting in milliseconds against the reference, sweeps thresholds, and diagnoses each miss | [`eval/`](eval/) |

## Engineering decisions

- **Classical image processing, no ML.** We had no training data and no GPU, and the result had to be explainable. NumPy, SciPy and scikit-image are enough, and every output can be traced back to a threshold.
- **Labels grow outward in strict distance order.** This keeps neighbouring branches separate and stops leaks into surrounding tissue from spreading.
- **Thresholds are chosen from distributions, not hunches.** `eval/sweep.py` dumps every candidate with its measurements, labelled by whether a reference branch claims it, so a filter change is judged against data.
- **We refuse rather than guess.** If a scan's aorta is not opacified, the output carries a `quality` block that says so. A case with no eligible branch returns an empty list.

## Results

On all 25 CT angiograms: **171 branches returned, 646 candidates refused** (each with a reason), a **13 s median runtime** (24 s worst case) on one CPU core, and no per-case tuning.

Against the challenge's draft reference annotations (5 cases, 19 branches, described by their authors as not yet expert-reviewed):

| Metric | Value |
|---|---|
| Precision / Recall / F1 | 0.54 / 0.68 / 0.61 |
| Median ostium error | 1.47 mm |
| Median seed error | 0.69 mm |
| Median direction error | 18.8° |
| Median radius error | 0.54 mm |

The full breakdown is in [`scores.json`](scores.json) and on the [results site](https://ripasso.github.io/Arbor/).

## Run locally

```bash
git clone https://github.com/ripasso/Arbor.git
cd Arbor
pip install -r requirements.txt
python run.py --image image.nii.gz --aorta-mask aorta_mask.nii.gz --output prediction.json
```

| Command | Purpose |
|---|---|
| `python run.py --image … --aorta-mask … --output …` | One case. `--case-id` is optional and defaults to the image's folder name |
| `BRANCHSEED_DATA=path/to/cases python run_all.py` | Every case, plus the figures, written to `out/` |
| `python publish.py` | Rebuild `site/` from `out/` |

### Output

```json
{
  "case_id": "subject001",
  "parent": { "instance_id": "aorta" },
  "daughters": [
    {
      "instance_id": "branch_001",
      "parent_instance_id": "aorta",
      "ostium_xyz_mm": [12.4, -31.8, 184.6],
      "seed_xyz_mm": [15.1, -29.7, 181.2],
      "radius_mm": 2.7,
      "direction_xyz": [0.56, 0.43, -0.71]
    }
  ]
}
```

Coordinates are in the physical (LPS) frame that `SimpleITK.TransformIndexToPhysicalPoint` returns. `direction_xyz` is a unit vector pointing from the opening into the branch.

## Limitations

- **Low-contrast scans are the weak spot.** On noisy, poorly opacified studies the detector over-calls. A separate brightness floor for these weak studies cut case 22's false positives from 12 to 2, but precision there is still lower.
- **The reference set is small and still a draft.** The scores above come from 5 annotated cases.

## Project structure

```
run.py          single-case CLI
run_all.py      whole dataset + figures
pipeline.py     end-to-end case processing, all filter thresholds
aorta.py        mask cleanup, centreline, frames, wall unwrap
branches.py     contrast window, outward growth, ostium/seed/direction/radius
bsio.py         NIfTI loading, physical coordinates
export.py       per-case figures and atlas data
publish.py      assembles site/ (served on GitHub Pages)
eval/           scoring, threshold sweeps, miss diagnosis
site/           the results page
```
