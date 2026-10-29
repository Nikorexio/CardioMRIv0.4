# CardioMRI v0.4

Code, split manifests and result summaries for the preprint

> *What limits post-infarction scar segmentation on LGE MRI with about 100 annotated patients: a pre-registered
> evaluation of model-side interventions, annotation consistency and clinical outputs.*
> [Authors], Sevastopol State University. arXiv: [arXiv ID].

The manuscript source is in [`paper2/`](paper2/) (`main.tex`, `refs.bib`, `figures/`, compiled `main.pdf`).

## What is here

| Folder | Contents |
|---|---|
| `cardiomri_gpu/` | The cascade: ROI detector → MyoSegNet → ScarSegNet with a Dirichlet output; losses, inference, AHA segments, label-noise switches |
| `scripts/` | One script per experiment (`v4_*.py`); the docstring of each script names its stage and how to run it |
| `configs/` | Training configuration, the pinned torch constraints and the pipeline registry |
| `data/` | Split manifests (case IDs, folds, roles). Images are **not** included |
| `outputs/v4/` | JSON / CSV summaries behind the numbers in the paper: per-fold splits and thresholds, per-patient scores, `report.json` of every stage. Weights, probability maps, caches and logs are not included |
| `tests/` | `pytest` unit tests |
| `docs/` | Notes on the Dirichlet head and the theory of §7 (in Russian) |

## Data

All datasets are public and must be downloaded from their original sources: EMIDEC, MyoPS 2020, CMR-MULTI (LGE),
Karim et al. 2016. All local locations are set in one file. Copy `configs/paths.example.json` to `configs/paths.json`
(not tracked) and fill it in:

| Key | Location |
|---|---|
| `data_root` | Datasets: `emidec-dataset-1.0.1/`, `MyoPS 2020 Dataset/`, `karim_lv_scar/`, `Sunnybrook/`, `v4_derived/` |
| `hf_cmr_multi` | Hugging Face cache of CMR-MULTI (`datasets--TaipingQu--CMR-MULTI`) |
| `nnunet_work` | nnU-Net work folder (baseline and the Karim external set) |
| `v032_root` | CardioMRI v0.3.2, the reference version (only for the comparisons with it) |
| `v031_reference` | Archived v0.3.1 reference (only for one operator parity test) |

Environment variables `CARDIOMRI_<KEY>` (e.g. `CARDIOMRI_DATA_ROOT`) override the file. Manifests, configs and the
version registry store paths as `${key}/...` (`cardiomri_gpu/paths.py`).

## Environment

Python 3.13, PyTorch 2.9.0 + CUDA 12.9 (RTX 5070 Ti, 16 GB). See `requirements-gpu.txt` and `configs/constraints_torch.txt`;
installation notes are in `INSTALL.md` (in Russian).

```bash
python -m pip install -r requirements-gpu.txt -c configs/constraints_torch.txt
python -m pytest tests
```

## Protocol

Patient-level 5-fold cross-validation on EMIDEC + MyoPS, with out-of-fold evaluation on 105 patients. All model and
threshold choices were made in fully nested CV, and every comparison was pre-registered before its run. Statistics use
a paired bootstrap (10,000 resamples) with Holm correction. The fixed EMIDEC test set (20 patients) was opened twice,
under the protocol.

## License and citation

Code: Apache License 2.0 (`LICENSE`). Please cite the preprint: [BibTeX after the arXiv ID is assigned].
