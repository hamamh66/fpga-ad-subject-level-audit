# Subject-level audit of 4-bit CNN experts for Alzheimer's disease classification on Zynq-7000

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24957133.svg)](https://doi.org/10.5281/zenodo.24957133)

Code, aggregate results and implementation reports for a participant-level re-evaluation of three binary
convolutional experts (CN vs AD, CN vs MCI, MCI vs AD) with 4-bit weights on 2.5D structural-MRI slices,
intended for an entry-level Zynq-7000 FPGA.

## What the study measures

1. **Participant overlap in an image-level split.** With several scans per participant, a random 80/20 split over
   volumes places 96.4-100 % of validation volumes with participants who are also in the training set.
2. **The same recipe under two protocols.** Participant-level five-fold cross-validation gives a balanced accuracy of
   48.8 %, 50.3 % and 59.8 %; the identical recipe with folds drawn over volumes gives 74.0 %, 67.0 % and 76.6 %.
3. **The effect of 4-bit quantisation, separated from retraining.** Quantisation-aware training is compared with a
   floating-point fine-tuning control that shares its initialisation, loss, schedule and stopping rule; the difference
   in balanced accuracy is below one point.
4. **Bounds for a three-class decision built from three binary experts.** Under one-versus-one voting with a review
   outcome, a case is classified correctly exactly when the two experts involving its true class are both correct,
   which bounds the three-class accuracy from the binary results.
5. **An integer-exact reference model.** An integer-only model with 8-bit inputs reproduces the decisions of the
   quantised network and gives the accumulator widths actually required; the effect of datapath simplifications
   (binary input, no biases, no ReLU) on the decisions is quantified.

## Contents

| Path | Content |
|---|---|
| `notebooks/E3_Matched_Protocol_INT4.ipynb` | Runs every experiment from an ADNI image folder and optional checkpoints |
| `results/` | Aggregate result files of the run (no participant identifiers, no images) |
| `results/reports/` | Placed-and-routed utilisation, timing, power, DRC and route-status reports (Vivado 2025.2, XC7Z010) |
| `figures/` | Figures generated from `results/` |
| `scripts/e3_tables_figs.py` | Regenerates table rows and figures from `results/` |
| `scripts/verify_numbers.py` | Recomputes derived quantities from `results/` and the reports |

## Running

The notebook expects a folder with three sub-folders of NIfTI volumes (`Sain/`, `MCI/`, `Alzheimer/`) whose file names
contain the ADNI participant identifier (pattern `NNN_S_NNNN`). Set `DATA_DIR`, `CKPT_DIR` and `OUT_DIR` in the
configuration cell and run all cells. The notebook text is in French.

```
pip install -r requirements.txt
python scripts/e3_tables_figs.py
python scripts/verify_numbers.py
```

## Data

The images come from the Alzheimer's Disease Neuroimaging Initiative (ADNI, adni.loni.usc.edu) and are available to
approved applicants under the ADNI Data Use Agreement. Images, participant identifiers and data partitions are not
redistributed here; the notebook regenerates the partitions from the images.

## Citation

Hamam, H. (2026). *Subject-level audit of 4-bit CNN experts for Alzheimer's disease classification on Zynq-7000: code,
aggregate results and implementation reports* (v1.0.0). Zenodo. https://doi.org/10.5281/zenodo.24957134

## Licence

Code is released under the MIT licence (see `LICENSE`).
