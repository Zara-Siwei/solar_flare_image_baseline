# Solar flare forecasting from eight-bit magnetograms

Liu S.W. · Release 1.0

Companion software for *Day-ahead Solar Flare Forecasting from Eight-bit Magnetograms: A Three-Decade Active-Region Archive and a Morphology-Guided Baseline*.

The workflow standardizes full-disk SOHO/MDI and SDO/HMI observations, segments magnetic concentrations, associates regions over time, and links them to the revised NOAA/SRS catalog. It derives 47 predictors from the image archive and flare histories, constructs registered three-day magnetic-image sequences, and trains the morphology-guided forecasting models.

## Contents

| Folder | Contents |
| --- | --- |
| `fits2jpg/` | Independent HMI and MDI FITS-to-JPEG scripts, with two FITS examples from 1 May 2010. |
| `methods/` | Numbered scripts for building the archive, CEA windows, extracting predictors, and training the forecasting models. |
| `data/magnetograms/` | Six daily HMI JPEG examples, 21–26 February 2024. Add your own standardized images here for a longer run. |
| `data/catalogs/` | Original and revised SRS tables, position changes, SWPC flare reports, and the two manual image-quality exclusions used during archive construction. |
| `examples/` | A small worked archive, its extracted features, and previews. |

The supplied images and masks are limited to the worked examples. The thirty-year image archive and complete training dataset can be constructed from the corresponding observations using the code below.

## Installation

Use Python 3.12. Open a terminal in the release folder and install the dependencies.

```sh
python -m venv .venv
```

Activate the environment (`.venv\Scripts\activate` on Windows, `source .venv/bin/activate` on Linux or macOS), then run:

```sh
python -m pip install -r requirements.txt
```

## 1. FITS to standardized JPEG

```sh
python fits2jpg/hmi_to_jpg.py
python fits2jpg/mdi_to_jpg.py
```

The scripts search `fits2jpg/data/` and write to `fits2jpg/output/`. Their input and output directories and image parameters are defined at the start of each script. The supplied products are `hmi.m_720s` and `mdi.fd_m_96m_lev182`.

The standardized image is a north-up 1024 × 1024 grayscale JPEG with its disk center at the image center and a field width of 2.2 solar radii. Magnetic intensities are clipped to approximately −500 to +500 G before eight-bit conversion. `CRPIX1/2` specify the reference pixel, `CDELT1/2` the angular pixel scale, `CROTA2` the orientation and `RSUN_OBS` the apparent solar radius. The MDI converter also handles nonstandard rotation angles, missing radii, and invalid observations. The scripts contain the instrument-specific orientation logic used in preprocessing.

For optional MDI-to-HMI amplitude harmonization, run:

```sh
python fits2jpg/mdi_to_jpg_calib.py
```

The supplied [calibration curves](fits2jpg/calib_curve.json) were fitted on 281 overlapping MDI/HMI observation dates (May 2010–April 2011) on a 512-pixel standard grid. Following geometric registration, the converter maps unsigned MDI amplitudes to HMI quantiles, interpolating between ten center-to-limb (μ) rings. It preserves polarity before applying the same intensity clipping and JPEG conversion. See the [calibrated example](examples/fits2jpg_preview/20100501_mag_MDI_calib.jpg). The published baseline uses the ordinary MDI conversion. Choose one MDI variant per date for archive construction.

For your own sequence, place converted images in `data/magnetograms/HMI/` and `data/magnetograms/MDI/` using names such as `20240225_mag_HMI.jpg`. The date is read from the filename. The archive assumes observations close to the daily 00:00 UTC reference and uses Earth-view B0 and L0 from SunPy for the geometric transformations.

## 2. Build an active-region archive

```sh
python methods/01_build_archive.py --start 20240222 --end 20240225
python methods/02_cea_windows.py
python methods/preview_archive.py
```

The first script uses the supplied images on 21 and 26 February as temporal context and writes the four selected days. It produces `output/archive/` with the following directories:

| Directory | Product |
| --- | --- |
| `own` | Daily pixel labels for detected magnetic regions, compact cores and their weak-field support. |
| `body` | Connected regional footprints. |
| `initial_noaa` | Initial NOAA associations using SRS positions and earlier magnetic-core evidence. |
| `retrospective` | Refined research archive using preceding and subsequent magnetic observations. |
| `issue_time` | Refined forecast archive using current and earlier observations. |

Each day has an accompanying `record.json` with pixel bounds and measurements. The next script derives a fixed CEA window for each retrospective track. The preview shows the detected regions alongside the NOAA membership, SRS crosses and projected CEA windows.

For a new dataset, use `--images PATH`, `--srs PATH`, `--start YYYYMMDD`, `--end YYYYMMDD` and `--output PATH`. A different output directory is required when rebuilding an existing archive. Input images can reside on another volume.

The physical thresholds are in `research_config.py` and `detection_config.py`. The algorithmic stages are implemented in `survey_masks.py`, `survey_connected.py`, `survey_atom_tracks.py`, `survey_territory.py`, `survey_crowding.py` and `temporal_ownership.py`. The two temporal refinements are in `archive_refinement.py`.

### Archive format

The original pixel coordinate convention is `[y0, x0, y1, x1]` with the upper bounds excluded. Daily region labels are local to a date. NOAA identifiers and CEA track identifiers provide the temporal links.

- `own/YYYY/YYYYMMDD/mask.npz`: arrays `members`, `atoms`, `cores`, all 1024 × 1024; zero is background.
- `body/YYYY/YYYYMMDD/body.npz`: one footprint array per local region ID; its pixel bounds are in the corresponding record.
- `issue_time` and `retrospective`: arrays named `YYYYMMDD_NOAA_gray`, `_source`, `_body`, `_atoms` and `_cores`. The region-day record gives their common pixel bounds. `_source > 0` is the measured magnetic membership used for features.
- `cea_windows.csv`: reference date, Carrington longitude, rotation latitude, physical width and height, daily projected coordinates and track ID. The window covers the retrospective track's footprint. The forecast model instead uses a CEA view anchored on the issue date.

Magnetic intensities in the JPEG archive are display-equivalent line-of-sight values. The calculated fluxes are image-derived proxies. Calibrated physical measurements can be recovered by mapping the masks to the matching source FITS observations.

The original study retained the frozen assignment of 16 January 2001 after the underlying MDI image was replaced. A new archive built from later downloads can differ on this date and wherever the source images, time coverage or reference catalog differ. The demonstration uses the same daily JPEGs as the study.

## 3. Extract features and CEA sequences

```sh
python methods/03_extract_features.py
```

This stage reads the issue-time archive, computes local magnetic-pole geometry and day-to-day changes, measures the strong-field interface, and adds flare-history counts available at issuance (01:00 UTC). It writes `output/features/` with:

- `base_samples.csv` and `interface_features.csv`: region-day measurements and strong-field interface descriptors.
- `region_features.csv`: the 47 model inputs, morphology grade, date, NOAA number, label and image-sequence index.
- `g2_images.npy`: uint8 array with dimensions `(N, 3, 3, 64, 64)`, indexed by `tensor_index`. The axes represent sample, observation day (−2, −1, 0), channel (gray, assigned membership, valid coverage), and CEA row/column.
- `feature_spec.json`: feature order, grade boundaries, tensor metadata and archive version.

See [Feature dictionary](feature_dictionary.md) for definitions and measurement units. The image grade uses R = J × m / 10,000, where J is the display-equivalent unsigned intensity-area near strong-field interfaces and m is the local polarity-mixing index. G0 has R < 0.6297, G1 has 0.6297 ≤ R < 8.2556, and G2 has R ≥ 8.2556. The default boundaries are the 40th and 89th percentiles of the study's usable image-score distribution. Set `--fit-grade-cutoff` to recompute them from the complete archive.

Quick inspection:

```python
import pandas as pd
import numpy as np

table = pd.read_csv("output/features/region_features.csv")
row = table.loc[table["patch_id"].eq("20240225_13590")].iloc[0]
sequence = np.load("output/features/g2_images.npy", mmap_mode="r")
gray = sequence[int(row["tensor_index"]), :, 0]
print(row[["grade", "mixed_interface", "log_core_area", "prior_M_3d"]])
print(gray.shape)
```

The supplied `examples/cea_sequence.png` illustrates the actual three-frame input for AR13590. Run `python examples/inspect_sequence.py` to inspect the saved example.

## 4. Forecast training

Once the complete historical archive has been built, run the training scripts:

```sh
python methods/04_train_mplus.py
python methods/05_train_severity.py
python methods/06_train_x_specialist.py
python methods/07_assemble_product.py
```

The first script trains the paper's main 24-hour M+ architecture. G0 uses a smoothed historical occurrence rate, G1 uses regularized logistic regression, and G2 combines histogram gradient boosting with the three-frame magnetic-image Transformer. The Transformer uses separate queries for morphology, temporal evolution and flare history. Historical forward blocks determine the probability calibration, fusion weight and two alert thresholds (maximum TSS and nominal 10% FPR). The published fusion uses weights 0.25 and 0.75 for the tabular and image estimates. The timestamp and NOAA identifier exclusions are applied before fitting. The selected 24-hour M+ forecast reaches TSS 0.626 and AP 0.488 on the study replay.

The remaining scripts train the 24/48-hour C5+/M1+/X1+ probability product, select the X-class specialist and combine these probabilities with the east-limb return estimates. Outputs include predicted probabilities, binary verification scores, trained estimators, and model settings. These are independent training stages; the short demonstration sequence is intended for inspecting the image pipeline, CEA geometry and predictors. Training needs observations spanning the development and replay periods with sufficient flare events.

## Observations and citation

The source magnetic observations originate from the SOHO/MDI and SDO/HMI science teams, with access through the Joint Science Operations Center (JSOC). The solar-region summaries and event reports originate from NOAA/SWPC. The revised SRS file includes positional edits from image inspection and adjacent observations. Both the original and revised files are supplied for comparison. The paper describes the reference-catalog revision and retrospective replay conventions.

When using the software or derived products, please cite the associated paper and the Zenodo record for this release.

## Verification of the example

Verification date: 2026-12-18. Tested with Python 3.12.13, NumPy 2.5.1, pandas 3.0.5, SciPy 1.18.0, OpenCV 5.0.0, Astropy 8.0.1, SunPy 8.0.0, scikit-learn 1.9.0 and PyTorch 2.8.0.

The worked example contains 15 matched NOAA region-days over four output dates, yielding 15 retrospective CEA windows, 47 predictors and four G2 image sequences. On 23–25 February, the reconstructed daily magnetic labels and NOAA patch arrays agree with the corresponding study archive. The first output day uses less prehistory than the complete study sequence.

The FITS converters and image-to-feature pipeline have been executed with the supplied observations. The main and multi-threshold training programs, X specialist and return-warning assembly have also been exercised with small historical subsets for functional checks. Those historical subsets are excluded from this release.
