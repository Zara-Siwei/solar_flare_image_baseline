# Worked examples

## FITS conversion

`fits2jpg_preview/` contains the converted 1 May 2010 HMI and MDI JPEGs from the FITS samples in `../fits2jpg/data/`, including the optional [HMI-matched MDI image](fits2jpg_preview/20100501_mag_MDI_calib.jpg).

## Temporal archive

`demo_result/archive/daily_index.csv` identifies the four output dates from 22 to 25 February 2024. The input JPEGs for the complete six-day example are in `../data/magnetograms/HMI/`.

- [25 February: detected regions and NOAA membership](demo_result/preview/20240225.png)
- [AR13590: three aligned CEA images](cea_sequence.png)
- [47 scalar predictors](demo_result/features/region_features.csv)
- [Fixed retrospective windows](demo_result/archive/cea_windows.csv)

The NOAA and self-detected masks, region records, and image tensor are stored with this example. To regenerate the files, follow the commands in the main README. Run `python examples/inspect_sequence.py` from the release folder to display the saved three-frame CEA sequence.
