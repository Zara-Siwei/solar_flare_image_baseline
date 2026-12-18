# Reference catalogs

These tables originate from the NOAA Space Weather Prediction Center (SWPC).

| File | Description |
| --- | --- |
| `srs_original.csv` | Original parsed Solar Region Summary reference table used in the study. |
| `srs_revised.csv` | Reference table after region-position and catalog-entry corrections. |
| `srs_position_changes.csv` | Tabular comparison of original and revised records. |
| `srs_revision_notes.md` | Positional correction notes. |
| `flare_events.csv` | Parsed SWPC solar event reports, with event times, peak class and region associations. |
| `quality_exclusions.csv` | Manual exclusions for severely incomplete MDI images. |

In the SRS tables, `date` is the catalog date (YYYYMMDD), `NMBR` is the NOAA identifier, `LOCATION` is a Stonyhurst location such as N15E20, and `LO` is the catalog Carrington longitude. The other fields retain the SRS area, sunspot count, extent and magnetic type. The recognition algorithm projects the Stonyhurst locations using the solar B0 angle. The corrected positions were established from magnetogram inspection and, where needed, neighboring observations.

In the flare table, `start_time`, `peak_time` and `end_time` use UTC. `flare_class` and `active_region` contain the parsed class and resolved NOAA association, with the original values retained in the corresponding reported fields. `source_file` and `source_line` identify the source SWPC report. The forecasting scripts preserve missing or unattributed events in verification rather than converting them into negative labels.
