# Forecast feature dictionary

The 47 scalar inputs are listed in `feature_spec.json` after running `03_extract_features.py`. The table below follows the order of the paper's input groups. Distances, fluxes and areas measured from the JPEGs are image-derived estimates, with the viewing-angle conventions implemented in the accompanying source.

## Current magnetic configuration (14)

| Feature | Definition |
| --- | --- |
| log_los_flux | ln(1 + unsigned line-of-sight flux proxy in units of 10^20 Mx). |
| abs_net_flux | Absolute net signed-flux fraction. |
| magnetic_center_mu | Intensity-weighted mean of the viewing cosine over assigned member pixels. |
| log_area | ln(1 + assigned member pixel count). |
| log_core_area | ln(1 + compact-core pixel count). |
| core_share | Fraction of unsigned gray-level weight in the compact cores. |
| n_pos | Number of significant positive cores. |
| n_neg | Number of significant negative cores. |
| pole_density_per_1000_mm2 | Significant cores per 1000 Mm² of deprojected member area. |
| pole_centroid_separation_mm | Surface separation of the flux-weighted positive and negative core centroids. |
| closest_opposite_pole_mm | Closest significant opposite-polarity core-centroid separation. |
| mixed_edges_fraction | Fraction of the local pole-graph edges linking opposite polarities. |
| opposite_edge_median_deg | Median angular separation of opposite-polarity edges in the pole graph. |
| strongest_pole_fraction | Fraction of compact-core unsigned weight in the strongest core. |

## Temporal evolution (8)

The daily changes are computed from matched historical observations. Missing or unreliable associations remain missing in the table.

| Feature | Definition |
| --- | --- |
| history_count | Number of available same-instrument regional observations in the three-day window, including issuance day. |
| daily_log_flux_change | Difference of log unsigned flux per elapsed day. |
| daily_log_core_area_change | Difference of log core area per elapsed day. |
| daily_opposite_spacing_change | Difference of median opposite-edge angular separation per day. |
| linked_flux_fraction | Fraction of current core weight linked to cores in the preceding observation. |
| pole_drift_deg_day | Median daily angular residual for matched poles after differential rotation. |
| linked_pole_log_change | Median daily log-weight change for matched cores. |
| three_day_pole_fraction | Fraction of current core weight linked through the previous two observations. |

## Flare history (12)

All counts use ln(1 + count). Event peak times must precede the issue time by the configured 60-minute availability delay. C+ and M+ are cumulative thresholds.

| Feature | Definition |
| --- | --- |
| prior_C_1d | Regional C+ count during the last day. |
| prior_C_3d | Regional C+ count during the last three days. |
| prior_C_7d | Regional C+ count during the last seven days. |
| prior_M_1d | Regional M+ count during the last day. |
| prior_M_3d | Regional M+ count during the last three days. |
| prior_M_7d | Regional M+ count during the last seven days. |
| disk_C_1d | Whole-disk C+ count during the last day. |
| disk_C_3d | Whole-disk C+ count during the last three days. |
| disk_C_7d | Whole-disk C+ count during the last seven days. |
| disk_M_1d | Whole-disk M+ count during the last day. |
| disk_M_3d | Whole-disk M+ count during the last three days. |
| disk_M_7d | Whole-disk M+ count during the last seven days. |

## Strong-field interface and complexity (13)

The strong-field threshold is 150 G in display-equivalent intensity. The interface is formed where distances to strong fields of both signs are at most 4.5 Mm. The contact radius is 15 Mm and the mixing scale is 8 Mm.

| Feature | Definition |
| --- | --- |
| log_interface_area | ln(1 + estimated interface surface area in Mm²). |
| log_near_interface_flux | ln(1 + unsigned intensity-area proxy within 15 Mm of the interface). |
| interface_flux_share | Fraction of regional unsigned weight within 15 Mm of the interface. |
| opposite_contact_fraction | Fraction of strong-field weight within 15 Mm of a strong field of the other sign. |
| opposite_mixing | Intensity-weighted mean of the local two-polarity mixing index on strong-field pixels. |
| interface_gradient_q90 | 90th percentile of the approximate image-field gradient along the interface. |
| strong_polarity_balance | Twice the smaller unsigned strong-field weight divided by the total strong-field weight. |
| nearest_strong_gap_mm | Minimum distance between strong pixels of opposite signs. |
| daily_interface_flux_change | Daily change in log near-interface flux. |
| daily_pole_mixing_change | Daily change of the mixing index. |
| structure_index | Square root of the product of interface flux share, opposite contact fraction, mixing and strong-polarity balance. |
| concentration | Positive increment in interface flux share across linked adjacent observations, or zero when the linkage criteria fail. |
| log_mixed_interface | ln(1 + J × opposite_mixing), where J = exp(log_near_interface_flux) − 1. The grading score R = J × opposite_mixing / 10,000. |

The implementation is primarily in `temporal_membership.py`, `survey_forecast.py`, `disk_magnetic_features.py`, `disk_forecast_models.py` and `cea_features.py`. The image Transformer uses separate CEA tensors alongside these scalar predictors.
