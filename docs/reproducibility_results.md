# Clean Environment Reproducibility Results

## 1. Verification Overview

- Verification date: 2026-12-05
- Source commit: 93cf6d5
- Operating system: Windows
- Python version: 3.12.10
- Pip version: 25.0.1
- Verification method: Independent GitHub repository clone
- Separate virtual environment: Yes

## 2. Dependency Verification

All 13 declared direct dependencies were available in the
independent virtual environment.

The pip check command reported no broken requirements.

The captured installation output reported requirements already
satisfied; the initial empty-environment installation log was
not retained in the supplied verification output.

## 3. Dataset Reproducibility

The original raw workbook was copied into the independent
repository and verified using SHA-256.

- Raw transaction rows: 1,067,371
- Cleaned purchase rows: 805,549
- Total customer snapshots: 17,759
- Training snapshots: 12,328
- Validation snapshots: 2,659
- Held-out test snapshots: 2,772
- Model input features: 15

The cleaned purchase dataset and customer churn dataset were
independently regenerated.

Both reproduced datasets matched their original SHA-256 hashes.

The reproduced customer dataset also matched the dataset hash
recorded in the frozen model metadata.

## 4. Frozen Model Reproducibility

The frozen Random Forest was independently trained using
14,987 training and validation snapshots.

The held-out test partition was excluded from training.

- Model artifact size: 1,907,829 bytes
- Model artifact SHA-256:
  3c23f5a3132264a08486a7c8955d63b89ff4708e99c3abba4145daacc58fc3cc

The independently generated model artifact matched the original
frozen model SHA-256 exactly.

The original evaluation report was reused as a reference.
The held-out evaluation was not repeated.

## 5. Artifact Integrity Results

| Artifact | Verification method | Result |
|---|---|---|
| Raw workbook | Copy integrity | Exact match |
| Cleaned purchase dataset | Independent generation | Exact match |
| Customer churn dataset | Independent generation | Exact match |
| Frozen Random Forest | Independent training | Exact match |
| Analytics summary | Independent generation | Exact match |
| Monthly analytics | Independent generation | Exact match |
| Country analytics | Independent generation | Exact match |
| SHAP explanations | Independent generation | Exact match |

All eight SHA-256 comparisons passed.

Seven artifacts were independently regenerated.
The raw workbook was copied and verified.

## 6. Explainable AI Reproducibility

SHAP explanations were independently generated using
100 training snapshots.

The five highest-ranked global features were:

1. active_days_180d
2. frequency_180d
3. avg_repeat_gap_days_180d
4. has_repeat_purchase_day_180d
5. monetary_180d

The generated SHAP report matched the original report exactly.

The held-out test partition was not used for SHAP analysis.

## 7. Application Runtime Verification

### FastAPI

- Health endpoint: Passed
- Model loading: Passed
- Model information endpoint: Passed
- Feature count: 15
- Prediction threshold: 0.5
- Probability calibration: Disabled

The independent API was verified on port 8001 to avoid
an existing port conflict.

### Streamlit Dashboard

All four dashboard pages were manually verified:

- Overview
- Historical Analytics
- Customer Risk Prediction
- Explainable AI

The independent dashboard was verified on port 8502. Manual verification confirmed page operation; isolated end-to-end dashboard-to-API prediction was not separately confirmed. Automated API and dashboard tests passed.

## 8. Automated Regression Testing

Command:

    python -m pytest -q -rs

Results:

- Passed: 61
- Failed: 0
- Skipped: 0
- Warnings: 2
- Execution time: 27.12 seconds

Dependency verification:

    python -m pip check

Result: No broken requirements found.

## 9. Known Limitations

- Verification was performed on the same Windows machine.
- Cross-platform reproducibility has not been established.
- Transitive dependencies are not fully pinned.
- The initial empty-environment installation log was not captured.
- Starlette/HTTPX and OpenTelemetry deprecation warnings remain.
- Manual dashboard verification confirmed all four pages;
  individual interactions were not exhaustively retested manually.
- The held-out evaluation was not repeated.
- Model scores are uncalibrated and represent 90-day purchase
  inactivity risk rather than confirmed permanent customer churn.

## 10. Conclusion

The independent repository clone successfully reproduced
the data preparation pipeline, frozen model, historical
analytics and SHAP explanations.

All eight artifact integrity comparisons passed, including
seven independently regenerated artifacts.

The API and dashboard were operational, and all 61 automated
tests passed in the independent environment.

These results establish reproducibility under the tested
Windows environment and dependency configuration.
