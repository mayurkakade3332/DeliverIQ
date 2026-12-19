# Eight-minute demonstration

| Time | Show | Talking point |
|---|---|---|
| 0–1 min | Page 1 | At checkout, customers want a realistic time. Dispatch wants early warning of a bad experience. |
| 1–2 min | Page 2 | Contrast average delivery times and two-star risk in light traffic and jams. Other differences between orders may matter. |
| 2–3 min | Page 3 | Show core.py. Exclude ID and both labels. Learn preprocessing on training folds only. |
| 3–4 min | Pages 4–5 | Explain how interaction terms cut average absolute error. Logistic regression narrowly beat XGBoost on ROC-AUC. |
| 4–5 min | Page 6 | Explain the separate calibration set and why the 90% target can fail in a specific segment. |
| 5–7 min | Page 7 and app | Start with the default Bengaluru order. Change bicycle to motorbike. Contrast the ETA and deadline. Show the risk flag and open Model evaluation. |
| 7–8 min | Page 8 | Discuss the missed low ratings, checkout data availability and the need for validation on future orders. |

## Four minutes of questions

- **Why use probabilities?** ROC-AUC compares the ranking of positive and negative orders across thresholds. The 0.50 threshold only controls the demo flag.
- **Why two time estimates?** The ETA estimates the expected duration. The deadline uses a separate predictor plus a buffer estimated from calibration errors.
- **Why does the deadline change by more than the buffer?** The ETA estimator used the full dataset. The promise estimator used 2,400 rows and rounds its output up after adding the buffer.
- **Why avoid automatic coupons?** A risk score does not measure whether a coupon changes the outcome. We need costs, review capacity and an intervention study.
- **What would you monitor?** Track absolute error, coverage by traffic and city, probability calibration and missing values over time.

## Submission notes

The project uses Python 3.11 or 3.12. Install requirements, place the three original PS3 CSVs in data/ and run python train.py followed by python verify.py. Launch with python -m streamlit run app.py. The prediction file is submissions/deliveriq.csv. The optional delivery promise feature is implemented. Use the portal for official scores. Give evaluators access to the private repository before sharing links.
