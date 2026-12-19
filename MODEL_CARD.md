# DeliverIQ model card

## Intended use

This classroom prototype supports checkout estimates and manual review. The training set has 4,000 orders across five cities. Of these, 1,445 received two stars or fewer. The 1,500 test orders have no labels. The workflow assumes the restaurant prep estimate, rider and traffic information are available at checkout. Verify those timestamps before deployment.

## Evidence

| Selected model | Metric | Five-fold mean ± standard deviation |
|---|---|---|
| Degree-two polynomial Ridge | MAE | 3.70 ± 0.05 minutes |
| Degree-two polynomial Ridge | RMSE | 4.71 ± 0.07 minutes |
| Degree-two polynomial Ridge | R² | 0.9613 ± 0.0032 |
| Logistic regression | ROC-AUC | 0.8166 ± 0.0124 |
| Logistic regression | Precision | 70.8% ± 2.2 percentage points |
| Logistic regression | Recall | 55.0% ± 1.7 percentage points |

Linear regression averaged 4.50 minutes of absolute error. Interactions reduced this to 3.70. The logarithmic target did worse after conversion to minutes. The linear model's positive distance–traffic coefficient suggests longer trips in congestion take more time. The logistic model associates traffic jams with higher risk. Interpret individual weights cautiously because the engineered features overlap.

## Validation and selection

The same five shuffled folds stratified by low rating use seed 42. The models exclude ID and both outcomes. Each outer training fold learns its own imputation, encoding and scaling. Weather was missing in 116 training and 39 test rows. The pipeline assigns an unknown category. Peak times and traffic weights are assumptions.

Compare linear and regularized models, trees of depth 4 and 8, bagging, random forests, AdaBoost, XGBoost and multilayer perceptrons. XGBoost uses a training-only holdout and patience of 20 rounds. AdaBoost evaluates staged predictions on that holdout and refits with the selected round count. The neural networks use internal early stopping. The diagnostic tree, coefficient, importance and learning files illustrate the final fold. ROC, confusion and residual plots use out-of-fold predictions.

Choose by average R² and ROC-AUC, then refit on all training rows. Reusing folds for selection can make results optimistic. The local scoring formula yields about 79.72 points. Only the platform can measure the hidden leaderboard result.

## Decision limits

At a 0.50 review threshold, about 71 of every 100 flagged orders are low-rated, but about 45 of every 100 actual low ratings go undetected. Pilot the threshold against coupon cost and review capacity. No coupon is sent. Check probability calibration, drift and city-level errors before deployment. The vehicle comparison cannot establish causality. Extreme input combinations may extrapolate beyond the observed orders.

## Delivery promise and segment audit

The ETA estimates the average time for a similar order. For a more conservative customer promise, promise.py refits the chosen regression architecture on 2,400 orders. It sorts actual minus predicted minutes on 800 calibration orders. The 721st residual adds 5.86 minutes to this separate model's estimate. Round the deadline up to a whole minute. This one-sided split conformal method targets 90% marginal coverage under exchangeability.

In the remaining 800 orders, 721 arrived by the deadline (90.1%). Coverage fell to 79 of 92 in jams (85.9%) and 143 of 167 in Mumbai (85.6%). Review those segments before operational use. The earlier model comparison used all training rows, so this is an internal diagnostic after model selection. A fresh prospective sample is needed for independent confirmation.

In reports/audit.csv, MAE and mean overrun refer to the separate promise predictor and its rounded deadline. Mean overrun includes zeros for on-time orders. The low-rating counts use a separate classifier fit on the same 2,400 rows. The full-data classifier still generates the submission.
