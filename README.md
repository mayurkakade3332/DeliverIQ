# DeliverIQ

Estimate how long a food order will take and how likely it is to receive two stars or fewer. The interactive demo compares two vehicles for the same order across five Indian cities.

## Team and suggested responsibilities

| Teammate | Branch | Review area |
| --- | --- | --- |
| [Mayur Kakade](https://github.com/mayurkakade3332) | `mayur-evaluation` | 7 · Model evaluation, app and integration |
| [abhay-lahane-4180](https://github.com/abhay-lahane-4180) | `eda-analysis` | 1 · EDA and data quality |
| [Poorva Verma](https://github.com/Poorvaa14) | `feature-engineering` | 2 · Features and preprocessing |
| [Sangale Prachi Ravindra](https://github.com/Prachisangale1210) | `regression-models` | 3 · Regression and classification |
| [SharatMohakud](https://github.com/SharatMohakud) | `tree-models` | 4 · Decision trees, bagging and random forests |
| [Sushilkumar Navanath Pawar](https://github.com/sushil-kumar4383) | `boosting-ann` | 5–6 · Boosting and neural networks |

See the [collaboration guide](CONTRIBUTING.md) for setup, checks and pull requests.

## Executed notebooks

Open any notebook to read the saved results. To rerun one, use the repository root and the three original PS3 CSVs described below. Steps 3–6 refit their models and check the scores against the five-fold report. Step 7 compares all 29 configurations and recomputes the two selected models.

| Step | Code and outputs | Evidence |
| --- | --- | --- |
| 1 | [EDA and data quality](01_DeliverIQ.ipynb) | [Proof](proof/step1.md) |
| 2 | [Feature engineering and pipeline](02_Features.ipynb) | [Proof](proof/step2.md) |
| 3 | [Regression family](03_Regression.ipynb) | [Proof](proof/step3.md) |
| 4 | [Decision trees, bagging and random forests](04_Trees.ipynb) | [Proof](proof/step4.md) |
| 5 | [AdaBoost and XGBoost](05_Boosting.ipynb) | [Proof](proof/step5.md) |
| 6 | [Neural networks](06_ANN.ipynb) | [Proof](proof/step6.md) |
| 7 | [Model evaluation and selection](07_Evaluation.ipynb) | [Proof](proof/step7.md) |

## Run on Windows

Extract the entire folder. With Python 3.11 and the Windows Python launcher installed, double-click **start.cmd**. The launcher creates a virtual environment, installs requirements, trains if needed and starts Streamlit on localhost. The first run needs internet access for dependencies. Use only trusted local model files.

The private download includes the data. For a Git clone, put deliveriq_train.csv, deliveriq_test.csv and deliveriq_sample_submission.csv from the PS3 brief in data/ first. Git excludes those inputs, predictions and trained models. Run commands from the project root.

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe train.py
.\.venv\Scripts\python.exe verify.py
.\.venv\Scripts\python.exe -m streamlit run app.py
```

## Project guide

- Open 01_DeliverIQ.ipynb for exploration and the two baseline models.
- core.py builds checkout features and preprocessing. train.py reproduces the 29 model configurations, diagnostics and final predictions with a single command after setup.
- reports/comparison.csv contains five-fold means and standard deviations. The last-fold OOB column describes bagging and random forests only. See MODEL_CARD.md for interpretation.
- submissions/deliveriq.csv is the candidate for the leaderboard. baseline.csv is for comparison only. The rating column contains probabilities.
- verify.py checks the submission schema, row order, probability bounds, positive times and the Streamlit controls.

## Demo walkthrough

Open the default Bengaluru order on Friday at 9 pm. It is raining, traffic is jammed and the trip covers 6 km. Change the bicycle to a motorbike. The estimated time drops from 149.4 to 107.3 minutes, while predicted low-rating risk remains high at 93.3%. Explain why the team would still review the order. Open Model evaluation to show the validation results and switch outcomes to inspect both plots.

![Out-of-fold residuals](reports/residual.png)

## Presentation and customer promise

Open [Presentation.html](Presentation.html) locally in a browser and use Page Down to advance. [The demo guide](DEMO.md) gives the eight-minute walkthrough and Q&A. The [model card](MODEL_CARD.md) explains where promises fall short.

The app now provides a rounded delivery promise from a separately calibrated model. Run python promise.py after training to regenerate just this component. A full python train.py run includes this step. The internal evaluation appears in [audit.csv](reports/audit.csv). It is separate from the leaderboard predictions.

[Presentation PDF](DeliverIQ_Slides.pdf) · [Silent walkthrough with on-screen explanations](DeliverIQ_Demo.mp4) · [Audit and limitations](MODEL_CARD.md)
