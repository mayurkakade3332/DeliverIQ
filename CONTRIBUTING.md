# Working together on DeliverIQ

Accept your GitHub invitation and agree on one branch per person. These are suggested responsibilities for review and improvements. Record the work you actually do in your pull request.

| Teammate | Branch | Review area | First check |
| --- | --- | --- | --- |
| [Mayur Kakade](https://github.com/mayurkakade3332) | `mayur-evaluation` | 7 · Model evaluation, app and integration | Run verify.py and compare the app with reports/comparison.csv. |
| [abhay-lahane-4180](https://github.com/abhay-lahane-4180) | `eda-analysis` | 1 · EDA and data quality | Run 01_DeliverIQ.ipynb and check the written findings. |
| [Poorva Verma](https://github.com/Poorvaa14) | `feature-engineering` | 2 · Features and preprocessing | Test missing weather and unseen categories in core.py. |
| [Sangale Prachi Ravindra](https://github.com/Prachisangale1210) | `regression-models` | 3 · Regression and classification | Compare raw and log target results and check coefficient interpretations. |
| [SharatMohakud](https://github.com/SharatMohakud) | `tree-models` | 4 · Decision trees, bagging and random forests | Review depth choices, OOB scores and feature importance. |
| [Sushilkumar Navanath Pawar](https://github.com/sushil-kumar4383) | `boosting-ann` | 5–6 · Boosting and neural networks | Check boosting round selection and interpret both ANN learning curves. |

## First setup on Windows

From the parent folder where you want a new copy, run the following in PowerShell. Replace eda-analysis with your agreed branch. If you already cloned this repository, enter its folder, run `git fetch origin` and switch branches.

```powershell
git clone https://github.com/mayurkakade3332/DeliverIQ.git
cd DeliverIQ
git switch eda-analysis
git branch --show-current
```

Copy the three original PS3 CSVs into data/ as described in [README.md](README.md). Run `.\start.cmd` once to install dependencies, train and launch the app. Use Ctrl+C to stop it.

## Submit a change

1. Start with a clean working tree. Run `git fetch origin` followed by `git merge origin/main` on your work branch. Coordinate edits to train.py because several steps use it.
2. Review your changes with `git status` and `git diff`. If model code changed, run `.\.venv\Scripts\python.exe train.py`. Then run `.\.venv\Scripts\python.exe verify.py`. Review any regenerated reports.
3. Stage only the intended files. Keep raw CSVs, submission files, credentials and model binaries out of Git. Clear notebook outputs that expose raw rows before staging.
4. Example for a change to the EDA proof file, from the EDA branch only

```powershell
git add proof/step1.md
git diff --cached
git commit -m "Clarify how we checked long delivery times"
git push -u origin HEAD
```

5. Open a [pull request](https://github.com/mayurkakade3332/DeliverIQ/compare) with base `main` and your work branch as the comparison. Explain what changed, what you tested and any remaining concerns. Ask a teammate to review before merging.
6. Coordinate with the team before using a leaderboard attempt or submitting a final version.
