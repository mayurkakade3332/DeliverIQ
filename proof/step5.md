# 5. Boosting
**[Open the executed notebook with outputs and charts](../05_Boosting.ipynb)**

We used a manual five-fold parameter grid for both targets. AdaBoost compared learning rates 0.2 and 0.7 and selected the best stage after fitting up to 65 rounds. XGBoost compared depths 3 and 5 with 20-round early stopping. Both used an internal 18% validation split within the training fold to choose rounds before refitting. Depth 3 scored R² 0.9538 and ROC-AUC 0.8142. AdaBoost uses retrospective stage selection, so it does not halt training early.

- [Training code](../train.py)
- [Comparison table](../reports/comparison.csv)
