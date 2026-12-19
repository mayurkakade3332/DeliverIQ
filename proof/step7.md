# 7. Evaluation and selection
**[Open the executed notebook with outputs and charts](../07_Evaluation.ipynb)**

Across 29 configurations, we selected polynomial Ridge by mean five-fold R² (0.9613) and logistic regression by mean ROC-AUC (0.8166). The comparison CSV gives metric means and standard deviations. At the provisional 0.50 manual review threshold, precision was 70.8% and recall was 55.0%. The threshold limits unnecessary reviews but misses roughly 45% of low ratings. Validate review cost before deployment.

- [Confusion matrix](../reports/confusion.png)
- [ROC](../reports/roc.png)
- [Residuals](../reports/residual.png)
- [Model card](../MODEL_CARD.md)
- [Training code](../train.py)
- [Comparison table](../reports/comparison.csv)
