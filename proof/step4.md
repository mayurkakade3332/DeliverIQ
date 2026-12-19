# 4. Decision tree, bagging and random forest
**[Open the executed notebook with outputs and charts](../04_Trees.ipynb)**

Depth 8 won for delivery time and depth 4 for rating risk among depths 4 and 8. Both tasks used 75-estimator bagging and random forests. Final-fold OOB scores for bagging and forest were 0.9117 and 0.9108 R², and 0.7281 and 0.7422 accuracy. Distance × traffic ranked first in both forests.

- [Time splits](../reports/delivery_min_splits.png)
- [Risk splits](../reports/low_rating_splits.png)
- [Time importance](../reports/delivery_min_RandomForestRegressor.csv)
- [Risk importance](../reports/low_rating_RandomForestClassifier.csv)
- [Training code](../train.py)
- [Comparison table](../reports/comparison.csv)
