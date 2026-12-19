# 6. Neural networks
**[Open the executed notebook with outputs and charts](../06_ANN.ipynb)**

MLPRegressor and MLPClassifier used scaled numeric inputs, hidden layers of 48 and 24 units, early stopping and a maximum of 350 epochs. The ANN scored R² 0.9581 versus XGBoost 0.9538 and ROC-AUC 0.8097 versus XGBoost 0.8142. The plots show last-fold training loss and validation scores.

- [Time learning curve](../reports/delivery_min_learning.png)
- [Risk learning curve](../reports/low_rating_learning.png)
- [Training code](../train.py)
- [Comparison table](../reports/comparison.csv)
