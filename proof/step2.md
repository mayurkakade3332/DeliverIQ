# 2. Features and leak-free pipeline
**[Open the executed notebook with outputs and charts](../02_Features.ipynb)**

The pipeline builds peak-hour, adverse-weather, distance × traffic and rider experience features. A ColumnTransformer imputes, scales and one-hot encodes data inside each training fold. Five stratified folds use seed 42. Both outcomes and the order ID are excluded.

- [Pipeline](../core.py)
- [Training folds](../train.py)
