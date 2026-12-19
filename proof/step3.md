# 3. Regression family
**[Open the executed notebook with outputs and charts](../03_Regression.ipynb)**

We compared Linear, degree-two polynomial Ridge, Ridge, Lasso and Elastic Net on raw and log1p delivery time. Polynomial Ridge scored R² 0.9613 on raw minutes versus 0.9346 after log transformation and inversion. Logistic regression scored ROC-AUC 0.8166. In the last fold, a one-standard-deviation increase in prep time corresponded to about 6.18 more minutes in the linear model, holding other inputs fixed. The logistic jam coefficient exceeded low traffic by 1.34 log-odds units, conditional on the other encoded inputs. The distance interaction also varies with traffic.

- [Linear coefficients](../reports/delivery_min_Linear.csv)
- [Logistic coefficients](../reports/low_rating_Logistic.csv)
- [Training code](../train.py)
- [Comparison table](../reports/comparison.csv)
