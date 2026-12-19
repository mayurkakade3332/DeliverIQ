# 1. EDA and data quality
**[Open the executed notebook with outputs and charts](../01_DeliverIQ.ipynb)**

### Findings from the 4,000 training orders

1. Weather is missing in 116 training rows (2.9%). Keep these rows and label missing weather as unknown in the pipeline.
2. Delivery time is right-skewed (1.50). The mean is 52.27 minutes and the median is 47.4.
3. The upper IQR fence is 104.35 minutes, with 151 flagged orders. Long trips can be genuine delays. Keep flagged orders in validation so the evaluation includes difficult cases.
4. Low ratings account for 1,445 orders (36.125%). Accuracy alone can hide missed low ratings.
5. Distance has a strong positive Pearson correlation with delivery time (0.815). Preparation time has a weaker correlation (0.263).
6. Average time increases from 45.8 minutes in low traffic to 70.3 minutes in jams. Low-rating rates increase from 23.0% to 62.3%.
7. Actual delivery time correlates with low ratings (0.460), but it is unknown at checkout. Neither outcome is used as an input.


- [EDA notebook](../01_DeliverIQ.ipynb)
- [Traffic summaries](../reports/eda_traffic.csv)
