"""One-sided split conformal delivery promises and error diagnostics."""

from math import ceil
import joblib
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.base import clone


def build():
    d = pd.read_csv("data/deliveriq_train.csv")
    X = d.drop(columns=["delivery_min", "low_rating", "id"])
    y = d.delivery_min
    (_, est), (_, risk) = joblib.load("models.joblib")
    fit, rest = train_test_split(d.index, test_size=0.4, random_state=153)
    cal, audit = train_test_split(rest, test_size=0.5, random_state=153)
    predictor = clone(est).fit(X.loc[fit], y.loc[fit])
    scores = y.loc[cal] - predictor.predict(X.loc[cal])
    margin = float(np.sort(scores)[ceil(0.9 * (len(cal) + 1)) - 1])
    joblib.dump((predictor, margin), "promise.joblib")
    pred = predictor.predict(X.loc[audit])
    deadline = np.ceil(pred + margin)
    groups = d.loc[audit, ["traffic", "city", "vehicle"]].copy()
    groups["covered"] = y.loc[audit] <= deadline
    groups["absolute_error"] = abs(y.loc[audit] - pred)
    groups["lateness"] = np.maximum(0, y.loc[audit] - deadline)
    groups["all"] = "Overall"
    prob = (
        clone(risk)
        .fit(X.loc[fit], d.low_rating.loc[fit])
        .predict_proba(X.loc[audit])[:, 1]
    )
    groups["missed_low"] = (prob < 0.5) & (d.low_rating.loc[audit] == 1)
    groups["low"] = d.low_rating.loc[audit]
    stats = []
    for key in ["all", "traffic", "city", "vehicle"]:
        g = groups.groupby(key).agg(
            orders=("covered", "size"),
            coverage=("covered", "mean"),
            MAE=("absolute_error", "mean"),
            mean_overrun=("lateness", "mean"),
            missed=("missed_low", "sum"),
            low=("low", "sum"),
        )
        g.index.name = "segment"
        stats.append(g.assign(group=key))
    summary = pd.concat(stats)
    summary.to_csv("reports/audit.csv")
    print(margin, summary.round(3))
    for field in ["traffic", "weather", "city", "vehicle", "order_hour"]:
        d.groupby(field, dropna=False).agg(
            orders=("id", "size"),
            minutes=("delivery_min", "mean"),
            low_rate=("low_rating", "mean"),
        ).to_csv("reports/eda_" + field + ".csv")


if __name__ == "__main__":
    build()
