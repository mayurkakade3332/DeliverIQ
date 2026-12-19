import pandas as pd
import numpy as np
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer


def features(frame):
    d = frame.copy()
    d["peak"] = d.order_hour.isin([12, 13, 14, 19, 20, 21]).astype(int)
    d["distance_traffic"] = d.distance_km * d.traffic.map(
        {"Low": 1, "Medium": 2, "High": 3, "Jam": 4}
    )
    d["bad_weather"] = d.weather.isin(["Rain", "Storm", "Fog"]).astype(int)
    d["experience"] = pd.cut(
        d.rider_experience_months,
        [-np.inf, 6, 24, np.inf],
        labels=["new", "regular", "experienced"],
    ).astype(object)
    return d


cats = ["city", "weekday", "weather", "traffic", "vehicle", "experience"]
nums = "distance_km restaurant_prep_min items order_hour rider_rating rider_experience_months festival_day multiple_deliveries restaurant_rating peak distance_traffic bad_weather".split()


def model(estimator):
    categorical = Pipeline(
        [
            ("missing", SimpleImputer(strategy="constant", fill_value="Unknown")),
            ("encode", OneHotEncoder(handle_unknown="ignore")),
        ]
    )
    numeric = Pipeline(
        [("missing", SimpleImputer(strategy="median")), ("scale", StandardScaler())]
    )
    prep = ColumnTransformer([("cat", categorical, cats), ("num", numeric, nums)])
    return Pipeline(
        [
            ("features", FunctionTransformer(features)),
            ("prep", prep),
            ("model", estimator),
        ]
    )
