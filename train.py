"""Run from project root. All comparisons use the same five folds."""

import os

for key in ["OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"]:
    os.environ[key] = "1"
import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn import (
    ensemble as en,
    tree,
    linear_model as lm,
    neural_network as nn,
    metrics as m,
)
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.preprocessing import PolynomialFeatures
from sklearn.compose import TransformedTargetRegressor
from sklearn.pipeline import make_pipeline
from sklearn.base import clone
from xgboost import XGBRegressor, XGBClassifier
from core import model, np, pd

D = pd.read_csv("data/deliveriq_train.csv")
T = pd.read_csv("data/deliveriq_test.csv")
S = pd.read_csv("data/deliveriq_sample_submission.csv")
assert (
    T.id.equals(S.id)
    and T.id.is_unique
    and D.id.is_unique
    and set(T.id).isdisjoint(D.id)
)
X = D[T.columns].drop(columns="id")
folds = list(StratifiedKFold(5, shuffle=True, random_state=42).split(X, D.low_rating))
rows = []
winners = []


def candidates(cls):
    if cls:
        yield "Logistic", lm.LogisticRegression(max_iter=1500)
    else:
        for name, est in [
            ("Linear", lm.LinearRegression()),
            (
                "Polynomial",
                make_pipeline(
                    PolynomialFeatures(2, include_bias=False), lm.Ridge(alpha=5)
                ),
            ),
            ("Ridge", lm.Ridge()),
            ("Lasso", lm.Lasso(alpha=0.025)),
            ("ElasticNet", lm.ElasticNet(alpha=0.03)),
        ]:
            yield name, est
            yield name + " log", TransformedTargetRegressor(
                regressor=est, func=np.log1p, inverse_func=np.expm1
            )
    tr, bag, rf, ada, xgb, mlp = (
        (
            tree.DecisionTreeClassifier,
            en.BaggingClassifier,
            en.RandomForestClassifier,
            en.AdaBoostClassifier,
            XGBClassifier,
            nn.MLPClassifier,
        )
        if cls
        else (
            tree.DecisionTreeRegressor,
            en.BaggingRegressor,
            en.RandomForestRegressor,
            en.AdaBoostRegressor,
            XGBRegressor,
            nn.MLPRegressor,
        )
    )
    for depth in [4, 8]:
        yield f"Tree {depth}", tr(max_depth=depth, min_samples_leaf=12, random_state=42)
    for method in [bag, rf]:
        yield method.__name__, method(n_estimators=75, oob_score=True, random_state=42)
    for rate in [0.2, 0.7]:
        yield f"Ada {rate}", ada(n_estimators=65, learning_rate=rate, random_state=42)
    for depth in [3, 5]:
        yield f"XGB {depth}", xgb(
            n_estimators=350,
            max_depth=depth,
            learning_rate=0.065,
            early_stopping_rounds=20,
            n_jobs=1,
            random_state=42,
        )
    yield "ANN", mlp(
        hidden_layer_sizes=(48, 24), early_stopping=True, max_iter=350, random_state=42
    )


def fit(name, est, x, y, cls):
    pipe = model(clone(est))
    if name.startswith(("Ada", "XGB")):
        a, b, c, d = train_test_split(
            x, y, test_size=0.18, random_state=42, stratify=y if cls else None
        )
        prep = pipe[:-1]
        u = prep.fit_transform(a, c)
        v = prep.transform(b)
        base = pipe[-1]
        if name.startswith("XGB"):
            base.fit(u, c, eval_set=[(v, d)], verbose=False)
            rounds = base.best_iteration + 1
            base.set_params(early_stopping_rounds=None)
        else:
            base.fit(u, c)
            scores = (
                [m.roc_auc_score(d, p[:, 1]) for p in base.staged_predict_proba(v)]
                if cls
                else [m.r2_score(d, p) for p in base.staged_predict(v)]
            )
            rounds = int(np.argmax(scores)) + 1
        base.set_params(n_estimators=rounds)
    return pipe.fit(x, y)


def plot(name):
    plt.tight_layout()
    plt.savefig("reports/" + name + ".png", dpi=135)
    plt.close("all")


for cls, target in enumerate(["delivery_min", "low_rating"]):
    y = D[target]
    best = -np.inf
    tree_best = -np.inf
    for name, est in candidates(cls):
        oof = np.zeros(len(y))
        metrics = []
        for a, b in folds:
            pipe = fit(name, est, X.iloc[a], y.iloc[a], cls)
            z = X.iloc[b]
            p = pipe.predict_proba(z)[:, 1] if cls else pipe.predict(z)
            oof[b] = p
            actual = y.iloc[b]
            if cls:
                labels = p >= 0.5
                metrics.append(
                    [
                        m.roc_auc_score(actual, p),
                        m.accuracy_score(actual, labels),
                        m.precision_score(actual, labels, zero_division=0),
                        m.recall_score(actual, labels),
                        m.f1_score(actual, labels),
                    ]
                )
            else:
                metrics.append(
                    [
                        m.r2_score(actual, p),
                        m.mean_absolute_error(actual, p),
                        np.sqrt(m.mean_squared_error(actual, p)),
                    ]
                )
        score = np.mean(metrics, axis=0)[0]
        row = dict(target=target, model=name)
        for key, values in zip(
            (
                ["AUC", "accuracy", "precision", "recall", "F1"]
                if cls
                else ["R2", "MAE", "RMSE"]
            ),
            np.array(metrics).T,
        ):
            row[key] = np.mean(values)
            row[key + "_std"] = np.std(values)
        print(target, name, round(score, 5), flush=True)
        if score > best:
            best = score
            win = (name, est, oof)
        if name.startswith("Tree") and score > tree_best:
            tree_best = score
            plt.figure(figsize=(16, 6))
            tree.plot_tree(
                pipe[-1],
                max_depth=2,
                feature_names=pipe[1].get_feature_names_out(),
                filled=True,
                fontsize=8,
            )
            plot(target + "_splits")
        if hasattr(pipe[-1], "oob_score_"):
            row["last_fold_oob"] = pipe[-1].oob_score_
        if name.startswith("RandomForest") or name in ["Linear", "Logistic"]:
            weights = (
                pipe[-1].feature_importances_
                if name.startswith("Random")
                else pipe[-1].coef_.ravel()
            )
            pd.Series(
                weights, index=pipe[1].get_feature_names_out(), name="weight"
            ).sort_values(ascending=False).to_csv(
                "reports/" + target + "_" + name + ".csv"
            )
        if name == "ANN":
            fig, axs = plt.subplots(1, 2, figsize=(9, 4))
            for ax, seq, label in zip(
                axs,
                [pipe[-1].loss_curve_, pipe[-1].validation_scores_],
                ["Training loss", "Validation accuracy" if cls else "Validation R²"],
            ):
                ax.plot(seq)
                ax.set(xlabel="Epoch", ylabel=label)
            plot(target + "_learning")
        rows.append(row)
    name, est, p = win
    final = fit(name, est, X, y, cls)
    winners.append((name, final))
    future = T.drop(columns="id")
    S[target] = final.predict_proba(future)[:, 1] if cls else final.predict(future)
    if cls:
        m.RocCurveDisplay.from_predictions(y, p)
        plot("roc")
        m.ConfusionMatrixDisplay.from_predictions(y, p >= 0.5)
        plot("confusion")
    else:
        plt.scatter(p, y - p, s=5, alpha=0.35)
        plt.axhline(0, color="black")
        plt.xlabel("Predicted minutes")
        plt.ylabel("Actual minus predicted minutes")
        plot("residual")
pd.DataFrame(rows).to_csv("reports/comparison.csv", index=False)
assert (
    S.low_rating.between(0, 1).all()
    and (S.delivery_min > 0).all()
    and np.isfinite(S.values).all()
)
S.to_csv("submissions/deliveriq.csv", index=False)
joblib.dump(winners, "models.joblib")
print([w[0] for w in winners])

from promise import build

build()
