from streamlit.testing.v1 import AppTest
import pandas as pd
import numpy as np

s = pd.read_csv("submissions/deliveriq.csv")
template = pd.read_csv("data/deliveriq_sample_submission.csv")
assert s.columns.equals(template.columns) and s.id.equals(template.id)
assert len(s) == 1500 and s.id.is_unique and np.isfinite(s.values).all()
assert s.low_rating.between(0, 1).all() and (s.delivery_min > 0).all()
app = AppTest.from_file("app.py", default_timeout=60).run()
assert not app.exception and len(app.metric) == 3
print([m.value for m in app.metric])
start = app.metric[0].value
app.selectbox[1].select("motorbike").run()
assert not app.exception and app.metric[0].value != start
print([m.value for m in app.metric])
app.radio[0].set_value("low_rating").run()
assert not app.exception
print("Passed submission and app checks")

audit = pd.read_csv("reports/audit.csv")
assert audit.orders.iloc[0] == 800 and audit.coverage.between(0,1).all()
for group in ["traffic","city","vehicle"]:
    split = audit[audit.group == group]
    assert split.orders.sum() == 800
    assert np.isclose(np.average(split.coverage,weights=split.orders),audit.coverage.iloc[0])
assert "Suggested promise" in app.info[0].value
assert (app.dataframe[0].value["Promise (min)"]>0).all()
print("Passed promise and audit checks")
