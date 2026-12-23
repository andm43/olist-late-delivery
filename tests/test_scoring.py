import pandas as pd

from src.features import CATEGORICAL
from src.scoring import Order, explain, risk_level, to_row
from src.train import MODEL_NUMERIC

ORDER = Order("RJ", "SP", "baby", 100.0, 20.0, 400.0, 15.0, 500.0, 3000.0, 12.0, 0.1, 0.1, 14.0, 0.1)


class LateRateModel:
    """Model palsu: skor = tingkat terlambat rute + 0,1 kalau janji di bawah 15 hari."""

    def predict_proba(self, X: pd.DataFrame):
        s = X["late_route_30"] + 0.1 * (X["est_days"] < 15)
        return pd.DataFrame({0: 1 - s, 1: s}).to_numpy()


def test_row_has_every_model_column():
    assert set(to_row(ORDER)) == set(MODEL_NUMERIC + CATEGORICAL)


def test_slack_follows_promised_days():
    row = to_row(ORDER)
    assert row["est_slack"] == 8 and row["slack_recent"] == 6


def test_explain_only_blames_the_factor_that_changed():
    from dataclasses import replace
    bad = replace(ORDER, est_days=10.0)
    effect = explain(LateRateModel(), bad, ORDER).set_index("faktor")["efek"].round(6)
    assert effect["Janji kirim"] == 0.1
    assert (effect.drop("Janji kirim") == 0).all()


def test_risk_levels():
    assert [risk_level(v) for v in (0.0, 0.19, 0.2, 0.49, 0.5, 1.0)] == ["Tinggi", "Tinggi", "Sedang", "Sedang", "Rendah", "Rendah"]
