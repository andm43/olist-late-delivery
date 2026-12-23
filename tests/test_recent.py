import numpy as np
import pandas as pd
import pytest

from src.recent import RECENT, recent_features


def orders():
    return pd.DataFrame({
        "order_id": ["old_late", "old_ok", "new"],
        "purchase_ts": ["2018-01-01", "2018-01-01", "2018-01-20"],
        "estimated_ts": ["2018-01-10", "2018-01-10", "2018-02-05"],
        "delivered_ts": ["2018-01-15", "2018-01-06", "2018-02-01"],
        "customer_state": ["SP"] * 3, "seller_state": ["SP"] * 3, "main_seller_id": ["s1"] * 3,
    })


def test_recent_late_orders_raise_the_rate():
    out = recent_features(orders())
    assert list(out.columns) == RECENT
    assert out.loc["new", "late_state_30"] > out.loc["old_ok", "late_state_30"]


def test_future_outcome_does_not_change_features():
    """Mengubah hasil yang belum diketahui pada 20 Januari tidak boleh mengubah fitur pesanan 'new'."""
    a, b = orders(), orders()
    b.loc[2, "delivered_ts"] = "2018-03-30"          # hasil pesanan itu sendiri
    b.loc[0, "delivered_ts"] = "2018-01-25"          # sudah terlambat, tapi baru tiba setelah 20 Januari
    a.loc[0, "delivered_ts"] = "2018-02-20"
    pd.testing.assert_series_equal(recent_features(a).loc["new"], recent_features(b).loc["new"])


def test_no_history_uses_prior():
    out = recent_features(orders().iloc[[2]])
    assert out.loc["new", "late_state_30"] == pytest.approx(0.08)
    assert not np.isnan(out.to_numpy()).any()
