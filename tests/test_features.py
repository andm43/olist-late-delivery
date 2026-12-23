import numpy as np
import pandas as pd
import pytest

from src.features import CATEGORICAL, FORBIDDEN, NUMERIC, RouteSlack, build_features, haversine_km


def make_base(**overrides):
    row = dict(
        order_id="o1", purchase_ts="2018-01-01 10:00", estimated_ts="2018-01-11 10:00",
        delivered_ts="2018-01-12 10:00", customer_state="SP", seller_state="SP",
        customer_lat=-23.5, customer_lng=-46.6, seller_lat=-22.9, seller_lng=-43.2,
        n_items=2, n_sellers=1, total_price=100.0, total_freight=20.0,
        total_weight_g=500.0, total_volume_cm3=1000.0, main_category="toys",
        payment_type_main="credit_card", max_installments=3,
    )
    row.update(overrides)
    return pd.DataFrame([row])


def test_haversine_one_degree_longitude_at_equator():
    assert haversine_km(0, 0, 0, 1) == pytest.approx(111.19, abs=0.05)


def test_target_and_basic_features():
    X, y = build_features(make_base())
    assert y.loc["o1"] == 1
    assert X.loc["o1", "est_days"] == pytest.approx(10.0)
    assert X.loc["o1", "freight_ratio"] == pytest.approx(0.2)
    assert X.loc["o1", "same_state"] == 1
    assert list(X.columns) == NUMERIC + CATEGORICAL


def test_on_time_is_zero():
    _, y = build_features(make_base(delivered_ts="2018-01-11 09:00"))
    assert y.loc["o1"] == 0


def test_no_forbidden_columns():
    X, _ = build_features(make_base())
    assert not (FORBIDDEN & set(X.columns))


def test_one_row_per_order():
    base = pd.concat([make_base(order_id="a"), make_base(order_id="b")])
    X, y = build_features(base)
    assert len(X) == len(y) == 2
    with pytest.raises(ValueError):
        build_features(pd.concat([make_base(), make_base()]))


def test_unknown_zip_keeps_row_with_nan_distance():
    X, _ = build_features(make_base(seller_lat=None, seller_lng=None))
    assert len(X) == 1
    assert np.isnan(X.loc["o1", "distance_km"])


def test_missing_product_info_and_category():
    X, _ = build_features(make_base(total_weight_g=None, total_volume_cm3=None, main_category=None, total_price=0))
    assert np.isnan(X.loc["o1", "total_weight_g"])
    assert X.loc["o1", "main_category"] == "unknown"
    assert np.isnan(X.loc["o1", "freight_ratio"])


def test_route_slack_uses_route_then_state_then_global():
    train = pd.DataFrame({"seller_state": ["SP", "SP", "RJ"], "customer_state": ["SP", "SP", "BA"],
                          "est_days": [10.0, 10.0, 20.0]}, index=["a", "b", "c"])
    dur = pd.Series([4.0, 6.0, 15.0], index=["a", "b", "c"])
    rs = RouteSlack().fit(train, dur)
    test = pd.DataFrame({"seller_state": ["SP", "MG", "MG"], "customer_state": ["SP", "BA", "AM"],
                         "est_days": [12.0, 20.0, 30.0]}, index=["x", "y", "z"])
    out = rs.transform(test)
    assert out.loc["x", "est_slack"] == pytest.approx(12 - 5)
    assert out.loc["y", "typical_days"] == pytest.approx(15)
    assert out.loc["z", "typical_days"] == pytest.approx(6)
