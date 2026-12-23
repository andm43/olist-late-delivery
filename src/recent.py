"""Fitur kondisi pengiriman terkini, dihitung hanya dari hal yang SUDAH diketahui saat pesanan dibuat.

Kapan status sebuah pesanan lama diketahui?
- Tepat waktu: saat barang tiba (delivered_ts).
- Terlambat: saat tanggal estimasi terlewat (estimated_ts), walaupun barang belum tiba.
Lama kirimnya baru diketahui saat barang tiba.

Kelompok yang datanya sedikit ditarik ke rata-rata kelompok di atasnya (smoothing),
supaya satu pesanan terlambat tidak membuat penjual baru terlihat 100% buruk.
"""
import numpy as np
import pandas as pd

RECENT = ["late_state_30", "late_route_30", "late_seller_60", "dur_route_30", "dur_seller_60",
          "slack_recent", "slack_seller"]
DAY = 86400


def _seconds(values: pd.Series) -> np.ndarray:
    return pd.to_datetime(values).to_numpy().astype("datetime64[s]").astype("int64")


def rolling_mean(key, asked_at, known_at, value, days, prior, weight) -> np.ndarray:
    """Rata-rata `value` per `key` dari kejadian yang diketahui dalam `days` hari SEBELUM asked_at."""
    out = np.empty(len(asked_at))
    for rows in pd.Series(np.arange(len(asked_at))).groupby(np.asarray(key)).indices.values():
        order = rows[np.argsort(known_at[rows], kind="stable")]
        times = known_at[order]
        total = np.concatenate([[0.0], np.cumsum(value[order])])
        end = np.searchsorted(times, asked_at[rows], side="left")
        start = np.searchsorted(times, asked_at[rows] - days * DAY, side="left")
        out[rows] = (total[end] - total[start] + prior[rows] * weight) / (end - start + weight)
    return out


def recent_features(base: pd.DataFrame) -> pd.DataFrame:
    """Satu baris per order_id. `base` = dw.v_model_base."""
    asked = _seconds(base["purchase_ts"])
    delivered, estimated = _seconds(base["delivered_ts"]), _seconds(base["estimated_ts"])
    late = (delivered > estimated).astype(float)
    status_known = np.minimum(delivered, estimated)
    duration = (delivered - asked) / DAY
    est_days = (estimated - asked) / DAY

    everyone = np.zeros(len(base), dtype=int)
    state = base["customer_state"].astype(str).to_numpy()
    route = (base["seller_state"].astype(str) + ">" + base["customer_state"].astype(str)).to_numpy()
    seller = base["main_seller_id"].astype(str).to_numpy()

    def late_rate(key, days, prior, weight):
        return rolling_mean(key, asked, status_known, late, days, prior, weight)

    def typical(key, days, prior, weight):
        return rolling_mean(key, asked, delivered, duration, days, prior, weight)

    out = pd.DataFrame(index=pd.Index(base["order_id"], name="order_id"))
    late_all = late_rate(everyone, 30, np.full(len(base), 0.08), 20)
    out["late_state_30"] = late_rate(state, 30, late_all, 20)
    out["late_route_30"] = late_rate(route, 30, out["late_state_30"].to_numpy(), 20)
    out["late_seller_60"] = late_rate(seller, 60, late_all, 10)
    dur_all = typical(everyone, 30, np.full(len(base), 12.0), 1)
    dur_state = typical(state, 30, dur_all, 10)
    out["dur_route_30"] = typical(route, 30, dur_state, 10)
    out["dur_seller_60"] = typical(seller, 60, out["dur_route_30"].to_numpy(), 5)
    out["slack_recent"] = est_days - out["dur_route_30"]
    out["slack_seller"] = est_days - out["dur_seller_60"]
    return out[RECENT]
