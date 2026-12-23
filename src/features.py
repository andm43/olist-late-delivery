"""Membuat fitur dari dw.v_model_base.

Aturan utama: hanya informasi yang sudah ada saat pesanan dibuat.
delivered_ts hanya dipakai untuk membuat target, tidak masuk ke X.
"""
import numpy as np
import pandas as pd

FORBIDDEN = {
    "delivered_ts", "order_delivered_customer_date", "order_delivered_carrier_date",
    "order_approved_at", "review_score", "late",
}
NUMERIC = [
    "est_days", "distance_km", "same_state", "n_items", "n_sellers", "total_price",
    "total_freight", "freight_ratio", "total_weight_g", "total_volume_cm3",
    "max_installments", "purchase_dow",
]
CATEGORICAL = ["customer_state", "seller_state", "main_category", "payment_type_main"]


def haversine_km(lat1, lon1, lat2, lon2):
    """Jarak garis lurus di permukaan bumi, dalam km. NaN kalau salah satu koordinat kosong."""
    lat1, lon1, lat2, lon2 = (np.radians(np.asarray(v, dtype=float)) for v in (lat1, lon1, lat2, lon2))
    a = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    return 6371.0088 * 2 * np.arcsin(np.sqrt(a))


def build_features(base: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """Mengembalikan (X, y). Satu baris per order_id, index = order_id."""
    if base["order_id"].duplicated().any():
        raise ValueError("base harus satu baris per order_id")
    df = base.set_index("order_id")
    purchase = pd.to_datetime(df["purchase_ts"])
    estimated = pd.to_datetime(df["estimated_ts"])
    delivered = pd.to_datetime(df["delivered_ts"])

    X = pd.DataFrame(index=df.index)
    X["est_days"] = (estimated - purchase).dt.total_seconds() / 86400
    X["distance_km"] = haversine_km(df["customer_lat"], df["customer_lng"], df["seller_lat"], df["seller_lng"])
    X["same_state"] = (df["customer_state"] == df["seller_state"]).astype(int)
    for col in ["n_items", "n_sellers", "total_price", "total_freight", "total_weight_g",
                "total_volume_cm3", "max_installments"]:
        X[col] = pd.to_numeric(df[col], errors="coerce")
    X["freight_ratio"] = X["total_freight"] / X["total_price"].replace(0, np.nan)
    X["purchase_dow"] = purchase.dt.dayofweek
    for col in CATEGORICAL:
        X[col] = df[col].fillna("unknown").astype(str)

    X = X[NUMERIC + CATEGORICAL]
    leaked = FORBIDDEN & set(X.columns)
    if leaked:
        raise AssertionError(f"Kolom bocor masuk ke fitur: {leaked}")
    y = (delivered > estimated).astype(int).rename("late")
    return X, y


class RouteSlack:
    """Menambah fitur `est_slack`: estimasi hari kirim dikurangi median waktu kirim historis di rute yang sama.

    Median dihitung HANYA dari data latih (pesanan masa lalu), jadi tidak ada kebocoran.
    Rute = (seller_state, customer_state); kalau rute belum pernah terlihat, pakai median per
    customer_state, lalu median keseluruhan.
    """

    def fit(self, X: pd.DataFrame, duration_days: pd.Series) -> "RouteSlack":
        d = X[["seller_state", "customer_state"]].assign(dur=duration_days.loc[X.index])
        self.route_ = d.groupby(["seller_state", "customer_state"])["dur"].median()
        self.state_ = d.groupby("customer_state")["dur"].median()
        self.global_ = float(d["dur"].median())
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        keys = pd.MultiIndex.from_frame(X[["seller_state", "customer_state"]])
        typical = pd.Series(self.route_.reindex(keys).to_numpy(), index=X.index)
        typical = typical.fillna(X["customer_state"].map(self.state_)).fillna(self.global_)
        out = X.copy()
        out["typical_days"] = typical
        out["est_slack"] = out["est_days"] - typical
        return out
