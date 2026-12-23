"""Menilai satu pesanan baru dan menjelaskan skornya. Dipakai halaman Prediksi pesanan di app.py."""
from dataclasses import dataclass, replace

import numpy as np
import pandas as pd

from src.train import make_models

HIGH, MEDIUM = 0.20, 0.50   # 20% teratas = Tinggi, sampai 50% = Sedang, sisanya Rendah


@dataclass(frozen=True)
class Order:
    customer_state: str
    seller_state: str
    main_category: str
    total_price: float
    est_days: float
    distance_km: float
    total_freight: float
    total_weight_g: float
    total_volume_cm3: float
    typical_days: float      # waktu kirim biasa di rute ini (data latih)
    late_state_30: float     # kondisi 30 hari terakhir
    late_route_30: float
    dur_route_30: float
    late_seller_60: float    # riwayat penjual


def to_row(o: Order) -> dict:
    """Mengisi semua kolom yang diminta model. Pesanan dianggap satu barang, kartu kredit, hari Senin."""
    return {
        "est_days": o.est_days, "distance_km": o.distance_km, "same_state": int(o.customer_state == o.seller_state),
        "n_items": 1, "n_sellers": 1, "total_price": o.total_price, "total_freight": o.total_freight,
        "freight_ratio": o.total_freight / o.total_price, "total_weight_g": o.total_weight_g,
        "total_volume_cm3": o.total_volume_cm3, "max_installments": 1, "purchase_dow": 0,
        "customer_state": o.customer_state, "seller_state": o.seller_state, "main_category": o.main_category,
        "payment_type_main": "credit_card", "late_state_30": o.late_state_30, "late_route_30": o.late_route_30,
        "late_seller_60": o.late_seller_60, "dur_route_30": o.dur_route_30, "dur_seller_60": o.dur_route_30,
        "slack_recent": o.est_days - o.dur_route_30, "slack_seller": o.est_days - o.dur_route_30,
        "typical_days": o.typical_days, "est_slack": o.est_days - o.typical_days,
    }


def fit_model(train: pd.DataFrame):
    return make_models()["gradient_boosting"].fit(train.drop(columns="late"), train["late"])


def score(model, orders: list[Order]) -> np.ndarray:
    return model.predict_proba(pd.DataFrame([to_row(o) for o in orders]))[:, 1]


def risk_level(share_above: float) -> str:
    """share_above = porsi pesanan lain yang skornya lebih tinggi."""
    return "Tinggi" if share_above < HIGH else "Sedang" if share_above < MEDIUM else "Rendah"


def explain(model, o: Order, usual: Order) -> pd.DataFrame:
    """Beda skor kalau satu kelompok faktor diganti nilai biasa. Positif = faktor itu menaikkan risiko."""
    groups = {
        "Janji kirim": ["est_days"],
        "Kondisi rute 30 hari terakhir": ["late_state_30", "late_route_30", "dur_route_30"],
        "Riwayat penjual": ["late_seller_60"],
        "Barang dan harga": ["main_category", "total_price", "total_weight_g", "total_volume_cm3"],
    }
    variants = [replace(o, **{f: getattr(usual, f) for f in fields}) for fields in groups.values()]
    values = score(model, [o] + variants)
    return pd.DataFrame({"faktor": list(groups), "efek": values[0] - values[1:]})
