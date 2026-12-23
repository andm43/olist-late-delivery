"""Menyimpan data ringkas untuk aplikasi Streamlit, supaya app.py jalan tanpa PostgreSQL.

Jalankan setelah `python -m src.predict`:  python -m src.export_app_data
Hasil di folder app_data/:
- orders.csv.gz       semua pesanan (tanpa ID), untuk halaman Ringkasan dan Pantau model
- predictions.csv.gz  skor per pesanan uji, untuk Daftar prioritas dan Simulasi
- train.csv.gz        data latih (pesanan sebelum Maret 2018), untuk halaman Prediksi pesanan
- route_info.csv, category_info.csv, conditions.csv.gz  nilai umum untuk mengisi form prediksi
brazil_states.json (bentuk peta) tidak dibuat di sini.
"""
from pathlib import Path

import pandas as pd

from src.db import ROOT, get_engine
from src.features import build_features
from src.recent import recent_features
from src.train import time_split

APP_DATA = ROOT / "app_data"
START, END = "2018-03-01", "2018-06-01"   # periode yang dipakai form prediksi
MIN_ROUTE, MIN_CATEGORY = 30, 100


def weekly_conditions(base: pd.DataFrame, routes: pd.DataFrame) -> pd.DataFrame:
    """Kondisi tiap rute per hari Senin, untuk penjual tanpa riwayat.

    Pesanan bayangan ditambahkan dengan tanggal selesai jauh di masa depan, jadi tidak ikut terhitung.
    """
    weeks = pd.date_range(START, END, freq="W-MON", inclusive="left")
    fake = routes[["customer_state", "seller_state"]].merge(pd.DataFrame({"purchase_ts": weeks}), how="cross")
    fake["order_id"] = [f"bayangan-{i}" for i in range(len(fake))]
    fake["main_seller_id"] = fake["order_id"]
    fake["delivered_ts"] = fake["estimated_ts"] = pd.Timestamp("2030-01-01")
    columns = ["order_id", "purchase_ts", "delivered_ts", "estimated_ts", "customer_state", "seller_state", "main_seller_id"]
    real = base[columns].copy()
    for col in ["purchase_ts", "delivered_ts", "estimated_ts"]:
        real[col] = pd.to_datetime(real[col])
    recent = recent_features(pd.concat([real, fake[columns]], ignore_index=True)).loc[fake["order_id"]].reset_index(drop=True)
    out = fake[["purchase_ts", "customer_state", "seller_state"]].rename(columns={"purchase_ts": "week"})
    out["week"] = out["week"].dt.date
    # late_seller_60 untuk penjual baru = rata-rata semua pesanan 30 hari terakhir
    keep = ["late_state_30", "late_route_30", "dur_route_30", "late_seller_60"]
    return out.join(recent[keep].rename(columns={"late_seller_60": "late_all_30"}).round(5))


def export(base: pd.DataFrame, predictions: pd.DataFrame, folder: Path = APP_DATA) -> None:
    folder.mkdir(exist_ok=True)
    X_train, _, y_train, _ = time_split(base, START, END)
    X_train.round(4).assign(late=y_train).to_csv(folder / "train.csv.gz", index=False)

    route = X_train.groupby(["customer_state", "seller_state"]).agg(
        orders=("est_days", "size"), distance_km=("distance_km", "median"), total_freight=("total_freight", "median"),
        typical_days=("typical_days", "first"), est_days=("est_days", "median")).round(3).reset_index()
    route = route[route["orders"] >= MIN_ROUTE]
    route.to_csv(folder / "route_info.csv", index=False)
    category = X_train.groupby("main_category").agg(
        orders=("est_days", "size"), total_price=("total_price", "median"),
        total_weight_g=("total_weight_g", "median"), total_volume_cm3=("total_volume_cm3", "median")).round(2).reset_index()
    category[category["orders"] >= MIN_CATEGORY].to_csv(folder / "category_info.csv", index=False)
    weekly_conditions(base, route).to_csv(folder / "conditions.csv.gz", index=False)

    X, y = build_features(base)
    b = base.set_index("order_id")
    purchase = pd.to_datetime(b["purchase_ts"])
    orders = X[["customer_state", "seller_state", "main_category"]].assign(
        month=purchase.dt.strftime("%Y-%m"), est_days=X["est_days"].round(1),
        days=((pd.to_datetime(b["delivered_ts"]) - purchase).dt.total_seconds() / 86400).round(1), late=y)
    orders.sort_values(["month", "customer_state"]).to_csv(folder / "orders.csv.gz", index=False)

    detail = X[["customer_state", "seller_state", "main_category", "total_price"]].assign(
        purchase_date=purchase.dt.date, est_days=X["est_days"].round(4))
    out = predictions.merge(detail, left_on="order_id", right_index=True).sort_values(["test_period", "risk_rank"])
    out.to_csv(folder / "predictions.csv.gz", index=False)
    print(f"Tersimpan di {folder}: {len(orders):,} pesanan, {len(out):,} prediksi")


if __name__ == "__main__":
    engine = get_engine()
    export(pd.read_sql("select * from dw.v_model_base order by order_id", engine),
           pd.read_sql("select * from dw.predictions", engine))
