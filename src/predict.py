"""Menyimpan prediksi per pesanan ke tabel dw.predictions.

Jalankan dari folder proyek:  python -m src.predict
Tiap pesanan diprediksi oleh model yang hanya dilatih dengan pesanan sebelum periodenya.
"""
import numpy as np
import pandas as pd

from src.db import get_engine
from src.train import TOP_SHARE, WINDOWS, make_models, period_label, time_split


def make_predictions(base: pd.DataFrame, model_name: str = "gradient_boosting") -> pd.DataFrame:
    parts = []
    for start, end in WINDOWS:
        X_train, X_test, y_train, y_test = time_split(base, start, end)
        model = make_models()[model_name].fit(X_train, y_train)
        part = pd.DataFrame({
            "order_id": X_test.index,
            "test_period": period_label(start, end),
            "risk_score": model.predict_proba(X_test)[:, 1].round(4),
            "actual_late": y_test.to_numpy().astype(bool),
        })
        part["risk_rank"] = part["risk_score"].rank(ascending=False, method="first").astype(int)
        part["flagged"] = part["risk_rank"] <= int(np.ceil(len(part) * TOP_SHARE))
        parts.append(part)
        print(f"{period_label(start, end)}: {len(part):,} pesanan diprediksi", flush=True)
    return pd.concat(parts, ignore_index=True)


if __name__ == "__main__":
    engine = get_engine()
    predictions = make_predictions(pd.read_sql("select * from dw.v_model_base order by order_id", engine))
    predictions.to_sql("predictions", engine, schema="dw", if_exists="replace", index=False, chunksize=5000)
    print(f"Tersimpan di dw.predictions: {len(predictions):,} baris")
