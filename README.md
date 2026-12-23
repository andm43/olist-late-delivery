# Olist Late Delivery Prediction (PostgreSQL + Python)

This project predicts, at the moment a customer places an order, whether it will arrive after the promised date. I loaded the Olist e-commerce data into a PostgreSQL star schema, then trained and backtested models that rank orders by risk.

It continues my earlier analysis, [Olist E-Commerce Sales Analysis](https://github.com/andm43/olist-sales-analysis), which found that late orders average a review score of 2.57 against 4.29 for on-time orders.

Ringkasan dalam Bahasa Indonesia: [lihat bagian bawah](#ringkasan-bahasa-indonesia).

## Dashboard

An interactive Streamlit app (in Indonesian). It runs from the files in `app_data/`, so PostgreSQL is not needed.

| Page | What it does |
|---|---|
| Ringkasan (overview) | Late rate by month, state map, category and route, with filters |
| Prediksi pesanan (predict an order) | Scores one new order, shows its risk level, what drives the score, and how the risk changes with a longer promise |
| Daftar prioritas (priority list) | Orders ranked by risk, with filters and CSV download |
| Simulasi pengecekan (checking simulation) | Late orders caught for a given checking capacity, model against rule and random |
| Pantau model (model monitoring) | Warns when promised delivery days drift away from the training data |

```
pip install -r requirements.txt
streamlit run app.py
```

![Overview](reports/dashboard_overview.png)

![Predict an order](reports/dashboard_prediction.png)

![Model monitoring](reports/dashboard_model.png)

The prediction page trains the March-May 2018 model once at startup (a few seconds). To show the drivers, the app replaces one group of inputs with typical values and compares the scores. The data does not prove what caused a delay. State shapes: [svg-maps](https://github.com/VictorCazanave/svg-maps), CC BY 4.0, converted to GeoJSON.

## Key findings

- **The models beat the baselines in two of three test periods.** In March-May 2018, Gradient Boosting reached a PR-AUC of 0.327 against 0.119 for a random guess. Flagging the riskiest 20% of orders caught 50.8% of late orders, compared with about 20% for random flagging.
- **They lost to a simple rule in June-August 2018.** In June-August 2018 a one-line rule ("flag the orders with the shortest delivery estimate") scored 0.254 against 0.096 for Gradient Boosting. Olist shortened its estimates in mid-2018: the median estimate fell from about 22 days in 2017 to 13.4 days for orders placed in August 2018. A model trained on older estimates misread the new ones.
- **Recent route and seller history raised the score.** Adding what was known about the route and the seller in the last 30-60 days raised PR-AUC in all three periods (0.148 to 0.155, 0.272 to 0.327, 0.082 to 0.096) with the same algorithm.
- **The strongest feature is the gap between promise and usual delivery time.** The model calls it `est_slack`: the promised delivery time minus the typical delivery time on the same seller-to-customer route in past orders.

## Results

PR-AUC on each test period. Each model is trained on all orders placed before the period starts.

| Test period | Test orders | Late rate | Random guess | Rule: shortest estimate | Logistic Regression | Gradient Boosting |
|---|---:|---:|---:|---:|---:|---:|
| Oct-Dec 2017 | 17,279 | 10.1% | 0.099 | 0.096 | 0.140 | **0.155** |
| Mar-May 2018 | 20,550 | 11.7% | 0.119 | 0.115 | 0.243 | **0.327** |
| Jun-Aug 2018 | 18,603 | 5.5% | 0.052 | **0.254** | 0.114 | 0.096 |

Share of late orders caught when the top 20% riskiest orders are flagged:

| Test period | Rule | Logistic Regression | Gradient Boosting |
|---|---:|---:|---:|
| Oct-Dec 2017 | 15.0% | 30.7% | 32.9% |
| Mar-May 2018 | 12.9% | 45.0% | 50.8% |
| Jun-Aug 2018 | 62.8% | 40.5% | 37.3% |

All numbers come from `reports/metrics.json`, produced by `python -m src.train`.

![PR-AUC by test period](reports/pr_auc_by_period.png)

![Top features](reports/feature_importance.png)

## Where and when orders are late (SQL)

Queries are in `sql/03_analysis.sql`, run on the star schema. The overall late rate is 8.11%.

| Question | Answer |
|---|---|
| Which states are late most often? (min. 500 orders) | Maranhao (MA) 19.67%, Ceara (CE) 15.32%, Bahia (BA) 14.04%. Rio de Janeiro (RJ) is fourth at 13.47%, but with 12,350 orders it has far more late orders than the other three. |
| Are orders between states late more often? | Yes: 9.26% (61,780 orders) against 6.06% within the same state (34,690 orders). |
| Which month was worst? (min. 500 orders) | March 2018, 21.36%. November 2017 had the most orders (7,288) but a lower late rate of 14.31%, so order volume alone does not explain the delays. |

## What I would recommend

1. **Check the riskiest 20% of orders first.** In March-May 2018 that list held 50.8% of late orders, so the operations team could contact those sellers and customers early.
2. **Retrain whenever the estimate policy changes.** In June-August 2018 the model still expected the longer estimates it was trained on. The dashboard compares the median estimate with the training data and warns when they differ by more than 20%.
3. **Keep the simple rule as a fallback.** It caught 62.8% of late orders in June-August 2018, against 37.3% for Gradient Boosting.

## How it works

```
Olist CSV files
   -> staging schema (raw text, loaded by src/load_staging.py)
   -> dw schema: star schema (sql/01_star_schema.sql)
        fact_orders, fact_order_items
        dim_customer, dim_seller, dim_product, dim_date, dim_geo_zip
        view v_model_base: one row per delivered order
   -> src/features.py: features known when the order is placed
   -> src/recent.py: recent late rate and delivery time per route, state and seller
   -> src/train.py: backtest, metrics and charts in reports/
   -> src/predict.py: risk score per order, saved to dw.predictions
   -> src/export_app_data.py: small files for the dashboard
   -> app.py + src/scoring.py: Streamlit dashboard
```

**Preventing leakage.** Features use only information available when the order is placed. The delivery date, carrier dates, approval time and reviews of the order itself never enter the feature matrix. The recent-condition features use an older order only from the moment its outcome was known: when it arrived, or when its promised date passed. Unit tests check both.

**Features:** promised delivery days, distance between seller and customer (from zip code coordinates), same state or not, number of items and sellers, price, freight, freight-to-price ratio, weight, volume, product category, states, payment type, installments, day of week, typical route delivery time (learned from training data only) and `est_slack`.

**Evaluation:** only about 8% of orders are late, so accuracy would be misleading (always predicting "on time" is 92% accurate). I report PR-AUC, precision, recall and recall in the top 20%. Test sets are later in time than training sets, like a real deployment.

## Limitations

- The data covers a Brazilian marketplace from 2016-2018. Patterns may differ elsewhere.
- Geolocation is averaged per zip code prefix, so distance is approximate.
- Only delivered orders with a delivery date are modelled (96,470 orders).
- The recent-condition features were chosen after looking at results on these same test periods, so the gain may be slightly optimistic.
- I did not tune the models, so better settings may raise the scores.

## Run it yourself

1. Download the [Brazilian E-Commerce Public Dataset by Olist](https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce) (CC BY-NC-SA 4.0). The original CSV files are not included in this repository; `app_data/` holds a small derived extract under the same license.
2. Create a database `olist` in PostgreSQL. Copy `.env.example` to `.env` and fill in your password.
3. Install dependencies: `pip install -r requirements.txt`
4. Load the CSVs: `python -m src.load_staging path/to/csv/folder`
5. Build the star schema: run `sql/01_star_schema.sql`, then `sql/02_checks.sql` (expected: 96,470 rows in `dw.v_model_base`, 8.11% late). The analysis queries are in `sql/03_analysis.sql`.
6. Train and evaluate: `python -m src.train`
7. Save a risk score for every test order to `dw.predictions`: `python -m src.predict`. Example queries are in `sql/04_predictions.sql`.
8. Refresh the dashboard data: `python -m src.export_app_data`
9. Tests: `python -m pytest`

Tools: PostgreSQL 18, Python (pandas, SQLAlchemy, scikit-learn, matplotlib, Streamlit, Altair, pytest).

## Ringkasan Bahasa Indonesia

Proyek ini memprediksi pesanan Olist yang akan terlambat, memakai informasi yang sudah ada saat pesanan dibuat. Data disusun sebagai star schema di PostgreSQL, lalu model diuji dengan backtest tiga periode.

- Pada Maret-Mei 2018, Gradient Boosting mencapai PR-AUC 0,327 (tebakan acak 0,119). Menandai 20% pesanan paling berisiko menangkap 50,8% pesanan terlambat.
- Pada Juni-Agustus 2018, aturan sederhana "estimasi terpendek" menang (0,254 lawan 0,096), karena Olist memperpendek estimasi pengiriman (median sekitar 22 hari pada 2017 menjadi 13,4 hari pada Agustus 2018). Model perlu dilatih ulang saat kebijakan estimasi berubah.
- Fitur terpenting adalah `est_slack`: estimasi waktu kirim dikurangi waktu kirim biasa di rute yang sama.
- Menambahkan kondisi pengiriman 30-60 hari terakhir per rute dan penjual menaikkan hasil di ketiga periode, dengan algoritma yang sama.
- Analisis SQL: Maranhao paling sering terlambat (19,67%), pesanan antar negara bagian lebih sering terlambat (9,26% lawan 6,06%), dan bulan terparah adalah Maret 2018 (21,36%).
