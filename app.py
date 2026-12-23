"""Dashboard keterlambatan pengiriman Olist. Jalankan: streamlit run app.py"""
import json
from dataclasses import replace
from pathlib import Path

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

from src.scoring import HIGH, MEDIUM, Order, explain, fit_model, risk_level, score

ROOT = Path(__file__).parent
DATA = ROOT / "app_data"
BLUE, ORANGE, GRAY, INK, MUTED, GRID = "#257de0", "#f47230", "#8a8f98", "#191919", "#666666", "#e8eaee"
PERIODS = {"Mar-May 2018": "Mar–Mei 2018", "Oct-Dec 2017": "Okt–Des 2017", "Jun-Aug 2018": "Jun–Agu 2018"}
MONTHS = ["Jan", "Feb", "Mar", "Apr", "Mei", "Jun", "Jul", "Agu", "Sep", "Okt", "Nov", "Des"]
STATES = {
    "AC": "Acre", "AL": "Alagoas", "AM": "Amazonas", "AP": "Amapá", "BA": "Bahia", "CE": "Ceará",
    "DF": "Distrito Federal", "ES": "Espírito Santo", "GO": "Goiás", "MA": "Maranhão", "MG": "Minas Gerais",
    "MS": "Mato Grosso do Sul", "MT": "Mato Grosso", "PA": "Pará", "PB": "Paraíba", "PE": "Pernambuco",
    "PI": "Piauí", "PR": "Paraná", "RJ": "Rio de Janeiro", "RN": "Rio Grande do Norte", "RO": "Rondônia",
    "RR": "Roraima", "RS": "Rio Grande do Sul", "SC": "Santa Catarina", "SE": "Sergipe", "SP": "São Paulo",
    "TO": "Tocantins",
}
MONTH_AXIS = alt.Axis(
    grid=False, tickCount="month", labelOverlap=True,
    labelExpr=f"{MONTHS}[month(datum.value)] + (month(datum.value) % 6 == 0 ? ' ' + year(datum.value) : '')")


# ---------- Bantuan ----------
def num(x) -> str:
    return f"{int(round(x)):,}".replace(",", ".")


def dec(x, digits=1) -> str:
    return f"{x:.{digits}f}".replace(".", ",")


def pct(x, digits=1) -> str:
    return dec(x, digits) + "%"


def min_label(x) -> str:
    """Persen bulat, tanpa menulis 100% atau 0% untuk nilai yang hanya hampir penuh atau hampir nol."""
    return ">99%" if x > 99 else "<1%" if x < 1 else f"{x:.0f}%"


def month_name(ym: str) -> str:
    year, month = ym.split("-")
    return f"{MONTHS[int(month) - 1]} {year}"


def state_name(code: str) -> str:
    return f"{STATES[code]} ({code})"


def category_name(value: str) -> str:
    return value.replace("_", " ")


def styled(chart, height: int):
    return (chart.properties(height=height, width="container")
            .configure(background="transparent").configure_view(strokeWidth=0)
            .configure_axis(labelColor=MUTED, titleColor=MUTED, gridColor=GRID, domainColor=GRID,
                            tickColor=GRID, labelFontSize=12, titleFontSize=12, titleFontWeight="normal")
            .configure_legend(labelColor=INK, labelFontSize=13, title=None, orient="top"))


def hbar(data: pd.DataFrame, name: str, value: str, label: str, tooltip: list, height: int):
    base = alt.Chart(data).encode(
        y=alt.Y(f"{name}:N", sort=data[name].tolist(), title=None, axis=alt.Axis(domain=False, ticks=False, labelLimit=190)),
        x=alt.X(f"{value}:Q", axis=None, scale=alt.Scale(domain=[0, float(data[value].max()) * 1.18 or 1])), tooltip=tooltip)
    return styled(base.mark_bar(color=BLUE, cornerRadiusEnd=4, size=18)
                  + base.mark_text(align="left", dx=6, color=INK, fontSize=12).encode(text=label), height)


@st.cache_data
def read(name: str) -> pd.DataFrame:
    return pd.read_csv(DATA / name)


@st.cache_data
def read_json(path: str) -> dict:
    return json.loads((ROOT / path).read_text(encoding="utf-8"))


@st.cache_resource(show_spinner="Melatih model (sekali saja, beberapa detik)...")
def trained_model():
    return fit_model(read("train.csv.gz"))


@st.cache_data
def capture_curve(period: str) -> pd.DataFrame:
    """Persen keterlambatan yang tertangkap untuk tiap persen pesanan yang dicek."""
    p = read("predictions.csv.gz").query("test_period == @period")
    late = p["actual_late"].to_numpy()
    model = np.cumsum(late[np.argsort(p["risk_rank"].to_numpy(), kind="stable")])
    rule = np.cumsum(late[np.argsort(p["est_days"].to_numpy(), kind="stable")])
    rows = []
    for share in range(0, 101):
        n = int(np.ceil(len(p) * share / 100))
        for name, total in [("Model", model), ("Aturan sederhana", rule)]:
            caught = int(total[n - 1]) if n else 0
            rows.append((share, name, n, caught, 100 * caught / late.sum()))
        rows.append((share, "Acak", n, late.sum() * share / 100, float(share)))
    return pd.DataFrame(rows, columns=["share", "cara", "dicek", "tertangkap", "persen"])


def late_table(data: pd.DataFrame, key: str, minimum: int) -> pd.DataFrame:
    t = data.groupby(key)["late"].agg(orders="size", late="sum").reset_index()
    t["late_pct"] = 100 * t["late"] / t["orders"]
    t["persen"], t["jumlah"], t["pesanan"] = t["late_pct"].map(lambda v: pct(v, 2)), t["late"].map(num), t["orders"].map(num)
    return t[t["orders"] >= minimum]


COUNT_TIPS = [alt.Tooltip("persen", title="Terlambat"), alt.Tooltip("jumlah", title="Jumlah terlambat"),
              alt.Tooltip("pesanan", title="Total pesanan")]


# ---------- Halaman 1: Ringkasan ----------
def trend_chart(t: pd.DataFrame, average: float):
    t = t.assign(date=pd.to_datetime(t["month"]), bulan=t["month"].map(month_name))
    y = alt.Y("late_pct:Q", title="Pesanan terlambat", axis=alt.Axis(labelExpr="datum.value + '%'", tickCount=5))
    hover = alt.selection_point(on="pointerover", nearest=True, fields=["date"], empty=False, clear="pointerout")
    base = alt.Chart(t).encode(x=alt.X("date:T", title=None, axis=MONTH_AXIS))
    v = t["late_pct"]
    peaks = t[(v >= v.shift(1, fill_value=0)) & (v >= v.shift(-1, fill_value=0))].nlargest(2, "late_pct")
    peak = alt.Chart(peaks).encode(x="date:T", y="late_pct:Q")
    rule = pd.DataFrame({"date": [t["date"].min()], "v": [average], "t": [f"Rata-rata {pct(average)}"]})
    return styled(alt.layer(
        alt.Chart(rule).mark_rule(color=GRAY, strokeDash=[5, 4]).encode(y="v:Q"),
        alt.Chart(rule).mark_text(align="left", dy=-9, color=MUTED, fontSize=12).encode(x="date:T", y="v:Q", text="t"),
        base.mark_line(color=BLUE, strokeWidth=2.5).encode(y=y),
        base.mark_point(opacity=0, size=600).encode(y=y, tooltip=[alt.Tooltip("bulan", title="Bulan")] + COUNT_TIPS).add_params(hover),
        base.mark_circle(color=BLUE, size=90, stroke="white", strokeWidth=2).encode(
            y=y, opacity=alt.condition(hover, alt.value(1), alt.value(0))),
        peak.mark_circle(color=BLUE, size=90, stroke="white", strokeWidth=2, opacity=1),
        peak.mark_text(dy=-14, color=INK, fontSize=13, fontWeight="bold").encode(text="persen"),
    ), 300)


def state_map(t: pd.DataFrame):
    values = t.set_index("customer_state")
    known, few = [], []
    for f in read_json("app_data/brazil_states.json")["features"]:
        code = f["properties"]["customer_state"]
        if code in values.index:
            row = values.loc[code]
            known.append({**f, "properties": {"nama": STATES[code], "late_pct": float(row["late_pct"]), "persen": row["persen"],
                                              "jumlah": row["jumlah"], "pesanan": row["pesanan"]}})
        else:
            few.append({**f, "properties": {"nama": STATES[code], "persen": "Pesanan terlalu sedikit"}})
    tips = [alt.Tooltip("properties.nama:N", title="Negara bagian"), alt.Tooltip("properties.persen:N", title="Terlambat")]
    layers = []
    if few:
        layers.append(alt.Chart(alt.Data(values=few)).mark_geoshape(stroke="white", strokeWidth=1, fill="#dfe3e9").encode(tooltip=tips))
    if known:
        layers.append(alt.Chart(alt.Data(values=known)).mark_geoshape(stroke="white", strokeWidth=1).encode(
            color=alt.Color("properties.late_pct:Q", scale=alt.Scale(range=["#dcebfb", "#0d3f7a"]),
                            legend=alt.Legend(orient="bottom", gradientLength=200, tickCount=4, labelExpr="datum.value + '%'")),
            tooltip=tips + [alt.Tooltip("properties.jumlah:N", title="Jumlah terlambat"), alt.Tooltip("properties.pesanan:N", title="Total pesanan")]))
    return styled(alt.layer(*layers).project(type="identity"), 408)


def page_overview():
    orders = read("orders.csv.gz")
    st.title("Pesanan mana yang akan terlambat?")
    st.markdown(f"Dari {num(len(orders))} pesanan Olist di Brasil, {num(orders['late'].sum())} tiba lewat dari tanggal yang dijanjikan. "
                "Untuk menilai satu pesanan, buka **Prediksi pesanan**.")
    months = sorted(orders["month"].unique())
    f1, f2, f3 = st.columns([2, 1, 1])
    start, end = f1.select_slider("Bulan pesanan", months, value=(months[0], months[-1]), format_func=month_name)
    chosen_states = f2.multiselect("Negara bagian pembeli", sorted(orders["customer_state"].unique()), format_func=state_name, placeholder="Semua")
    chosen_cats = f3.multiselect("Kategori produk", sorted(orders["main_category"].unique()), format_func=category_name, placeholder="Semua")
    d = orders[orders["month"].between(start, end)]
    if chosen_states:
        d = d[d["customer_state"].isin(chosen_states)]
    if chosen_cats:
        d = d[d["main_category"].isin(chosen_cats)]
    filtered = len(d) < len(orders)
    if len(d) < 50:
        st.info("Filter ini hanya menyisakan kurang dari 50 pesanan. Pilih rentang yang lebih lebar.")
        return
    minimum = 50 if filtered else 500
    average, overall = 100 * d["late"].mean(), 100 * orders["late"].mean()

    k = st.columns(4)
    k[0].metric(":material/package_2: Pesanan", num(len(d)), border=True)
    k[1].metric(":material/schedule: Terlambat", pct(average), border=True,
                delta=f"{dec(average - overall)} poin dari semua pesanan" if filtered else None, delta_color="inverse",
                help=f"{num(d['late'].sum())} pesanan tiba setelah tanggal yang dijanjikan.")
    k[2].metric(":material/event_available: Janji kirim", f"{dec(d['est_days'].median())} hari", border=True, help="Median hari dari pesanan dibuat sampai tanggal yang dijanjikan.")
    k[3].metric(":material/local_shipping: Lama kirim", f"{dec(d['days'].median())} hari", border=True, help="Median hari dari pesanan dibuat sampai barang diterima.")

    trend = late_table(d, "month", minimum)
    with st.container(border=True, key="card_1"):
        st.subheader("Keterlambatan per bulan" if filtered else "Keterlambatan naik di November 2017 dan Februari–Maret 2018")
        if len(trend) < 2:
            st.info("Pilih minimal dua bulan untuk melihat tren.")
        else:
            st.altair_chart(trend_chart(trend, average))
        if not filtered:
            st.caption("Pesanan paling ramai di November 2017, sedangkan persen terlambat tertinggi ada di Maret 2018.")

    by_state = late_table(d, "customer_state", minimum)
    left, right = st.columns(2)
    with left.container(border=True, key="card_2"):
        st.subheader("Peta keterlambatan" if filtered else "Timur laut Brasil paling sering terlambat")
        st.altair_chart(state_map(by_state))
        st.caption(f"Abu-abu: kurang dari {minimum} pesanan. Peta: [svg-maps](https://github.com/VictorCazanave/svg-maps), CC BY 4.0.")
    with right.container(border=True, key="card_3"):
        title = st.empty()
        group = st.segmented_control("Kelompokkan", ["Negara bagian", "Kategori produk"], default="Negara bagian") or "Negara bagian"
        view = st.radio("Urutkan menurut", ["Persen terlambat", "Jumlah terlambat"], horizontal=True)
        title.subheader("Yang paling sering terlambat" if view == "Persen terlambat" else "Yang paling banyak terlambat")
        t = by_state if group == "Negara bagian" else late_table(d, "main_category", minimum)
        t = t.assign(nama=t.iloc[:, 0].map(STATES.get if group == "Negara bagian" else category_name))
        field, label = ("late_pct", "persen") if view == "Persen terlambat" else ("late", "jumlah")
        t = t.nlargest(8, field)
        if t.empty:
            st.info("Pesanan di tiap kelompok terlalu sedikit.")
        else:
            st.altair_chart(hbar(t, "nama", field, label, [alt.Tooltip("nama", title=group)] + COUNT_TIPS, 288))

    route = late_table(d.assign(rute=np.where(d["customer_state"] == d["seller_state"], "same", "different")), "rute", 1).set_index("rute")
    if len(route) == 2:
        with st.container(border=True, key="card_4"):
            st.subheader("Pesanan antar negara bagian lebih sering terlambat" if not filtered else "Pesanan antar negara bagian")
            a, b = st.columns(2)
            a.metric("Pembeli dan penjual beda negara bagian", route.loc["different", "persen"])
            b.metric("Satu negara bagian", route.loc["same", "persen"])


# ---------- Halaman 2: Prediksi pesanan ----------
def page_predict():
    st.title("Prediksi satu pesanan")
    st.markdown("Isi data pesanan untuk melihat risiko terlambatnya.")
    routes, cats, cond = read("route_info.csv"), read("category_info.csv"), read("conditions.csv.gz")
    form, result = st.columns([2, 3], gap="large")
    with form.container(border=True, key="card_5"):
        week = st.selectbox("Minggu pesanan", sorted(cond["week"].unique()), index=1,
                            format_func=lambda w: f"{int(w[8:])} {month_name(w[:7])}",
                            help="Dipakai untuk mengambil kondisi rute 30 hari sebelumnya. Model dilatih dengan pesanan sebelum Maret 2018.")
        customers = sorted(routes["customer_state"].unique())
        customer = st.selectbox("Negara bagian pembeli", customers, index=customers.index("RJ"), format_func=state_name)
        options = routes[routes["customer_state"] == customer].sort_values("orders", ascending=False)["seller_state"].tolist()
        seller = st.selectbox("Negara bagian penjual", options, format_func=state_name, help="Hanya rute dengan minimal 30 pesanan.")
        names = sorted(cats["main_category"])
        category = st.selectbox("Kategori produk", names, index=names.index("bed_bath_table"), format_func=category_name)
        price = st.number_input("Harga (BRL)", 5.0, 5000.0, 100.0, step=10.0)
        days = st.slider("Janji kirim (hari)", 5, 45, 20)
        seller_late = st.slider("Pesanan penjual yang terlambat, 60 hari terakhir", 0, 50, 5, format="%d%%")

    r = routes.set_index(["customer_state", "seller_state"]).loc[(customer, seller)]
    c = cats.set_index("main_category").loc[category]
    now = cond.set_index(["week", "customer_state", "seller_state"]).loc[(week, customer, seller)]
    train = read("train.csv.gz")
    order = Order(customer, seller, category, price, float(days), r["distance_km"], r["total_freight"],
                  c["total_weight_g"], c["total_volume_cm3"], r["typical_days"],
                  now["late_state_30"], now["late_route_30"], now["dur_route_30"], seller_late / 100)
    usual = replace(order, main_category="bed_bath_table", total_price=train["total_price"].median(), est_days=r["est_days"],
                    total_weight_g=train["total_weight_g"].median(), total_volume_cm3=train["total_volume_cm3"].median(),
                    late_state_30=train["late_state_30"].median(), late_route_30=train["late_route_30"].median(),
                    dur_route_30=r["typical_days"], late_seller_60=train["late_seller_60"].median())
    model = trained_model()
    past = read("predictions.csv.gz").query("test_period == 'Mar-May 2018'").sort_values("risk_score")
    scores, late = past["risk_score"].to_numpy(), past["actual_late"].to_numpy()
    value = float(score(model, [order])[0])
    position = int(np.searchsorted(scores, value))
    level = risk_level(1 - position / len(scores))
    near = late[max(0, min(position, len(late)) - 500): position + 500]

    with result:
        with st.container(border=True, key="card_6"):
            box = {"Tinggi": st.error, "Sedang": st.warning, "Rendah": st.success}[level]
            action = {"Tinggi": "Hubungi penjual dan kabari pembeli.",
                      "Sedang": "Pantau sampai barang diserahkan ke kurir.", "Rendah": "Proses seperti biasa."}[level]
            icon = {"Tinggi": "error", "Sedang": "visibility", "Rendah": "check_circle"}[level]
            box(f"**Risiko {level.lower()}.** {action}", icon=f":material/{icon}:")
            a, b = st.columns(2)
            a.metric("Lebih berisiko dari", min_label(100 * position / len(scores)), help="Dibanding semua pesanan Mar–Mei 2018.")
            b.metric("Skor serupa yang terlambat", pct(100 * near.mean(), 0),
                     help=f"Berapa persen yang terlambat dari sekitar 1.000 pesanan Mar–Mei 2018 dengan skor terdekat. Rata-rata semua pesanan {pct(100 * late.mean())}.")
            st.caption(f"Rute ini biasanya {dec(r['typical_days'])} hari. Dalam 30 hari terakhir rata-ratanya {dec(now['dur_route_30'])} hari "
                       f"dan {pct(100 * now['late_route_30'])} terlambat.")
        with st.container(border=True, key="card_7"):
            st.subheader("Faktor yang memengaruhi skor")
            e = explain(model, order, usual)
            e["arah"] = np.where(e["efek"] >= 0, "Menaikkan risiko", "Menurunkan risiko")
            e["poin"] = 100 * e["efek"]
            e["label"] = e["poin"].map(lambda v: ("+" if v > 0 else "") + dec(v))
            limit = max(10.0, float(e["poin"].abs().max())) * 1.3
            base = alt.Chart(e).encode(
                y=alt.Y("faktor:N", sort=e.sort_values("efek", ascending=False)["faktor"].tolist(), title=None,
                        axis=alt.Axis(domain=False, ticks=False, labelLimit=220)),
                x=alt.X("poin:Q", axis=None, scale=alt.Scale(domain=[-limit if e["poin"].min() < -0.05 else 0, limit])))
            bars = base.mark_bar(size=20, cornerRadius=3).encode(color=alt.Color(
                "arah:N", scale=alt.Scale(domain=["Menaikkan risiko", "Menurunkan risiko"], range=[ORANGE, BLUE]), legend=None))
            st.altair_chart(styled(
                bars + base.transform_filter("datum.poin >= 0").mark_text(align="left", dx=6, color=INK, fontSize=12).encode(text="label")
                + base.transform_filter("datum.poin < 0").mark_text(align="right", dx=-6, color=INK, fontSize=12).encode(text="label"), 190))
            st.caption("Oranye menaikkan risiko, biru menurunkan. Angka menunjukkan selisih skor (0–100) kalau faktor itu diganti nilai yang umum. Data ini belum membuktikan penyebabnya.")
        with st.container(border=True, key="card_8"):
            st.subheader("Risiko untuk janji kirim lain")
            grid = np.arange(5, 46)
            s = score(model, [replace(order, est_days=float(g)) for g in grid])
            above = 100 * np.searchsorted(scores, s) / len(scores)
            w = pd.DataFrame({"hari": grid, "posisi": above, "t": [min_label(v) for v in above]})
            limit_line = pd.DataFrame({"y": [100 * (1 - HIGH)], "x": [45], "t": ["Batas risiko tinggi"]})
            ex = alt.X("hari:Q", title="Janji kirim (hari)", scale=alt.Scale(domain=[5, 45], nice=False, zero=False), axis=alt.Axis(grid=False))
            ey = alt.Y("posisi:Q", title="Lebih berisiko dari", scale=alt.Scale(domain=[0, 100]), axis=alt.Axis(labelExpr="datum.value + '%'", tickCount=5))
            line = alt.Chart(w).encode(x=ex, y=ey)
            st.altair_chart(styled(
                alt.Chart(limit_line).mark_rule(color=ORANGE, strokeDash=[5, 4]).encode(y="y:Q")
                + alt.Chart(limit_line).mark_text(align="right", dy=-8, color=MUTED, fontSize=12).encode(x="x:Q", y="y:Q", text="t")
                + line.mark_line(color=BLUE, strokeWidth=2.5)
                + line.mark_point(size=200, opacity=0).encode(tooltip=[alt.Tooltip("hari", title="Janji (hari)"), alt.Tooltip("t", title="Lebih berisiko dari")])
                + alt.Chart(w[w["hari"] == days]).mark_circle(color=BLUE, size=120, stroke="white", strokeWidth=2, opacity=1).encode(x=ex, y=ey), 230))
            high = grid[above > 100 * (1 - HIGH)]
            if level == "Tinggi" and high.max() < 45:
                st.markdown(f"Dengan janji **{high.max() + 1} hari**, risikonya turun ke tingkat sedang atau rendah.")
            elif level == "Tinggi":
                st.markdown("Risikonya masih tinggi sampai janji 45 hari.")
    st.caption("Berat dan ukuran memakai median kategori. Ongkir dan jarak memakai median rute. Pembayaran: kartu kredit, satu kali.")


# ---------- Halaman 3: Daftar prioritas ----------
def page_orders():
    st.title("Daftar prioritas")
    st.markdown("Pesanan diurutkan dari skor risiko tertinggi.")
    p = read("predictions.csv.gz")
    f = st.columns(4)
    period = f[0].selectbox("Periode uji", list(PERIODS), format_func=PERIODS.get)
    p = p[p["test_period"] == period]
    p = p.assign(level=[risk_level(v) for v in (p["risk_rank"] - 1) / len(p)])
    levels = f[1].multiselect("Tingkat risiko", ["Tinggi", "Sedang", "Rendah"], default=["Tinggi"], placeholder="Semua")
    chosen_states = f[2].multiselect("Negara bagian pembeli", sorted(p["customer_state"].unique()), format_func=state_name, placeholder="Semua")
    chosen_cats = f[3].multiselect("Kategori produk", sorted(p["main_category"].unique()), format_func=category_name, placeholder="Semua")

    average = 100 * p["actual_late"].mean()
    if levels:
        p = p[p["level"].isin(levels)]
    if chosen_states:
        p = p[p["customer_state"].isin(chosen_states)]
    if chosen_cats:
        p = p[p["main_category"].isin(chosen_cats)]
    if p.empty:
        st.info("Tidak ada pesanan yang cocok dengan filter ini.")
        return
    p = p.sort_values("risk_rank")
    k = st.columns(3)
    k[0].metric("Pesanan dalam daftar", num(len(p)), border=True)
    k[1].metric("Terlambat", num(p["actual_late"].sum()), border=True)
    k[2].metric("Persen terlambat", pct(100 * p["actual_late"].mean()), border=True,
                help=f"Rata-rata semua pesanan di periode ini {pct(average)}.")
    table = pd.DataFrame({
        "Peringkat": p["risk_rank"], "Tingkat": p["level"], "Skor risiko": p["risk_score"],
        "Hasil": np.where(p["actual_late"], "Terlambat", "Tepat waktu"), "Tanggal pesan": p["purchase_date"],
        "Janji kirim (hari)": p["est_days"].round(0).astype(int), "Pembeli": p["customer_state"], "Penjual": p["seller_state"],
        "Kategori": p["main_category"].map(category_name), "Harga (BRL)": p["total_price"], "ID pesanan": p["order_id"]})
    st.dataframe(table.head(500), hide_index=True, height=470, column_config={
        "Skor risiko": st.column_config.ProgressColumn(min_value=0, max_value=1, format="%.2f",
                                                       help="Skor untuk mengurutkan pesanan. Skor 0,80 tidak sama dengan peluang 80%."),
        "Harga (BRL)": st.column_config.NumberColumn(format="%.2f")})
    left, right = st.columns([3, 1])
    left.caption(f"Tinggi: {HIGH:.0%} skor teratas. Sedang: {HIGH:.0%} sampai {MEDIUM:.0%}. Tabel memuat 500 baris pertama, file CSV memuat semua baris.")
    right.download_button("Unduh CSV", table.to_csv(index=False).encode("utf-8-sig"), "daftar_prioritas.csv", "text/csv",
                          icon=":material/download:")


# ---------- Halaman 4: Simulasi ----------
def page_simulation():
    st.title("Simulasi pengecekan")
    st.markdown("Pilih berapa persen pesanan yang sanggup dicek tim, lalu lihat berapa keterlambatan yang tertangkap.")
    c1, c2 = st.columns(2)
    period = c1.radio("Periode uji", list(PERIODS), format_func=PERIODS.get, horizontal=True)
    share = c2.slider("Pesanan yang sanggup dicek", 5, 50, 20, step=5, format="%d%%")
    curve = capture_curve(period)
    now = curve[curve["share"] == share].set_index("cara")
    model, rule = now.loc["Model"], now.loc["Aturan sederhana"]
    k = st.columns(4)
    k[0].metric("Pesanan dicek", num(model["dicek"]), border=True)
    k[1].metric("Keterlambatan tertangkap", num(model["tertangkap"]), border=True)
    k[2].metric("Dari semua keterlambatan", pct(model["persen"]), border=True)
    k[3].metric("Dibanding cek acak", dec(model["persen"] / share) + "×", border=True)
    if rule["persen"] > model["persen"]:
        st.warning(f"Di periode ini aturan sederhana (cek pesanan dengan janji kirim terpendek) menangkap lebih banyak: "
                   f"{pct(rule['persen'])} dibanding {pct(model['persen'])}. Olist memperpendek janji pengiriman pada pertengahan "
                   "2018, sedangkan model dilatih dengan janji yang lebih panjang.", icon=":material/warning:")
    with st.container(border=True, key="card_9"):
        st.subheader("Keterlambatan yang tertangkap menurut jumlah pengecekan")
        curve = curve.assign(p=curve["persen"].map(pct), s=curve["share"].map(lambda v: f"{v}%"))
        order = ["Model", "Aturan sederhana", "Acak"]
        color = alt.Color("cara:N", sort=order, scale=alt.Scale(domain=order, range=[BLUE, ORANGE, GRAY]))
        ex = alt.X("share:Q", title="Pesanan yang dicek", axis=alt.Axis(labelExpr="datum.value + '%'", grid=False))
        ey = alt.Y("persen:Q", title="Keterlambatan tertangkap", axis=alt.Axis(labelExpr="datum.value + '%'", tickCount=5))
        lines = alt.Chart(curve).encode(x=ex, y=ey, color=color)
        point = alt.Chart(curve[curve["share"] == share]).encode(x=ex, y=ey, color=color)
        st.altair_chart(styled(
            alt.Chart(pd.DataFrame({"share": [share]})).mark_rule(color=GRAY, strokeDash=[4, 4]).encode(x="share:Q")
            + lines.transform_filter("datum.cara != 'Acak'").mark_line(strokeWidth=2.5)
            + lines.transform_filter("datum.cara == 'Acak'").mark_line(strokeWidth=2, strokeDash=[6, 4])
            + lines.mark_point(size=250, opacity=0).encode(tooltip=[
                alt.Tooltip("cara", title="Cara"), alt.Tooltip("s", title="Dicek"), alt.Tooltip("p", title="Tertangkap")])
            + point.mark_circle(size=110, stroke="white", strokeWidth=2, opacity=1), 360))


# ---------- Halaman 5: Pantau model ----------
def page_model():
    st.title("Pantau model")
    orders = read("orders.csv.gz")
    m = orders.groupby("month").agg(orders=("late", "size"), janji=("est_days", "median"), nyata=("days", "median")).reset_index()
    m = m[m["orders"] >= 500]
    learned = float(read("train.csv.gz")["est_days"].median())
    last = m.iloc[-1]
    change = 100 * (last["janji"] / learned - 1)
    if abs(change) > 20:
        st.warning(f"**Model perlu dilatih ulang.** Janji kirim di {month_name(last['month'])} tinggal {dec(last['janji'])} hari, "
                   f"{pct(abs(change), 0)} lebih {'pendek' if change < 0 else 'panjang'} dari data latihnya ({dec(learned)} hari).",
                   icon=":material/warning:")
    with st.container(border=True, key="card_10"):
        st.subheader("Janji kirim turun dari 27,3 ke 13,4 hari antara Juni dan Agustus 2018")
        long = m.melt("month", ["janji", "nyata"], "garis", "hari")
        long["garis"] = long["garis"].map({"janji": "Janji kirim", "nyata": "Lama kirim"})
        long["date"], long["bulan"], long["t"] = pd.to_datetime(long["month"]), long["month"].map(month_name), long["hari"].map(lambda v: f"{dec(v)} hari")
        base = alt.Chart(long).encode(
            x=alt.X("date:T", title=None, axis=MONTH_AXIS), y=alt.Y("hari:Q", title="Median (hari)", axis=alt.Axis(tickCount=5)),
            color=alt.Color("garis:N", scale=alt.Scale(domain=["Janji kirim", "Lama kirim"], range=[BLUE, ORANGE])))
        st.altair_chart(styled(base.mark_line(strokeWidth=2.5) + base.mark_point(size=250, opacity=0).encode(
            tooltip=[alt.Tooltip("bulan", title="Bulan"), alt.Tooltip("garis", title="Garis"), alt.Tooltip("t", title="Nilai")]), 280))

    names = {"baseline_always_on_time": "Tebakan acak", "baseline_short_estimate": "Aturan sederhana",
             "logistic_regression": "Logistic Regression", "gradient_boosting": "Gradient Boosting"}
    starts = {"2017-10-01": "Okt–Des 2017", "2018-03-01": "Mar–Mei 2018", "2018-06-01": "Jun–Agu 2018"}
    scores = pd.DataFrame([{"periode": starts[w["test_start"]], "model": names[r["model"]], "nilai": r["pr_auc"]}
                           for w in read_json("reports/metrics.json")["windows"] for r in w["results"]])
    scores["label"] = scores["nilai"].map(lambda v: dec(v, 3))
    with st.container(border=True, key="card_11"):
        st.subheader("Gradient Boosting menang di dua dari tiga periode uji")
        order = list(names.values())
        spots = list(starts.values())
        scores["x"] = scores["periode"].map(spots.index) * 5 + scores["model"].map(order.index)
        scores["x1"], scores["x2"] = scores["x"] - 0.43, scores["x"] + 0.43
        axis = alt.Axis(values=[1.5, 6.5, 11.5], labelExpr=f"{spots}[floor(datum.value / 5)]", grid=False, ticks=False, domain=False, title=None)
        y = alt.Y("nilai:Q", title="PR-AUC (makin tinggi makin baik)", axis=alt.Axis(tickCount=4, labelExpr="replace(format(datum.value, '.1f'), '.', ',')"))
        bars = alt.Chart(scores).mark_bar(cornerRadiusTopLeft=4, cornerRadiusTopRight=4).encode(
            x=alt.X("x1:Q", axis=axis, scale=alt.Scale(domain=[-1, 14], nice=False)), x2="x2", y=y, y2=alt.datum(0),
            color=alt.Color("model:N", sort=order, scale=alt.Scale(domain=order, range=["#c3c7ce", ORANGE, "#8fbdf0", BLUE])),
            tooltip=[alt.Tooltip("model", title="Cara"), alt.Tooltip("periode", title="Periode"), alt.Tooltip("label", title="PR-AUC")])
        labels = alt.Chart(scores).mark_text(dy=-8, color=INK, fontSize=12).encode(x="x:Q", y="nilai:Q", text="label")
        st.altair_chart(styled(bars + labels, 320))
    left, right = st.columns(2)
    left.markdown("""
**Cara kerja**

1. Data pesanan disimpan di PostgreSQL dengan star schema.
2. Model dilatih dengan pesanan lama, lalu diuji pada periode setelahnya.
3. Model hanya membaca data yang ada saat pesanan dibuat.
4. Hanya 8,1% pesanan terlambat, jadi hasil diukur dengan PR-AUC.
""")
    right.markdown("""
**Batasan**

- Data hanya mencakup Brasil, 2016–2018.
- Data cuaca, kurir, dan stok tidak tersedia.
- Skor 0,80 tidak sama dengan peluang 80%.
- Pesanan baru tidak masuk otomatis.
""")


# ---------- Navigasi ----------
st.set_page_config(page_title="Keterlambatan Pengiriman Olist", page_icon=str(ROOT / "assets" / "icon.svg"), layout="wide")
st.logo(str(ROOT / "assets" / "logo.svg"), size="large", icon_image=str(ROOT / "assets" / "icon.svg"))
st.html("""<style>
[data-testid="stMetric"], [class*="st-key-card_"] {background: #fff;}
[class*="st-key-card_"] [data-testid="stMetric"] {background: none;}
[data-testid="stMainBlockContainer"] {padding-top: 3.5rem;}
[data-testid="stMainBlockContainer"] h1 {font-size: 2.2rem;}
[data-testid="stMainBlockContainer"] h3 {font-size: 1.3rem;}
</style>""")
page = st.navigation([
    st.Page(page_overview, title="Ringkasan", icon=":material/dashboard:", default=True),
    st.Page(page_predict, title="Prediksi pesanan", icon=":material/troubleshoot:", url_path="prediksi"),
    st.Page(page_orders, title="Daftar prioritas", icon=":material/format_list_numbered:", url_path="prioritas"),
    st.Page(page_simulation, title="Simulasi pengecekan", icon=":material/tune:", url_path="simulasi"),
    st.Page(page_model, title="Pantau model", icon=":material/monitoring:", url_path="model"),
])
with st.sidebar:
    st.caption("Data: [Brazilian E-Commerce by Olist](https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce), CC BY-NC-SA 4.0. "
               "Kode: [GitHub](https://github.com/andm43/olist-late-delivery).")
page.run()
