import pandas as pd
import streamlit as st

import core
from ui import header, include_grades, pct, scenario_label

inc = include_grades()
df = core.load_raw()
pipe, (best_name, best_variant) = core.best_pipeline(inc)
num_cols, cat_cols = core.feature_columns(inc)
required = num_cols + cat_cols

header("Prediksi Massal (CSV)", "Prediksi banyak siswa sekaligus dari file CSV")
st.caption(f"Model: **{best_name}** ({best_variant.lower()}) · skenario **{scenario_label(inc)}**")

with st.expander("Format file yang dibutuhkan", expanded=True):
    st.markdown(
        f"File CSV harus memuat **{len(required)} kolom** berikut (pemisah `;` atau `,` dikenali otomatis). "
        "Kolom `G3` boleh ada: bila ada, hasil prediksi akan dibandingkan dengan kelulusan sebenarnya.")
    st.code(", ".join(required), language=None)
    template = df[required].head(10)
    st.download_button("Unduh template CSV (10 baris contoh)",
                       template.to_csv(sep=";", index=False).encode("utf-8"),
                       "template_prediksi_siswa.csv", "text/csv")

up = st.file_uploader("Unggah file CSV", type=["csv"])
demo = st.checkbox("Coba dengan 30 siswa contoh dari dataset (disertai G3 untuk evaluasi)")

data = None
if up is not None:
    try:
        data = pd.read_csv(up, sep=None, engine="python")
    except Exception as err:
        st.error(f"File tidak dapat dibaca sebagai CSV: {err}")
        st.stop()
elif demo:
    data = df.sample(30, random_state=1).reset_index(drop=True)

if data is None:
    st.info("Unggah file CSV atau centang contoh di atas untuk memulai.")
    st.stop()

missing = [c for c in required if c not in data.columns]
if missing:
    st.error("Kolom berikut tidak ditemukan di file: " + ", ".join(missing))
    st.stop()

work = data.copy()
for c in num_cols:
    work[c] = pd.to_numeric(work[c], errors="coerce")
bad = work[required].isna().any(axis=1)
if bad.any():
    st.error(f"{int(bad.sum())} baris memiliki nilai kosong atau bukan angka pada kolom numerik. "
             "Perbaiki file lalu unggah ulang.")
    st.dataframe(data[bad].head(20))
    st.stop()

proba = pipe.predict_proba(work[required])[:, 1]
out = data.copy()
out["Peluang lulus"] = proba.round(4)
out["Prediksi"] = ["Lulus" if p >= 0.5 else "Tidak lulus" for p in proba]

c1, c2, c3 = st.columns(3)
c1.metric("Jumlah siswa", len(out), border=True)
c2.metric("Diprediksi lulus", int((proba >= 0.5).sum()), border=True)
c3.metric("Rata-rata peluang lulus", pct(proba.mean()), border=True)

if "G3" in data.columns and pd.to_numeric(data["G3"], errors="coerce").notna().all():
    actual = (pd.to_numeric(data["G3"]) >= core.PASS_MARK).astype(int)
    pred = (proba >= 0.5).astype(int)
    acc = float((actual == pred).mean())
    st.info(f"Dibandingkan dengan G3 sebenarnya: **{pct(acc)}** prediksi tepat "
            f"({int((actual == pred).sum())} dari {len(out)} siswa). Bila siswa contoh ini sempat "
            "dipakai melatih model, angkanya cenderung lebih optimis dari kinerja sebenarnya.")
    out["Aktual (G3 ≥ 10)"] = ["Lulus" if a else "Tidak lulus" for a in actual]

st.subheader("Hasil prediksi")
first = ["Prediksi", "Peluang lulus"]
st.dataframe(out[first + [c for c in out.columns if c not in first]], hide_index=True)
st.download_button("Unduh hasil prediksi (CSV)", out.to_csv(sep=";", index=False).encode("utf-8"),
                   "hasil_prediksi_siswa.csv", "text/csv", type="primary")
