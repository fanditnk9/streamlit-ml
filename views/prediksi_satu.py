import pandas as pd
import streamlit as st

import core
from ui import header, include_grades, pct, scenario_label

inc = include_grades()
df = core.load_raw()
pipe, (best_name, best_variant) = core.best_pipeline(inc)
res_best = core.run_experiments(inc)["results"].iloc[0]
num_cols, cat_cols = core.feature_columns(inc)
all_cols = num_cols + cat_cols

header("Prediksi Satu Siswa", "Masukkan data siswa, lalu lihat peluang kelulusannya")
st.caption(f"Model: **{best_name}** ({best_variant.lower()}) · skenario **{scenario_label(inc)}** · "
           f"ROC-AUC uji {res_best['ROC-AUC']:.3f}".replace(".", ",", 1))
if res_best["ROC-AUC"] < 0.7:
    st.warning("ROC-AUC model pada skenario ini rendah, sehingga prediksi kurang andal. "
               "Aktifkan G1 dan G2 di sidebar untuk model yang lebih akurat.")

MAIN = ["sex", "age", "studytime", "failures", "absences", "higher"] + (["G1", "G2"] if inc else [])
TIPS = {"studytime": "1 = <2 jam, 2 = 2–5, 3 = 5–10, 4 = >10 jam per minggu",
        "failures": "Jumlah kegagalan kelas sebelumnya", "G1": "Nilai periode 1 (0–20)",
        "G2": "Nilai periode 2 (0–20)", "higher": "Ingin melanjutkan ke pendidikan tinggi"}


def widget(col: str, container):
    tip = TIPS.get(col)
    if col in cat_cols:
        opts = sorted(df[col].unique())
        return container.selectbox(col, opts, index=opts.index(df[col].mode()[0]), help=tip)
    lo, hi = int(df[col].min()), int(df[col].max())
    if col in core.GRADES:
        return container.slider(col, 0, 20, int(df[col].median()), help=tip)
    return container.number_input(col, lo, hi, int(df[col].median()), help=tip)


with st.form("form_siswa"):
    st.subheader("Data utama")
    cols = st.columns(3)
    values = {c: widget(c, cols[i % 3]) for i, c in enumerate(MAIN)}
    with st.expander("Data lanjutan (opsional, bawaan = nilai tengah dataset)"):
        rest = [c for c in all_cols if c not in MAIN]
        cols2 = st.columns(3)
        for i, c in enumerate(rest):
            values[c] = widget(c, cols2[i % 3])
    threshold = st.slider("Ambang peluang untuk dinyatakan lulus", 0.30, 0.70, 0.50, 0.05)
    submitted = st.form_submit_button("Prediksi", type="primary")

if submitted:
    row = pd.DataFrame([values])[all_cols]
    p = float(pipe.predict_proba(row)[0, 1])
    st.divider()
    left, right = st.columns([1, 2])
    with left:
        st.metric("Peluang lulus", pct(p), border=True)
    with right:
        if p >= threshold:
            st.success(f"Diprediksi **LULUS** (peluang {pct(p)} ≥ ambang {pct(threshold)}).")
        else:
            st.error(f"Diprediksi **TIDAK LULUS** (peluang {pct(p)} < ambang {pct(threshold)}).")
        st.progress(p)

    st.subheader("Simulasi skenario")
    scen = []
    def add(label, **chg):
        r = row.copy()
        for k, v in chg.items():
            r[k] = v
        if not r.equals(row):
            q = float(pipe.predict_proba(r)[0, 1])
            scen.append({"Skenario": label, "Peluang lulus": pct(q), "Selisih": f"{(q - p) * 100:+.1f} poin".replace(".", ",")})
    add("Waktu belajar naik ke kategori 4", studytime=4)
    add("Tidak ada ketidakhadiran", absences=0)
    add("Tidak ada kegagalan sebelumnya", failures=0)
    if inc:
        add("G2 naik 2 poin", G2=min(20, int(values["G2"]) + 2))
    if scen:
        st.dataframe(pd.DataFrame(scen), hide_index=True)
    else:
        st.write("Nilai yang dimasukkan sudah sama dengan semua skenario simulasi.")
    st.caption("Simulasi menunjukkan bagaimana prediksi model berubah, bukan jaminan hasil nyata. "
               "Gunakan sebagai bahan diskusi dengan guru atau wali, bukan untuk memberi label pada siswa.")
