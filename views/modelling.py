import altair as alt
import pandas as pd
import streamlit as st

import core
from ui import header, include_grades, num, scenario_label

inc = include_grades()
exp = core.run_experiments(inc)
res = exp["results"]
base = exp["baseline"]
best_key = exp["best_key"]
best = res.iloc[0]

header("Modelling & Evaluasi", "Membandingkan lima algoritma klasifikasi")
st.caption(f"Skenario aktif: **{scenario_label(inc)}**. Setiap algoritma dilatih tanpa dan dengan "
           f"PCA ({exp['n_pca']} komponen). Model terbaik dipilih dari F1 cross-validation 5-fold "
           "pada data latih, bukan dari 79 data uji, agar pilihan tidak bias.")

c1, c2, c3 = st.columns(3)
c1.metric("Model terbaik", f"{best_key[0]}", border=True)
c2.metric("F1 CV / F1 uji", f"{num(best['F1 (CV 5-fold)'])} / {num(best['F1'])}", border=True)
c3.metric("ROC-AUC uji", num(best["ROC-AUC"]), border=True)

gain = best["F1 (CV 5-fold)"] - base["F1 (CV 5-fold)"]
if gain > 0.05:
    st.success(f"Model terbaik unggul {num(gain)} poin F1 CV dari tebakan sederhana "
               f"(selalu \"lulus\": F1 {num(base['F1'])}).")
else:
    st.warning(
        f"Selisih F1 CV model terbaik dengan tebakan sederhana hanya {num(gain)} poin. "
        f"Tebakan \"selalu lulus\" sudah mencapai F1 {num(base['F1'])} karena sekitar dua pertiga "
        "siswa lulus. ROC-AUC model yang dekat 0,5 menunjukkan kemampuan membedakan kelas masih "
        "lemah. Coba aktifkan G1 dan G2 di sidebar untuk membandingkan.")

tab1, tab2, tab3, tab4 = st.tabs(["Tabel perbandingan", "Kurva ROC", "Confusion matrix",
                                  "Fitur penting"])

with tab1:
    show = res.copy()
    show.loc[len(show)] = ["Baseline (selalu lulus)", "-", base["Akurasi"], base["Presisi"],
                           base["Recall"], base["F1"], base["ROC-AUC"], base["F1 (CV 5-fold)"]]
    metrics = ["Akurasi", "Presisi", "Recall", "F1", "ROC-AUC", "F1 (CV 5-fold)"]
    st.dataframe(show.style.format({m: "{:.3f}" for m in metrics})
                 .highlight_max(subset=metrics, color="#DCEBFF"), hide_index=True)
    st.caption("Diurutkan menurut F1 cross-validation. Sel biru = nilai tertinggi per kolom.")
    chart_df = res[["Model", "Varian", "F1 (CV 5-fold)", "ROC-AUC"]].melt(
        ["Model", "Varian"], var_name="Metrik", value_name="Nilai")
    metrik = st.radio("Metrik untuk grafik", ["F1 (CV 5-fold)", "ROC-AUC"], horizontal=True)
    cd = chart_df[chart_df.Metrik == metrik]
    st.altair_chart(
        alt.Chart(cd).mark_bar().encode(
            x=alt.X("Model:N", sort=None, axis=alt.Axis(labelAngle=-20)),
            y=alt.Y("Nilai:Q", scale=alt.Scale(domain=[0, 1])),
            xOffset="Varian:N",
            color=alt.Color("Varian:N", scale=alt.Scale(range=["#2563EB", "#E9A23B"])),
            tooltip=["Model", "Varian", alt.Tooltip("Nilai:Q", format=".3f")]),
        width="stretch")

with tab2:
    variant = st.radio("Varian", ["Tanpa PCA", "Dengan PCA"], horizontal=True, key="roc_v")
    rows = []
    for name in core.MODEL_NAMES:
        fpr, tpr = exp["curves"][(name, variant)]
        rows += [{"Model": name, "FPR": a, "TPR": b} for a, b in zip(fpr, tpr)]
    roc = pd.DataFrame(rows)
    diag = alt.Chart(pd.DataFrame({"x": [0, 1], "y": [0, 1]})).mark_line(
        color="gray", strokeDash=[5, 4]).encode(x="x:Q", y="y:Q")
    lines = alt.Chart(roc).mark_line().encode(
        x=alt.X("FPR:Q", title="False Positive Rate"), y=alt.Y("TPR:Q", title="True Positive Rate"),
        color="Model:N", tooltip=["Model", alt.Tooltip("FPR:Q", format=".2f"),
                                  alt.Tooltip("TPR:Q", format=".2f")])
    st.altair_chart(lines + diag, width="stretch")
    st.caption("Garis putus-putus abu-abu = tebakan acak (AUC 0,5). Makin dekat ke pojok kiri atas, makin baik.")

with tab3:
    c1, c2 = st.columns(2)
    name = c1.selectbox("Model", core.MODEL_NAMES, index=core.MODEL_NAMES.index(best_key[0]))
    variant = c2.selectbox("Varian", ["Tanpa PCA", "Dengan PCA"],
                           index=["Tanpa PCA", "Dengan PCA"].index(best_key[1]))
    cm = exp["cms"][(name, variant)]
    cmdf = pd.DataFrame({
        "Aktual": ["Tidak lulus", "Tidak lulus", "Lulus", "Lulus"],
        "Prediksi": ["Tidak lulus", "Lulus", "Tidak lulus", "Lulus"],
        "Jumlah": [cm[0, 0], cm[0, 1], cm[1, 0], cm[1, 1]],
    })
    base_c = alt.Chart(cmdf).encode(x=alt.X("Prediksi:N", sort=["Tidak lulus", "Lulus"]),
                                    y=alt.Y("Aktual:N", sort=["Tidak lulus", "Lulus"]))
    heat = base_c.mark_rect().encode(color=alt.Color("Jumlah:Q", scale=alt.Scale(scheme="blues"),
                                                     legend=None))
    text = base_c.mark_text(fontSize=28, fontWeight="bold").encode(text="Jumlah:Q")
    st.altair_chart(heat + text, width="content")
    tn, fp, fn, tp = cm.ravel()
    st.write(f"Dari {tn + fp} siswa yang sebenarnya tidak lulus, {tn} tertebak benar. "
             f"Dari {fn + tp} siswa yang sebenarnya lulus, {tp} tertebak benar.")

with tab4:
    st.markdown(f"Kepentingan fitur diukur dengan *permutation importance* pada model terbaik "
                f"(**{best_key[0]}**, {best_key[1].lower()}), yaitu seberapa besar F1 turun bila "
                "sebuah fitur diacak.")
    imp = core.feature_importance(inc).head(12)
    st.altair_chart(
        alt.Chart(imp).mark_bar(color="#2563EB").encode(
            x=alt.X("Penurunan F1:Q"), y=alt.Y("Fitur:N", sort="-x"),
            tooltip=["Fitur", alt.Tooltip("Penurunan F1:Q", format=".4f")]),
        width="stretch")
    st.caption("Nilai mendekati nol berarti fitur hampir tidak berpengaruh pada data uji. Ini ukuran "
               "keterkaitan model, bukan sebab-akibat.")
