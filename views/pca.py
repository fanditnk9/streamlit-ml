import altair as alt
import pandas as pd
import streamlit as st

import core
from ui import header, include_grades, pct, scenario_label

inc = include_grades()
res = core.pca_analysis(inc)

header("Reduksi Dimensi (PCA)", "Memadatkan fitur tanpa banyak kehilangan informasi")
st.caption(f"Skenario aktif: **{scenario_label(inc)}**. PCA dilatih pada data latih "
           "yang sudah di-preprocess.")

c1, c2, c3 = st.columns(3)
c1.metric("Fitur sebelum PCA", res["n_features"], border=True)
c2.metric("Komponen untuk 90% varians", res["n90"], border=True)
c3.metric("Komponen untuk 95% varians", res["n95"], border=True)

st.subheader("Varians kumulatif")
k = st.slider("Jumlah komponen", 1, res["n_features"], res["n95"])
st.write(f"**{k} komponen** menjelaskan **{pct(res['cum'][k - 1])}** varians data.")

cum = pd.DataFrame({"Komponen": range(1, res["n_features"] + 1), "Varians kumulatif": res["cum"]})
line = (alt.Chart(cum).mark_line(color="#2563EB", point=True)
        .encode(alt.X("Komponen:Q"), alt.Y("Varians kumulatif:Q", axis=alt.Axis(format="%"),
                                           scale=alt.Scale(domain=[0, 1])),
                tooltip=["Komponen", alt.Tooltip("Varians kumulatif:Q", format=".1%")]))
thr = alt.Chart(pd.DataFrame({"y": [0.95]})).mark_rule(color="#E11D48", strokeDash=[6, 4]).encode(y="y:Q")
mark = alt.Chart(pd.DataFrame({"x": [k]})).mark_rule(color="#0F766E").encode(x="x:Q")
st.altair_chart(line + thr + mark, width="stretch")
st.caption("Garis merah: ambang 95%. Garis hijau: jumlah komponen yang dipilih pada slider.")

st.subheader("Proyeksi dua komponen pertama")
pts = pd.DataFrame({"PC1": res["coords"][:, 0], "PC2": res["coords"][:, 1],
                    "Status": ["Lulus" if v else "Tidak lulus" for v in res["y"]]})
sc = (alt.Chart(pts).mark_circle(size=60, opacity=0.65)
      .encode(x="PC1:Q", y="PC2:Q",
              color=alt.Color("Status:N", scale=alt.Scale(domain=["Lulus", "Tidak lulus"],
                                                          range=["#0F766E", "#E9A23B"])),
              tooltip=["Status", alt.Tooltip("PC1:Q", format=".2f"), alt.Tooltip("PC2:Q", format=".2f")]))
st.altair_chart(sc, width="stretch")
st.info(f"Dua komponen pertama hanya menjelaskan {pct(res['cum'][1])} varians, dan kedua kelas "
        "masih saling tumpang tindih. Artinya pemisahan lulus dan tidak lulus tidak sederhana.")
