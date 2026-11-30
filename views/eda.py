import altair as alt
import pandas as pd
import streamlit as st

import core
from ui import header, num, pct

df = core.load_raw().copy()
df["lulus"] = core.make_target(df)

header("Eksplorasi Data (EDA)", "Mengenali pola nilai siswa sebelum membangun model")

f1, f2, f3 = st.columns(3)
sex = f1.multiselect("Jenis kelamin", ["F", "M"], default=["F", "M"])
school = f2.multiselect("Sekolah", ["GP", "MS"], default=["GP", "MS"])
age = f3.slider("Rentang usia", int(df.age.min()), int(df.age.max()),
                (int(df.age.min()), int(df.age.max())))
d = df[df.sex.isin(sex) & df.school.isin(school) & df.age.between(*age)]
if d.empty:
    st.warning("Tidak ada data yang cocok dengan filter. Ubah pilihan filter.")
    st.stop()

m1, m2, m3, m4 = st.columns(4)
m1.metric("Siswa terpilih", len(d), border=True)
m2.metric("Rata-rata G3", num(d.G3.mean(), 2), border=True)
m3.metric("Median G3", f"{d.G3.median():.0f}", border=True)
m4.metric("Tingkat kelulusan", pct(d.lulus.mean()), border=True)

tab1, tab2, tab3, tab4 = st.tabs(
    ["Distribusi nilai", "Kelulusan per faktor", "Sebaran nilai", "Korelasi"])

with tab1:
    st.subheader("Distribusi nilai akhir (G3)")
    hist = (alt.Chart(d).mark_bar(color="#2563EB")
            .encode(alt.X("G3:Q", bin=alt.Bin(step=1), title="Nilai akhir G3", axis=alt.Axis(format="d")),
                    alt.Y("count()", title="Jumlah siswa"),
                    tooltip=[alt.Tooltip("count()", title="Jumlah siswa")]))
    rule = (alt.Chart(pd.DataFrame({"x": [core.PASS_MARK]}))
            .mark_rule(color="#E11D48", strokeDash=[6, 4]).encode(x="x:Q"))
    st.altair_chart(hist + rule, width="stretch")
    st.caption(f"Garis putus-putus merah menandai batas lulus (G3 = {core.PASS_MARK}). "
               f"Siswa dengan G3 = 0: {(d.G3 == 0).sum()}.")
    g = d[["G1", "G2", "G3"]].mean().round(2).rename("Rata-rata").reset_index()
    g.columns = ["Periode", "Rata-rata"]
    st.altair_chart(
        alt.Chart(g).mark_bar(color="#0F766E").encode(
            x=alt.X("Periode:N", sort=None), y=alt.Y("Rata-rata:Q", title="Rata-rata nilai"),
            tooltip=["Periode", "Rata-rata"]), width="stretch")

with tab2:
    st.subheader("Tingkat kelulusan menurut sebuah faktor")
    options = ["studytime", "failures", "higher", "sex", "school", "address", "schoolsup",
               "famsup", "paid", "internet", "romantic", "Medu", "Fedu", "goout", "age"]
    feat = st.selectbox("Pilih faktor", options)
    agg = d.groupby(feat).agg(Siswa=("lulus", "size"), Kelulusan=("lulus", "mean"),
                              Rata_G3=("G3", "mean")).reset_index()
    chart = (alt.Chart(agg).mark_bar(color="#2563EB")
             .encode(alt.X(f"{feat}:N", title=feat),
                     alt.Y("Kelulusan:Q", title="Tingkat kelulusan", axis=alt.Axis(format="%"),
                           scale=alt.Scale(domain=[0, 1])),
                     tooltip=[feat, "Siswa", alt.Tooltip("Kelulusan:Q", format=".1%"),
                              alt.Tooltip("Rata_G3:Q", format=".2f", title="Rata-rata G3")]))
    st.altair_chart(chart, width="stretch")
    st.caption("Arahkan kursor ke batang untuk melihat jumlah siswa. Kelompok dengan siswa sedikit "
               "kurang stabil, jadi tafsirkan dengan hati-hati.")
    st.dataframe(agg.rename(columns={"Rata_G3": "Rata-rata G3"})
                 .style.format({"Kelulusan": "{:.1%}", "Rata-rata G3": "{:.2f}"}),
                 hide_index=True)

with tab3:
    st.subheader("Sebaran G3 menurut waktu belajar atau kegagalan")
    by = st.radio("Kelompokkan menurut", ["studytime", "failures"], horizontal=True)
    box = (alt.Chart(d).mark_boxplot(extent="min-max", color="#0F766E")
           .encode(alt.X(f"{by}:O", title=by), alt.Y("G3:Q", title="Nilai akhir G3")))
    st.altair_chart(box, width="stretch")

with tab4:
    st.subheader("Korelasi atribut numerik dengan G3")
    numcols = core.NUMERIC + core.GRADES
    corr = d[numcols + ["G3"]].corr()["G3"].drop("G3").sort_values()
    cdf = corr.rename("Korelasi").reset_index().rename(columns={"index": "Atribut"})
    cdf["Arah"] = cdf["Korelasi"].apply(lambda v: "Positif" if v >= 0 else "Negatif")
    st.altair_chart(
        alt.Chart(cdf).mark_bar().encode(
            x=alt.X("Korelasi:Q", scale=alt.Scale(domain=[-1, 1])),
            y=alt.Y("Atribut:N", sort=None),
            color=alt.Color("Arah:N", scale=alt.Scale(domain=["Positif", "Negatif"],
                                                      range=["#0F766E", "#E9A23B"])),
            tooltip=["Atribut", alt.Tooltip("Korelasi:Q", format=".3f"), "Arah"]),
        width="stretch")
    st.caption("G1 dan G2 sangat berkorelasi dengan G3. Korelasi menunjukkan keterkaitan, "
               "bukan hubungan sebab-akibat.")
