"""Analisis Dataset sesuai laporan tugas: angka dihitung langsung dari student-mat.csv."""
import streamlit as st

import core

df = core.load_raw()
STUDYTIME_LABEL = {1: "1 (< 2 jam)", 2: "2 (2-5 jam)", 3: "3 (5-10 jam)", 4: "4 (> 10 jam)"}

st.title("Analisis Dataset")
st.write(f"Dataset terdiri dari **{len(df)} siswa** dan **{df.shape[1]} atribut**. "
         "Seluruh angka di bawah dihitung langsung dari `student-mat.csv`.")

n = len(df)
lulus = int((df["G3"] >= 10).sum())
nol = int((df["G3"] == 0).sum())
c1, c2, c3, c4 = st.columns(4)
c1.metric("Rata-rata G3", f"{df['G3'].mean():.2f}")
c2.metric("Median G3", f"{df['G3'].median():.0f}")
c3.metric("Nilai G3 >= 10", f"{lulus} ({lulus / n:.1%})")
c4.metric("Nilai G3 = 0", nol)

st.subheader("1. Perkembangan nilai G1, G2, G3")
ringkas = df[["G1", "G2", "G3"]].agg(["mean", "median", "std", "min", "max"]).T
ringkas.columns = ["Rata-rata", "Median", "Std. deviasi", "Min", "Maks"]
st.dataframe(ringkas.round(2))

st.subheader("2. Waktu belajar (studytime) dan nilai akhir")
st_tab = df.groupby("studytime").agg(
    Jumlah=("G3", "size"), Rata_rata_G3=("G3", "mean"), Median_G3=("G3", "median"),
    G3_sama_dengan_0=("G3", lambda s: int((s == 0).sum())))
st_tab.index = [STUDYTIME_LABEL[i] for i in st_tab.index]
st.dataframe(st_tab.round(2))
st.bar_chart(df.groupby("studytime")["G3"].mean())
st.write(f"Korelasi studytime dengan G3 = **{df['studytime'].corr(df['G3']):.3f}** (lemah).")

st.subheader("3. Faktor lain yang berkaitan dengan G3")
korelasi = (df.select_dtypes("number").corrwith(df["G3"]).drop("G3")
            .sort_values(key=abs, ascending=False))
st.bar_chart(korelasi)
with st.expander("Lihat tabel korelasi"):
    st.dataframe(korelasi.round(3).rename("Korelasi dengan G3"))

colA, colB = st.columns(2)
with colA:
    st.write("**Rata-rata G3 menurut jenis kelamin**")
    st.dataframe(df.groupby("sex")["G3"].agg(["size", "mean"]).round(2))
with colB:
    st.write("**Rata-rata G3 menurut jumlah kegagalan (failures)**")
    st.dataframe(df.groupby("failures")["G3"].agg(["size", "mean"]).round(2))

st.caption("Catatan: korelasi menunjukkan keterkaitan, bukan hubungan sebab-akibat.")
