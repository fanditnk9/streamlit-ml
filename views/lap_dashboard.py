"""Dashboard sesuai laporan tugas (Bab I dan Bab II): filter, tabel, metric, grafik."""
import pandas as pd
import streamlit as st

import core

df = core.load_raw()

st.title("Student Performance Data Analysis")
st.write("Aplikasi analisis data performa siswa menggunakan Streamlit.")

# --- Filter jenis kelamin (selectbox) -------------------------------------
st.header("Filter Data Siswa")
sex = st.selectbox("Pilih jenis kelamin", ["Semua", "F", "M"])
data = df if sex == "Semua" else df[df["sex"] == sex]

# --- Tabel data (dataframe) -----------------------------------------------
st.header("Tabel Data Siswa")
st.dataframe(data, height=300)

# --- Statistik (metric + columns) -----------------------------------------
c1, c2, c3 = st.columns(3)
c1.metric("Jumlah Siswa", len(data))
c2.metric("Jumlah Kolom", data.shape[1])
c3.metric("Rata-rata Nilai Akhir", f"{data['G3'].mean():.2f}")

# --- Grafik rata-rata nilai (bar_chart) -----------------------------------
st.header("Grafik Rata-Rata Nilai")
st.bar_chart(data[["G1", "G2", "G3"]].mean())

# --- Pencarian berdasarkan usia (slider) ----------------------------------
st.header("Pencarian Berdasarkan Usia")
age = st.slider("Pilih usia siswa", int(df["age"].min()), int(df["age"].max()), 15)
st.write("Data siswa dengan usia", age, "tahun")
st.dataframe(df[df["age"] == age])

# --- Hubungan waktu belajar dengan nilai akhir (scatter_chart) ------------
st.header("Hubungan Waktu Belajar dengan Nilai Akhir")
st.write("Grafik ini menunjukkan hubungan antara waktu belajar siswa dan nilai akhir (G3).")
st.scatter_chart(data, x="studytime", y="G3")

# --- Distribusi nilai akhir (bar_chart) -----------------------------------
st.header("Distribusi Nilai Akhir Siswa")
bins = [-1, 5, 10, 15, 20]
labels = ["00-05", "06-10", "11-15", "16-20"]
dist = pd.cut(data["G3"], bins=bins, labels=labels).value_counts().reindex(labels)
st.bar_chart(dist)
st.write("Grafik menunjukkan jumlah siswa pada setiap rentang nilai akhir.")
