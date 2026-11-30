"""Data Siswa sesuai laporan tugas: input, tabs, expander, container, media, kamera, tanggal."""
import io
import wave

import numpy as np
import pandas as pd
import streamlit as st

import core

df = core.load_raw()
STUDYTIME_LABEL = {1: "1 (< 2 jam)", 2: "2 (2-5 jam)", 3: "3 (5-10 jam)", 4: "4 (> 10 jam)"}


def make_tone(seconds: float = 1.0, freq: int = 440, rate: int = 22050) -> bytes:
    """Audio WAV sederhana yang dibuat di memori."""
    t = np.linspace(0, seconds, int(rate * seconds), endpoint=False)
    samples = (0.4 * np.sin(2 * np.pi * freq * t) * 32767).astype(np.int16)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(samples.tobytes())
    return buf.getvalue()


def make_illustration(width: int = 640, height: int = 160) -> np.ndarray:
    x = np.linspace(0, 1, width)
    y = np.linspace(0, 1, height)[:, None]
    img = np.zeros((height, width, 3))
    img[..., 0] = 0.15 + 0.2 * x
    img[..., 1] = 0.35 + 0.4 * (1 - y)
    img[..., 2] = 0.75 - 0.2 * x
    return np.clip(img, 0, 1)


st.title("Data Siswa")

tab_cari, tab_input, tab_media, tab_waktu = st.tabs(
    ["Pencarian & Filter", "Input & Catatan", "Upload & Media", "Tanggal, Waktu & Warna"])

with tab_cari:
    with st.container():
        st.subheader("Pencarian dan Filter")
        col1, col2 = st.columns(2)
        with col1:
            level = st.select_slider("Pilih waktu belajar (studytime)", options=[1, 2, 3, 4],
                                     value=2, format_func=lambda v: STUDYTIME_LABEL[v])
            min_g3 = st.number_input("Nilai akhir minimal (G3)", min_value=0, max_value=20, value=10)
        with col2:
            school = st.text_input("Cari berdasarkan kode sekolah (GP / MS)")
        hasil = df[(df["studytime"] == level) & (df["G3"] >= min_g3)]
        if school.strip():
            hasil = hasil[hasil["school"].str.upper() == school.strip().upper()]
        st.write(f"Ditemukan **{len(hasil)}** siswa.")
        st.dataframe(hasil)

    with st.expander("Keterangan atribut dataset"):
        st.write("- **sex**: jenis kelamin siswa\n"
                 "- **age**: usia siswa\n"
                 "- **studytime**: waktu belajar mingguan (1-4)\n"
                 "- **failures**: jumlah kegagalan kelas sebelumnya\n"
                 "- **absences**: jumlah ketidakhadiran\n"
                 "- **G1, G2, G3**: nilai periode 1, periode 2, dan nilai akhir")

with tab_input:
    st.subheader("Catatan Analisis")
    catatan = st.text_area("Tulis catatan atau hasil pengamatan Anda")
    if catatan:
        st.info(catatan)

    st.subheader("Ringkasan Dataset")
    placeholder = st.empty()
    if st.button("Tampilkan ringkasan"):
        placeholder.success(f"Dataset berisi {df.shape[0]} siswa dan {df.shape[1]} atribut. "
                            f"Rata-rata nilai akhir {df['G3'].mean():.2f}.")
    else:
        placeholder.write("Tekan tombol untuk menampilkan ringkasan.")

with tab_media:
    st.subheader("Upload Dataset CSV")
    up = st.file_uploader("Pilih file dataset CSV", type=["csv"])
    if up is not None:
        try:
            new = pd.read_csv(up, sep=None, engine="python")
            st.write(f"Jumlah baris: {new.shape[0]}, jumlah kolom: {new.shape[1]}")
            st.dataframe(new.head())
        except Exception as err:
            st.error(f"File tidak dapat dibaca: {err}")

    st.subheader("Gambar Ilustrasi")
    st.image(make_illustration(), caption="Ilustrasi dataset Student Performance")

    st.subheader("Pengambilan Gambar dengan Kamera")
    foto = st.camera_input("Ambil foto menggunakan kamera")
    if foto is not None:
        st.image(foto, caption="Foto yang diambil")

    st.subheader("Video Dokumentasi")
    st.write("Contoh penggunaan fitur st.video() pada Streamlit.")
    st.video("https://www.w3schools.com/html/mov_bbb.mp4")

    st.subheader("Pemutar Audio")
    st.write("Contoh penggunaan fitur st.audio() pada Streamlit.")
    st.audio(make_tone(), format="audio/wav")

with tab_waktu:
    st.subheader("Tanggal Analisis Data")
    tgl = st.date_input("Pilih tanggal analisis")
    st.write("Tanggal analisis yang dipilih:", tgl)

    st.subheader("Waktu Analisis Data")
    jam = st.time_input("Pilih waktu analisis")
    st.write("Waktu analisis yang dipilih:", jam)

    st.subheader("Pilih Warna Tampilan")
    warna = st.color_picker("Pilih warna", "#0068C9")
    st.markdown(
        f"<div style='background:{warna};padding:14px;border-radius:8px;"
        f"color:white;text-align:center'>Contoh tampilan warna {warna}</div>",
        unsafe_allow_html=True)
