import pandas as pd
import streamlit as st

import core
from ui import header, pct

df = core.load_raw()

KAMUS = {
    "school": "Sekolah (GP = Gabriel Pereira, MS = Mousinho da Silveira)",
    "sex": "Jenis kelamin (F/M)",
    "age": "Usia (15–22 tahun)",
    "address": "Tempat tinggal (U = perkotaan, R = pedesaan)",
    "famsize": "Ukuran keluarga (LE3 = ≤ 3 orang, GT3 = > 3 orang)",
    "Pstatus": "Status tinggal orang tua (T = bersama, A = terpisah)",
    "Medu": "Pendidikan ibu (0–4)",
    "Fedu": "Pendidikan ayah (0–4)",
    "Mjob": "Pekerjaan ibu",
    "Fjob": "Pekerjaan ayah",
    "reason": "Alasan memilih sekolah",
    "guardian": "Wali siswa",
    "traveltime": "Waktu perjalanan ke sekolah (1–4)",
    "studytime": "Waktu belajar mingguan (1 = <2 jam, 2 = 2–5, 3 = 5–10, 4 = >10 jam)",
    "failures": "Jumlah kegagalan kelas sebelumnya (0–3)",
    "schoolsup": "Bimbingan tambahan dari sekolah (yes/no)",
    "famsup": "Dukungan belajar dari keluarga (yes/no)",
    "paid": "Les berbayar mata pelajaran (yes/no)",
    "activities": "Kegiatan ekstrakurikuler (yes/no)",
    "nursery": "Pernah mengikuti taman kanak-kanak (yes/no)",
    "higher": "Ingin melanjutkan ke pendidikan tinggi (yes/no)",
    "internet": "Memiliki akses internet di rumah (yes/no)",
    "romantic": "Sedang menjalin hubungan romantis (yes/no)",
    "famrel": "Kualitas hubungan keluarga (1–5)",
    "freetime": "Waktu luang setelah sekolah (1–5)",
    "goout": "Frekuensi keluar bersama teman (1–5)",
    "Dalc": "Konsumsi alkohol hari kerja (1–5)",
    "Walc": "Konsumsi alkohol akhir pekan (1–5)",
    "health": "Kondisi kesehatan (1–5)",
    "absences": "Jumlah ketidakhadiran",
    "G1": "Nilai periode 1 (0–20)",
    "G2": "Nilai periode 2 (0–20)",
    "G3": "Nilai akhir (0–20), dasar pembuatan target",
}

header("Tentang Dataset", "Student Performance (mata pelajaran Matematika)")

st.markdown(
    "Dataset berisi karakteristik demografis, sosial, dan akademik siswa dua sekolah di Portugal. "
    f"Target klasifikasi dibuat dari **G3**: siswa dianggap **lulus** bila G3 ≥ {core.PASS_MARK}.")

c1, c2, c3, c4 = st.columns(4)
c1.metric("Jumlah baris", len(df), border=True)
c2.metric("Jumlah kolom", df.shape[1], border=True)
c3.metric("Nilai kosong", int(df.isna().sum().sum()), border=True)
c4.metric("Tingkat kelulusan", pct((df["G3"] >= core.PASS_MARK).mean()), border=True)

tab1, tab2, tab3 = st.tabs(["Cuplikan data", "Ringkasan kolom", "Kamus data"])
with tab1:
    n = st.slider("Jumlah baris ditampilkan", 5, 100, 10)
    st.dataframe(df.head(n), hide_index=True)
with tab2:
    info = pd.DataFrame({
        "Kolom": df.columns,
        "Tipe": [str(t) for t in df.dtypes],
        "Nilai unik": df.nunique().values,
        "Kosong": df.isna().sum().values,
        "Contoh": [str(df[c].iloc[0]) for c in df.columns],
    })
    st.dataframe(info, hide_index=True)
    st.caption("File CSV memakai pemisah titik koma (;), sehingga dibaca dengan sep=\";\".")
with tab3:
    kamus = pd.DataFrame({"Kolom": list(KAMUS), "Keterangan": list(KAMUS.values())})
    st.dataframe(kamus, hide_index=True)
