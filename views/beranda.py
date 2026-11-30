import streamlit as st

import core
from ui import header, include_grades, num, pct, scenario_label

inc = include_grades()
df = core.load_raw()
exp = core.run_experiments(inc)
pca = core.pca_analysis(inc)
best_name, best_variant = exp["best_key"]
best = exp["results"].iloc[0]
X_train, X_test, _, _ = core.split_data(inc)

header("Prediksi Kelulusan Siswa",
       "Implementasi Machine Learning berbasis web dengan Streamlit")

st.markdown(
    "Aplikasi ini memaparkan seluruh tahapan proyek **prediksi kelulusan siswa** "
    f"(nilai akhir G3 ≥ {core.PASS_MARK}) pada dataset *Student Performance*: mulai dari "
    "pengenalan data, eksplorasi, preprocessing, reduksi dimensi (PCA), perbandingan "
    "lima algoritma klasifikasi, hingga **prediksi langsung** yang bisa dicoba pengguna."
)

c1, c2, c3, c4 = st.columns(4)
with c1:
    st.metric("Jumlah siswa", f"{len(df):,}".replace(",", "."), border=True)
with c2:
    st.metric("Tingkat kelulusan", pct((df["G3"] >= core.PASS_MARK).mean()), border=True)
with c3:
    with st.container(border=True):
        st.caption("Model terbaik (F1 cross-validation)")
        st.markdown(f'<div class="big-name">{best_name}</div>', unsafe_allow_html=True)
        st.caption(f"{best_variant} · F1 CV {num(best['F1 (CV 5-fold)'])}")
with c4:
    st.metric("ROC-AUC model terbaik", num(best["ROC-AUC"]), border=True)

st.caption(f"Skenario aktif: **{scenario_label(inc)}**. Ubah di sidebar kiri bawah.")

base = exp["baseline"]
if best["F1 (CV 5-fold)"] <= base["F1 (CV 5-fold)"] + 0.02:
    st.warning(
        f"Pada skenario ini model **belum jauh melampaui tebakan sederhana** "
        f"(selalu menjawab \"lulus\": F1 {num(base['F1'])}). Lihat halaman "
        "**Modelling & Evaluasi** untuk penjelasannya.")
else:
    st.success(
        f"Model terbaik melampaui tebakan sederhana (selalu \"lulus\": F1 {num(base['F1'])}, "
        f"ROC-AUC 0,500) dengan ROC-AUC {num(best['ROC-AUC'])}.")

st.divider()
st.header("Alur pengerjaan")
steps = [
    ("1. Dataset", f"{len(df)} baris, {df.shape[1]} kolom. Target dibuat dari G3 (lulus bila ≥ {core.PASS_MARK})."),
    ("2. EDA & Preprocessing", "Cek data kosong, cegah kebocoran target, skala fitur, one-hot encoding."),
    ("3. Reduksi PCA", f"{pca['n_features']} fitur dipadatkan menjadi {pca['n95']} komponen (95% varians)."),
    ("4. Modelling", "Lima algoritma dibandingkan, dengan dan tanpa PCA, plus tebakan sederhana."),
    ("5. Penerapan", "Prediksi satu siswa dengan simulasi, dan prediksi massal lewat CSV."),
]
cols = st.columns(len(steps))
for col, (title, text) in zip(cols, steps):
    with col, st.container(border=True, height=260):
        st.markdown(f"**{title}**")
        st.write(text)

st.info(
    "Grup menu **Fitur Streamlit (Bab I-II)** memuat seluruh komponen dari laporan tugas "
    "sebelumnya: Dashboard, Data Siswa (input, upload, kamera, audio, video, tanggal, warna), "
    "dan Analisis Dataset.")
st.info(
    f"Data dibagi {len(X_train)} siswa untuk pelatihan dan {len(X_test)} untuk pengujian "
    "(stratifikasi pada target, random_state 42).")
st.divider()
st.markdown("**Kelompok 5**")
st.caption(
    "Tugas Machine Learning\n\n"
    "1. Della Nanda Saputri ( 24101141352 )\n"
    "2. Fandi Tuankotta ( 241011400402 )\n"
    "3. Lukman Nul Hakim ( 241011400398)"
)