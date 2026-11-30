"""
Prediksi Kelulusan Siswa - Student Performance
Tugas Machine Learning - Kelompok 5

Aplikasi multi-halaman: dari pengenalan data, EDA, preprocessing, PCA,
perbandingan model, sampai prediksi satu siswa dan prediksi massal (CSV).

Jalankan dengan:  python -m streamlit run main.py
"""
import streamlit as st

from ui import inject_css

st.set_page_config(page_title="Prediksi Kelulusan Siswa", page_icon=":material/school:",
                   layout="wide")
inject_css()

pages = {
    "Pengantar": [
        st.Page("views/beranda.py", title="Beranda", icon=":material/home:", default=True),
        st.Page("views/dataset.py", title="Tentang Dataset", icon=":material/database:"),
        st.Page("views/eda.py", title="Eksplorasi Data (EDA)", icon=":material/bar_chart:"),
    ],
    "Pengolahan & Model": [
        st.Page("views/preprocessing.py", title="Preprocessing", icon=":material/tune:"),
        st.Page("views/pca.py", title="Reduksi Dimensi (PCA)", icon=":material/scatter_plot:"),
        st.Page("views/modelling.py", title="Modelling & Evaluasi", icon=":material/model_training:"),
    ],
    "Penerapan": [
        st.Page("views/prediksi_satu.py", title="Prediksi Satu Siswa", icon=":material/person_search:"),
        st.Page("views/prediksi_massal.py", title="Prediksi Massal (CSV)", icon=":material/upload_file:"),
        st.Page("views/kesimpulan.py", title="Kesimpulan & Saran", icon=":material/task_alt:"),
    ],
    "Fitur Streamlit (Bab I-II)": [
        st.Page("views/lap_dashboard.py", title="Dashboard", icon=":material/dashboard:"),
        st.Page("views/lap_data.py", title="Data Siswa", icon=":material/table_view:"),
        st.Page("views/lap_analisis.py", title="Analisis Dataset", icon=":material/analytics:"),
    ],
}

nav = st.navigation(pages)

with st.sidebar:
    st.divider()
    st.checkbox(
        "Sertakan nilai G1 dan G2 sebagai fitur", value=True, key="inc_g",
        help="G1 dan G2 adalah nilai periode 1 dan 2. Aktifkan bila prediksi dilakukan "
             "setelah dua periode berjalan. Matikan untuk melihat kemampuan model "
             "hanya dari profil dan kebiasaan siswa.")
    st.caption("Tugas Machine Learning · Kelompok 5")

nav.run()
