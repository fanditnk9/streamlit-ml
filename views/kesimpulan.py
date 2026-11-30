import pandas as pd
import streamlit as st

import core
from ui import header, num, pct

header("Kesimpulan & Saran", "Ringkasan temuan, dihitung langsung dari hasil model")

with st.spinner("Menyusun ringkasan..."):
    with_g = core.run_experiments(True)
    without_g = core.run_experiments(False)


def row(label, exp):
    b = exp["results"].iloc[0]
    return {"Skenario": label, "Model terbaik": f"{b['Model']} ({b['Varian']})",
            "Akurasi uji": b["Akurasi"], "F1 uji": b["F1"], "F1 CV": b["F1 (CV 5-fold)"],
            "ROC-AUC": b["ROC-AUC"], "F1 tebakan sederhana": exp["baseline"]["F1"]}


tbl = pd.DataFrame([row("Dengan G1 dan G2", with_g), row("Tanpa G1 dan G2", without_g)])
st.subheader("Perbandingan dua skenario")
st.dataframe(tbl.style.format({c: "{:.3f}" for c in tbl.columns[2:]}), hide_index=True)

bw, bo = with_g["results"].iloc[0], without_g["results"].iloc[0]
pca_w = with_g["results"].groupby("Varian")["F1 (CV 5-fold)"].mean()
pca_diff = pca_w["Dengan PCA"] - pca_w["Tanpa PCA"]
pca_word = "menurunkan" if pca_diff < -0.005 else ("menaikkan" if pca_diff > 0.005 else "hampir tidak mengubah")

st.subheader("Kesimpulan")
st.markdown(
    f"1. **Dengan G1 dan G2**, model terbaik ({bw['Model']}, {bw['Varian'].lower()}) mencapai akurasi "
    f"{num(bw['Akurasi'])} dan ROC-AUC {num(bw['ROC-AUC'])}. Nilai periode sebelumnya adalah "
    "informasi yang paling berguna untuk memprediksi kelulusan.\n"
    f"2. **Tanpa G1 dan G2**, model terbaik hanya mencapai ROC-AUC {num(bo['ROC-AUC'])} dan F1 CV "
    f"{num(bo['F1 (CV 5-fold)'])}, hampir sama dengan tebakan \"selalu lulus\" "
    f"(F1 {num(without_g['baseline']['F1'])}). Profil dan kebiasaan siswa saja belum cukup "
    "untuk memprediksi kelulusan dengan baik pada data ini.\n"
    f"3. **PCA** memadatkan {core.pca_analysis(True)['n_features']} fitur menjadi "
    f"{with_g['n_pca']} komponen. Rata-rata F1 CV seluruh model {pca_word} dengan PCA "
    f"(selisih {num(pca_diff)}), sehingga PCA berguna untuk ringkasan tetapi tidak otomatis "
    "meningkatkan kinerja.\n"
    f"4. Data uji hanya {len(core.split_data(True)[1])} siswa, jadi selisih kecil antar model "
    "tidak bisa dianggap perbedaan yang pasti. Karena itu model dipilih dari cross-validation.")

st.subheader("Saran")
st.markdown(
    "- Gunakan model sebagai **peringatan dini** setelah periode 2, lalu tindak lanjuti dengan "
    "pendampingan oleh guru, bukan sebagai label tetap untuk siswa.\n"
    "- Lakukan **penyetelan hyperparameter** (misalnya GridSearchCV) dan uji model lain seperti "
    "Gradient Boosting.\n"
    "- Tambahkan data siswa lain, misalnya dataset mata pelajaran Bahasa Portugis, untuk "
    "memperbesar jumlah sampel.\n"
    "- Coba **regresi** untuk memprediksi nilai G3 langsung, atau ubah ambang kelulusan sesuai "
    "kebijakan sekolah.\n"
    "- Periksa keadilan model pada kelompok berbeda (jenis kelamin, sekolah, tempat tinggal) "
    "sebelum dipakai untuk keputusan nyata.")
