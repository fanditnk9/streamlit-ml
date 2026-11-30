import pandas as pd
import streamlit as st

import core
from ui import header, include_grades, pct, scenario_label

inc = include_grades()
df = core.load_raw()
X_train, X_test, y_train, y_test = core.split_data(inc)
num_cols, cat_cols = core.feature_columns(inc)

header("Preprocessing", "Menyiapkan data agar siap dipelajari model")
st.caption(f"Skenario aktif: **{scenario_label(inc)}**.")

st.subheader("1. Membuat target dan mencegah kebocoran")
st.markdown(
    f"- **Target** `lulus` = 1 bila **G3 ≥ {core.PASS_MARK}**, selain itu 0.\n"
    "- **G3 dibuang dari fitur**, karena target dibuat langsung darinya (kebocoran target).\n"
    + ("- **G1 dan G2 dipertahankan** sebagai fitur: keduanya nilai periode sebelumnya, sehingga "
       "valid bila prediksi dibuat setelah dua periode berjalan.\n" if inc else
       "- **G1 dan G2 juga dibuang** pada skenario ini, sehingga model hanya memakai profil dan "
       "kebiasaan siswa.\n"))
c1, c2, c3 = st.columns(3)
c1.metric("Lulus", int(y_train.sum() + y_test.sum()), border=True)
c2.metric("Tidak lulus", int((1 - y_train).sum() + (1 - y_test).sum()), border=True)
c3.metric("Tingkat kelulusan", pct((y_train.sum() + y_test.sum()) / len(df)), border=True)

st.subheader("2. Penanganan data kosong")
miss = int(df.isna().sum().sum())
st.success(f"Tidak ada nilai kosong ({miss} sel) pada {df.shape[0]} baris dan {df.shape[1]} kolom, "
           "sehingga tidak perlu imputasi.")

st.subheader("3. Pembagian data latih dan uji")
c1, c2, c3 = st.columns(3)
c1.metric("Data latih", len(X_train), border=True)
c2.metric("Data uji", len(X_test), border=True)
c3.metric("Rasio uji", pct(core.TEST_SIZE), border=True)
st.caption(f"Pembagian distratifikasi pada target (kelulusan latih {pct(y_train.mean())}, "
           f"uji {pct(y_test.mean())}), random_state = {core.RANDOM_STATE}. "
           "Scaler dan encoder hanya dilatih pada data latih agar tidak bocor ke data uji.")

st.subheader("4. Transformasi fitur")
plan = pd.DataFrame({
    "Jenis fitur": ["Numerik", "Kategorikal"],
    "Jumlah": [len(num_cols), len(cat_cols)],
    "Perlakuan": ["StandardScaler (rata-rata 0, simpangan baku 1)",
                  "OneHotEncoder (kategori tak dikenal diabaikan)"],
    "Kolom": [", ".join(num_cols), ", ".join(cat_cols)],
})
st.dataframe(plan, hide_index=True)

prep = core.make_preprocessor(inc).fit(X_train)
Z = pd.DataFrame(prep.transform(X_train), columns=prep.get_feature_names_out())
st.markdown(f"Setelah transformasi, **{len(num_cols) + len(cat_cols)} kolom asli menjadi "
            f"{Z.shape[1]} fitur numerik**.")
before, after = st.tabs(["Sebelum (5 baris)", "Sesudah (5 baris)"])
with before:
    st.dataframe(X_train.head(), hide_index=True)
with after:
    st.dataframe(Z.head().round(3), hide_index=True)
