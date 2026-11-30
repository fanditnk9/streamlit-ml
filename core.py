"""Inti pipeline Machine Learning: data, preprocessing, PCA, dan perbandingan model.

Target klasifikasi : lulus = 1 bila nilai akhir G3 >= 10, selain itu 0.
"""
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_score, recall_score, roc_auc_score,
                             roc_curve)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

DATA_PATH = Path(__file__).parent / "student-mat.csv"
PASS_MARK = 10          # G3 >= 10 dianggap lulus
RANDOM_STATE = 42
TEST_SIZE = 0.2

NUMERIC = ["age", "Medu", "Fedu", "traveltime", "studytime", "failures",
           "famrel", "freetime", "goout", "Dalc", "Walc", "health", "absences"]
GRADES = ["G1", "G2"]
CATEGORICAL = ["school", "sex", "address", "famsize", "Pstatus", "Mjob", "Fjob",
               "reason", "guardian", "schoolsup", "famsup", "paid", "activities",
               "nursery", "higher", "internet", "romantic"]

MODEL_NAMES = ["Logistic Regression", "K-Nearest Neighbors", "Decision Tree",
               "Random Forest", "Support Vector Machine"]


@st.cache_data
def load_raw() -> pd.DataFrame:
    """student-mat.csv memakai pemisah titik koma (;)."""
    return pd.read_csv(DATA_PATH, sep=";")


def feature_columns(include_grades: bool):
    num = NUMERIC + (GRADES if include_grades else [])
    return num, CATEGORICAL


def make_target(df: pd.DataFrame) -> pd.Series:
    return (df["G3"] >= PASS_MARK).astype(int)


def make_preprocessor(include_grades: bool) -> ColumnTransformer:
    num, cat = feature_columns(include_grades)
    return ColumnTransformer([
        ("num", StandardScaler(), num),
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat),
    ])


def make_model(name: str):
    if name == "Logistic Regression":
        return LogisticRegression(max_iter=2000, random_state=RANDOM_STATE)
    if name == "K-Nearest Neighbors":
        return KNeighborsClassifier(n_neighbors=7)
    if name == "Decision Tree":
        return DecisionTreeClassifier(max_depth=5, random_state=RANDOM_STATE)
    if name == "Random Forest":
        return RandomForestClassifier(n_estimators=200, random_state=RANDOM_STATE)
    return SVC(probability=True, random_state=RANDOM_STATE)


def make_pipeline(name: str, include_grades: bool, n_pca: int | None):
    steps = [("prep", make_preprocessor(include_grades))]
    if n_pca:
        steps.append(("pca", PCA(n_components=n_pca, random_state=RANDOM_STATE)))
    steps.append(("clf", make_model(name)))
    return Pipeline(steps)


@st.cache_data
def split_data(include_grades: bool):
    df = load_raw()
    num, cat = feature_columns(include_grades)
    X, y = df[num + cat], make_target(df)
    return train_test_split(X, y, test_size=TEST_SIZE, stratify=y,
                            random_state=RANDOM_STATE)


@st.cache_data
def pca_analysis(include_grades: bool):
    """PCA pada data latih yang sudah di-preprocess."""
    X_train, _, y_train, _ = split_data(include_grades)
    prep = make_preprocessor(include_grades).fit(X_train)
    Z = prep.transform(X_train)
    pca = PCA(random_state=RANDOM_STATE).fit(Z)
    cum = np.cumsum(pca.explained_variance_ratio_)
    n90 = int(np.argmax(cum >= 0.90) + 1)
    n95 = int(np.argmax(cum >= 0.95) + 1)
    coords = PCA(n_components=2, random_state=RANDOM_STATE).fit_transform(Z)
    return {
        "n_features": Z.shape[1],
        "ratio": pca.explained_variance_ratio_,
        "cum": cum,
        "n90": n90,
        "n95": n95,
        "coords": coords,
        "y": y_train.to_numpy(),
    }


@st.cache_resource(show_spinner="Melatih dan mengevaluasi lima model...")
def run_experiments(include_grades: bool):
    """Latih 5 algoritma, tanpa dan dengan PCA (95% varians)."""
    X_train, X_test, y_train, y_test = split_data(include_grades)
    n_pca = pca_analysis(include_grades)["n95"]
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    rows, fitted, curves, cms = [], {}, {}, {}
    for variant, comps in (("Tanpa PCA", None), ("Dengan PCA", n_pca)):
        for name in MODEL_NAMES:
            pipe = make_pipeline(name, include_grades, comps)
            pipe.fit(X_train, y_train)
            pred = pipe.predict(X_test)
            proba = pipe.predict_proba(X_test)[:, 1]
            cv_f1 = cross_val_score(make_pipeline(name, include_grades, comps),
                                    X_train, y_train, cv=cv, scoring="f1").mean()
            fpr, tpr, _ = roc_curve(y_test, proba)
            key = (name, variant)
            fitted[key] = pipe
            curves[key] = (fpr, tpr)
            cms[key] = confusion_matrix(y_test, pred)
            rows.append({
                "Model": name, "Varian": variant,
                "Akurasi": accuracy_score(y_test, pred),
                "Presisi": precision_score(y_test, pred, zero_division=0),
                "Recall": recall_score(y_test, pred),
                "F1": f1_score(y_test, pred),
                "ROC-AUC": roc_auc_score(y_test, proba),
                "F1 (CV 5-fold)": cv_f1,
            })
    # Pembanding: selalu menebak kelas mayoritas (lulus)
    dummy = DummyClassifier(strategy="most_frequent").fit(X_train, y_train)
    dpred = dummy.predict(X_test)
    baseline = {
        "Akurasi": accuracy_score(y_test, dpred),
        "Presisi": precision_score(y_test, dpred, zero_division=0),
        "Recall": recall_score(y_test, dpred), "F1": f1_score(y_test, dpred),
        "ROC-AUC": 0.5,
        "F1 (CV 5-fold)": cross_val_score(
            DummyClassifier(strategy="most_frequent"), X_train, y_train,
            cv=cv, scoring="f1").mean(),
    }
    # Model terbaik dipilih dari F1 cross-validation pada data latih,
    # bukan dari data uji yang kecil (79 baris), agar tidak bias.
    results = pd.DataFrame(rows).sort_values(["F1 (CV 5-fold)", "F1"],
                                             ascending=False, ignore_index=True)
    best = results.iloc[0]
    return {"results": results, "fitted": fitted, "curves": curves, "cms": cms,
            "best_key": (best["Model"], best["Varian"]), "n_pca": n_pca,
            "baseline": baseline}


@st.cache_data(show_spinner="Menghitung kepentingan fitur...")
def feature_importance(include_grades: bool):
    exp = run_experiments(include_grades)
    pipe = exp["fitted"][exp["best_key"]]
    _, X_test, _, y_test = split_data(include_grades)
    res = permutation_importance(pipe, X_test, y_test, scoring="f1", n_repeats=15,
                                 random_state=RANDOM_STATE)
    return (pd.DataFrame({"Fitur": X_test.columns, "Penurunan F1": res.importances_mean})
            .sort_values("Penurunan F1", ascending=False, ignore_index=True))


def best_pipeline(include_grades: bool):
    exp = run_experiments(include_grades)
    return exp["fitted"][exp["best_key"]], exp["best_key"]
