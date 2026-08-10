import streamlit as st
import re
import requests
import pandas as pd
import nltk

nltk.download('stopwords', quiet=True)

from io import BytesIO
from nltk.corpus import stopwords
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC

st.set_page_config(
    page_title="Analisis Sentimen Dompet Digital",
    page_icon="💳",
    layout="centered"
)

@st.cache_resource(show_spinner="⚙️ Melatih model... (hanya sekali)")
def load_model():

    # 1. Load dataset langsung dari repo
    df = pd.read_csv("Hasil_Labelling_Balanced.csv")
    df = df.dropna(subset=["hasil_preprocessing", "Sentimen"])
    df = df[df["hasil_preprocessing"].str.strip().str.len() > 0].copy()

    X = df["hasil_preprocessing"].astype(str)
    y = df["Sentimen"]

    # 2. Kamus normalisasi (untuk preprocessing input user)
    url_kamus = "https://github.com/analysisdatasentiment/kamus_kata_baku/raw/main/kamuskatabaku.xlsx"
    resp = requests.get(url_kamus, timeout=30)
    kamus_df = pd.read_excel(BytesIO(resp.content))
    kamus_dict = dict(zip(
        kamus_df.iloc[:, 0].astype(str).str.lower(),
        kamus_df.iloc[:, 1].astype(str).str.lower()
    ))
    kamus_dict.update({
        "apk": "aplikasi", "app": "aplikasi", "hp": "handphone",
        "tf": "transfer", "wd": "tarik tunai", "topup": "isi saldo",
        "trx": "transaksi", "eror": "error", "lemot": "lambat",
        "gg": "gagal", "gk": "tidak", "ga": "tidak", "gak": "tidak",
        "tdk": "tidak", "bgt": "banget", "yg": "yang", "dgn": "dengan",
        "utk": "untuk", "krn": "karena", "udh": "sudah", "udah": "sudah",
        "msh": "masih", "blm": "belum", "sdh": "sudah", "mnt": "menit",
        "sgt": "sangat", "bkn": "bukan", "emg": "memang", "bngt": "banget",
        "mantap": "bagus", "mantul": "bagus", "gacor": "bagus",
        "parah": "buruk", "zonk": "buruk", "nyebelin": "menjengkelkan",
    })

    stop_words = set(stopwords.words("indonesian")) | {
        "ya", "iya", "sih", "deh", "nih", "loh", "kok", "dong",
        "ok", "oke", "cs", "nya", "si", "bang", "kak", "mas", "mbak",
        "gopay", "ovo", "dana", "aplikasi", "app", "apk"
    }

    def cleaning(text):
        if not isinstance(text, str):
            return ""
        text = re.sub(r"https?://\S+|www\.\S+", "", text)
        text = re.sub(r"<.*?>", "", text)
        text = re.sub(r"[^\x00-\x7F]+", " ", text)
        text = re.sub(r"[^a-zA-Z0-9\s]", " ", text)
        text = re.sub(r"\d+", "", text)
        return re.sub(r"\s+", " ", text).strip()

    def norm(text):
        if not isinstance(text, str):
            return ""
        return " ".join([kamus_dict.get(w, w) for w in text.split()])

    def hapus_sw(text):
        if not isinstance(text, str):
            return ""
        return " ".join([w for w in text.split() if w not in stop_words and len(w) > 2])

    def preprocess(text):
        return hapus_sw(norm(cleaning(text).lower()))

    # 3. Train TF-IDF + SVM
    tfidf = TfidfVectorizer(
        max_features=10000, ngram_range=(1, 3),
        sublinear_tf=True, min_df=2, max_df=0.95
    )
    X_tfidf = tfidf.fit_transform(X)

    svm = LinearSVC(C=1.0, class_weight="balanced", max_iter=3000, random_state=42)
    svm.fit(X_tfidf, y)

    return tfidf, svm, preprocess, {
        "positif": int((y == "Positif").sum()),
        "negatif": int((y == "Negatif").sum())
    }


# ─────────────────────────────────────────────
# UI
# ─────────────────────────────────────────────
st.title("💳 Analisis Sentimen Ulasan Dompet Digital")
st.caption("GoPay · OVO · Dana — SVM + TF-IDF, labeling InSet Lexicon")

try:
    tfidf, svm_model, preprocess_fn, stats = load_model()
    st.success(
        f"✅ Model siap! Data latih: **{stats['positif'] + stats['negatif']} ulasan** "
        f"({stats['positif']} positif · {stats['negatif']} negatif)"
    )
except Exception as e:
    st.error(f"❌ Gagal memuat model: {e}")
    st.stop()

st.divider()

ulasan_input = st.text_area(
    "Masukkan ulasan dompet digital:",
    placeholder='Contoh: "Transfer selalu gagal, aplikasinya sering error"',
    height=120
)

if st.button("🔍 Analisis Sentimen", use_container_width=True):
    if not ulasan_input.strip():
        st.warning("Masukkan ulasan terlebih dahulu.")
    else:
        bersih = preprocess_fn(ulasan_input)
        vec = tfidf.transform([bersih])
        hasil = svm_model.predict(vec)[0]

        if hasil == "Positif":
            st.success(f"### 😊 Sentimen: **{hasil}**")
        else:
            st.error(f"### 😞 Sentimen: **{hasil}**")

        with st.expander("Lihat teks setelah preprocessing"):
            st.code(bersih if bersih else "(teks kosong setelah preprocessing)")
