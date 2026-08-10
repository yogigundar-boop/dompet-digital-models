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
from sklearn.naive_bayes import MultinomialNB

st.set_page_config(
    page_title="Analisis Sentimen Dompet Digital",
    page_icon="💳",
    layout="centered"
)

# Kata yang WAJIB tidak dibuang walau ada di stopword NLTK
KATA_PENTING = {
    "tidak", "tak", "bukan", "jangan", "belum", "tanpa", "tiada",
    "gagal", "bisa", "bisa", "susah", "sulit", "lambat", "lama",
    "buruk", "jelek", "rusak", "error", "eror", "lemot", "hilang",
    "kecewa", "kesal", "marah", "sedih", "bohong", "tipu", "bohong",
    "bagus", "baik", "cepat", "mudah", "aman", "nyaman", "senang",
    "puas", "berhasil", "sukses", "lancar", "mantap",
}

@st.cache_resource(show_spinner="⚙️ Melatih model... (hanya sekali)")
def load_model():

    # 1. Load dataset
    df = pd.read_csv("Hasil_Labelling_Balanced.csv")
    df = df.dropna(subset=["hasil_preprocessing", "Sentimen"])
    df = df[df["hasil_preprocessing"].str.strip().str.len() > 0].copy()

    X = df["hasil_preprocessing"].astype(str)
    y = df["Sentimen"]

    # 2. Kamus normalisasi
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

    # 3. Stopword — keluarkan kata penting dari daftar
    base_stop = set(stopwords.words("indonesian")) | {
        "ya", "iya", "sih", "deh", "nih", "loh", "kok", "dong",
        "ok", "oke", "cs", "nya", "si", "bang", "kak", "mas", "mbak",
        "gopay", "ovo", "dana", "aplikasi", "app", "apk"
    }
    stop_words = base_stop - KATA_PENTING  # kata penting dikecualikan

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
        return " ".join([w for w in text.split() if w not in stop_words and len(w) > 1])

    def preprocess(text):
        return hapus_sw(norm(cleaning(text).lower()))

    # 4. Train TF-IDF + SVM + NB
    tfidf = TfidfVectorizer(
        max_features=10000, ngram_range=(1, 3),
        sublinear_tf=True, min_df=2, max_df=0.95
    )
    X_tfidf = tfidf.fit_transform(X)

    svm = LinearSVC(C=1.0, class_weight="balanced", max_iter=3000, random_state=42)
    svm.fit(X_tfidf, y)

    nb = MultinomialNB()
    nb.fit(X_tfidf, y)

    return tfidf, svm, nb, preprocess, {
        "positif": int((y == "Positif").sum()),
        "negatif": int((y == "Negatif").sum())
    }


# ─────────────────────────────────────────────
# UI
# ─────────────────────────────────────────────
st.title("💳 Analisis Sentimen Ulasan Dompet Digital")
st.caption("GoPay · OVO · Dana — SVM + TF-IDF, labeling InSet Lexicon")

try:
    tfidf, svm_model, nb_model, preprocess_fn, stats = load_model()
    st.success(
        f"✅ Model siap! Data latih: **{stats['positif'] + stats['negatif']} ulasan** "
        f"({stats['positif']} positif · {stats['negatif']} negatif)"
    )
except Exception as e:
    st.error(f"❌ Gagal memuat model: {e}")
    st.stop()

st.divider()

model_pilihan = st.radio(
    "Pilih model:",
    ["Naive Bayes", "SVM", "Keduanya"],
    horizontal=True,
    index=1
)

ulasan_input = st.text_area(
    "Teks ulasan:",
    placeholder='Contoh: "Transfer selalu gagal, aplikasinya sering error"',
    height=120
)

if st.button("🔍 Prediksi", use_container_width=True, type="primary"):
    if not ulasan_input.strip():
        st.warning("Masukkan ulasan terlebih dahulu.")
    else:
        bersih = preprocess_fn(ulasan_input)
        vec = tfidf.transform([bersih])

        st.markdown("**Hasil:**")

        if model_pilihan == "SVM":
            hasil = svm_model.predict(vec)[0]
            warna = "🟢" if hasil == "Positif" else "🔴"
            st.markdown(f"### {warna} SVM: **{hasil}**")

        elif model_pilihan == "Naive Bayes":
            hasil = nb_model.predict(vec)[0]
            warna = "🟢" if hasil == "Positif" else "🔴"
            st.markdown(f"### {warna} Naive Bayes: **{hasil}**")

        else:  # Keduanya
            hasil_svm = svm_model.predict(vec)[0]
            hasil_nb  = nb_model.predict(vec)[0]
            col1, col2 = st.columns(2)
            with col1:
                warna = "🟢" if hasil_svm == "Positif" else "🔴"
                st.metric("SVM", f"{warna} {hasil_svm}")
            with col2:
                warna = "🟢" if hasil_nb == "Positif" else "🔴"
                st.metric("Naive Bayes", f"{warna} {hasil_nb}")

        with st.expander("Lihat teks setelah preprocessing"):
            st.code(bersih if bersih else "(teks kosong setelah preprocessing)")
