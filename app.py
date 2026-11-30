import joblib, pandas as pd, streamlit as st
from preprocess import preprocess, preprocess_tokens

st.set_page_config(page_title="Sentimen Kebijakan TKA", page_icon="icon.png", layout="wide")
st.title("Analisis Sentimen Komentar terhadap Kebijakan TKA")
st.caption("Proyek Akhir Text Mining · TF-IDF + model machine learning klasik · data: komentar Instagram")

@st.cache_resource
def load_model():
    return joblib.load("model_klasik.joblib")

@st.cache_data
def load_data():
    return pd.read_csv("dataset_labeled.csv")

model = load_model()
tab1, tab2, tab3 = st.tabs(["Prediksi", "Dataset & EDA", "Hasil Model"])

with tab1:
    teks = st.text_area("Tulis komentar tentang TKA:", "Saya mendukung TKA, tetapi pelaksanaannya perlu diperbaiki", height=120)
    if st.button("Prediksi", type="primary"):
        clean = preprocess(teks)
        if not clean:
            st.warning("Teks kosong setelah preprocessing (hanya emoji/mention/angka?).")
        else:
            pred = model.predict([clean])[0]
            st.success(f"Prediksi sentimen: **{pred}**")
            st.write("Token hasil preprocessing:", preprocess_tokens(teks))

with tab2:
    df = load_data()
    c1, c2 = st.columns(2)
    c1.metric("Jumlah komentar", len(df))
    c2.metric("Rentang tanggal", f"{df.tanggal.min()} → {df.tanggal.max()}")
    st.bar_chart(df.label.value_counts())
    st.dataframe(df.sample(min(50, len(df)), random_state=1), use_container_width=True)

with tab3:
    try:
        st.dataframe(pd.read_csv("hasil_perbandingan.csv"), use_container_width=True)
    except FileNotFoundError:
        st.info("Letakkan hasil_perbandingan.csv (dari notebook) di folder yang sama.")
