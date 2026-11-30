# Analisis Sentimen Kebijakan Tes Kemampuan Akademik (TKA)

Proyek akhir Text Mining yang membandingkan performa algoritma Machine Learning klasik dan model Transformer dalam mengklasifikasikan sentimen masyarakat terhadap kebijakan Tes Kemampuan Akademik (TKA) berdasarkan komentar Instagram.

## Deskripsi Proyek

Penelitian ini menggunakan **1.107 komentar Instagram** yang diklasifikasikan ke dalam tiga kategori sentimen:

- **Positif:** Mendukung kebijakan TKA.
- **Negatif:** Menolak atau mengkritik kebijakan TKA.
- **Netral:** Berisi informasi atau pertanyaan tanpa dukungan maupun penolakan yang jelas.

## Model yang Digunakan

Empat model diuji dan dibandingkan:

1. Multinomial Naive Bayes
2. Logistic Regression
3. Support Vector Machine (SVM)
4. IndoBERTweet

## Dataset

Dataset dikumpulkan secara mandiri dari tiga konten Instagram yang membahas kebijakan TKA:

1. [Postingan Instagram 1](https://www.instagram.com/p/DdOPmRbFHGb/)
2. [Instagram Reels](https://www.instagram.com/reel/Dei6B8dvwHI/)
3. [Postingan Instagram 2](https://www.instagram.com/p/DfHqQIPEmGc/)

Jumlah data setelah proses pembersihan adalah **1.107 komentar**, dengan distribusi:

| Label | Jumlah | Persentase |
|---|---:|---:|
| Netral | 502 | 45,3% |
| Negatif | 459 | 41,5% |
| Positif | 146 | 13,2% |
| **Total** | **1.107** | **100%** |

## Metodologi

Tahapan penelitian meliputi:

1. Pengumpulan data komentar Instagram.
2. Pelabelan sentimen.
3. Pembersihan dan preprocessing data.
4. Exploratory Data Analysis (EDA).
5. Pembagian dataset menjadi data latih, validasi, dan uji.
6. Pelatihan model Machine Learning dan Transformer.
7. Evaluasi performa model.
8. Analisis kesalahan prediksi (*Error Analysis*).
9. Deployment aplikasi web.

## Hasil Perbandingan Model

Evaluasi dilakukan menggunakan data uji sebanyak **167 komentar** dengan metrik F1-score macro.

| Model | Accuracy | F1-score |
|---|---:|---:|
| Naive Bayes | 0,497 | 0,472 |
| Logistic Regression | 0,617 | 0,587 |
| SVM (LinearSVC) | 0,647 | 0,616 |
| IndoBERTweet | **0,677** | **0,675** |

IndoBERTweet memperoleh performa terbaik dengan F1-score macro sebesar **0,675**. Namun, keunggulannya terhadap SVM masih relatif terbatas dan belum diuji secara statistik.

## Teknologi yang Digunakan

- Python
- Google Colab
- Pandas
- Scikit-learn
- Sastrawi
- Hugging Face Transformers
- IndoBERTweet
- Streamlit

## Demo Aplikasi

Aplikasi web dikembangkan menggunakan Streamlit untuk melakukan prediksi sentimen terhadap komentar baru.

**[Buka Aplikasi Analisis Sentimen TKA](https://sentimentka-piwiw.streamlit.app/)**

Aplikasi menggunakan model SVM sebagai model prediksi karena IndoBERTweet membutuhkan sumber daya komputasi yang lebih besar untuk dijalankan pada layanan hosting gratis.

## Catatan

Penelitian ini memiliki keterbatasan, antara lain jumlah data yang relatif kecil, ketidakseimbangan distribusi kelas, serta kemungkinan kesalahan pada sebagian label dataset.

---

**Proyek Akhir Mata Kuliah Text Mining**
