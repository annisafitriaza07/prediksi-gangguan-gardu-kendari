# Sistem Cerdas Prediksi Gangguan Gardu Listrik dan Optimasi Rute Teknisi (Kota Kendari)

Repositori ini berisi kode sumber, dataset terkalibrasi, model terlatih, dan antarmuka aplikasi web untuk Proyek Final (UAS) Mata Kuliah **Kecerdasan Buatan (EEA63032)**, Program Studi S1 Teknik Informatika, Fakultas Teknik, Universitas Halu Oleo.

**Identitas Pengembang:**
* **Nama:** Annisa Fitria Zahra Amir
* **NIM:** E1E125005
* **Kelas:** C (Angkatan 2025)
* **Dosen Pengampu:** Rizal Adi Saputra, S.T., M.Kom.

---

## 1. Ringkasan Proyek & Arsitektur Sistem
Sistem ini mengintegrasikan **Machine Learning** dan **Algoritma Pencarian AI Klasik** untuk mempercepat penanganan gangguan distribusi tenaga listrik di Kota Kendari:
1. **Klasifikasi Jenis Gangguan (Machine Learning):** Membandingkan **LightGBM** dan **Multilayer Perceptron (MLP)** untuk mengklasifikasikan tiga jenis gangguan utama (*Overheating*, *Line Breakage*, dan *Transformer Failure*) berdasarkan 14 fitur kelistrikan, kondisi komponen, parameter cuaca lokal Kota Kendari, serta fitur rekayasa berbasis fisika (*Hukum Joule*). Kedua model mencapai akurasi uji sebesar **98,04%**.
2. **Optimasi Rute Respons Cepat Teknisi (AI Klasik - Algoritma A\*):** Menghubungkan hasil prediksi jenis gangguan dengan lokasi koordinat gardu bermasalah, lalu menghitung jalur jalan raya terpendek dari Posko PLN menuju lokasi gardu menggunakan **Algoritma A\*** dengan fungsi heuristik jarak **Haversine**.
3. **Antarmuka Interaktif (Streamlit):** Aplikasi web (`app.py`) yang memungkinkan simulasi parameter sensor dan cuaca secara *real-time* beserta visualisasi rute pada peta interaktif Kota Kendari.

---

## 2. Struktur File Repositori
* `E1E125005_Annisa_Fitria_Zahra_Amir_KB_UAS.ipynb` : Notebook Google Colab berisi alur lengkap Tahap 1–5 (EDA, Preprocessing & Kalibrasi Fisika, Pelatihan & Evaluasi LightGBM vs MLP, serta Integrasi Rute A\*).
* `app.py` : Kode aplikasi web interaktif berbasis Streamlit dan Folium.
* `model_gardu_kendari.pkl` : Artefak model terlatih (`model_lgbm`, `model_mlp`, `LabelEncoder`, dan daftar fitur).
* `fault_data.csv` : Dataset awal parameter kelistrikan dan jenis gangguan gardu.
* `cuaca_harian_kendari_2024_2026.csv` : Data meteorologi harian Kota Kendari (suhu, kelembapan, curah hujan, kecepatan angin).
* `titik_gardu_kendari.csv` : Data koordinat geografis (Latitude & Longitude) posko dan gardu distribusi di Kota Kendari.
* `peta_kendari.graphml` : Graf jaringan jalan raya Kota Kendari untuk eksekusi pencarian rute A\*.

---

## 3. Cara Menjalankan Aplikasi Web Lokal (Streamlit)
Pastikan Python 3.10+ telah terinstal di perangkat Anda, lalu jalankan langkah berikut melalui terminal pada folder proyek:

1. **Instal pustaka yang dibutuhkan:**
   ```bash
   python -m pip install streamlit lightgbm scikit-learn networkx folium streamlit-folium joblib pandas numpy