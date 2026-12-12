import streamlit as st
import pandas as pd
import networkx as nx
import joblib
import math
import os
import urllib.request
import folium
from streamlit_folium import st_folium

st.set_page_config(page_title="Sistem Prediksi Gangguan & Rute Gardu Kendari", layout="wide")

# 1. Muat Model AI & Data Spasial Kendari
@st.cache_resource
def muat_sistem():
    artefak = joblib.load("model_gardu_kendari.pkl")
    base_url = "https://raw.githubusercontent.com/annisafitriaza07/prediksi-gangguan-gardu-kendari/main/"
    df_gardu = pd.read_csv(base_url + "titik_gardu_kendari.csv", sep=None, engine="python")
    
    file_peta = "peta_kendari.graphml"
    if not os.path.exists(file_peta):
        urllib.request.urlretrieve(base_url + file_peta, file_peta)
        
    G = nx.read_graphml(file_peta)
    for u, v, k, data in G.edges(keys=True, data=True):
        if "length" in data:
            data["length"] = float(data["length"])
    return artefak, df_gardu, G

artefak, df_gardu, G_kendari = muat_sistem()
lat_col = [c for c in df_gardu.columns if "lat" in c.lower()][0]
lon_col = [c for c in df_gardu.columns if "lon" in c.lower()][0]
nama_col = [c for c in df_gardu.columns if "nama" in c.lower() or "gardu" in c.lower()][0]

# Fungsi A*
def heuristik_haversine(u, v):
    lat1, lon1 = float(G_kendari.nodes[u]["y"]), float(G_kendari.nodes[u]["x"])
    lat2, lon2 = float(G_kendari.nodes[v]["y"]), float(G_kendari.nodes[v]["x"])
    R = 6371000
    phi1, phi2 = math.radians(lat1), math.radians(lat2)
    dphi, dlambda = math.radians(lat2 - lat1), math.radians(lon2 - lon1)
    a = math.sin(dphi / 2) ** 2 + math.cos(phi1) * math.cos(phi2) * math.sin(dlambda / 2) ** 2
    return 2 * R * math.atan2(math.sqrt(a), math.sqrt(1 - a))

def cari_node_terdekat(G, lat_t, lon_t):
    return min(G.nodes(data=True), key=lambda n: (float(n[1]["y"]) - lat_t) ** 2 + (float(n[1]["x"]) - lon_t) ** 2)[0]

# 2. Antarmuka Pengguna (Sidebar Input Sensor & Cuaca)
st.title("Sistem Cerdas Prediksi Gangguan Gardu & Optimasi Rute Teknisi (Kota Kendari)")
st.markdown("Integrasi **Machine Learning (LightGBM & MLP)** dan **Algoritma Pencarian Rute A***.")

with st.sidebar:
    st.header("1. Lokasi & Algoritma")
    pilihan_model = st.selectbox("Pilih Model AI", ["LightGBM (Akurasi 98.04%)", "Multilayer Perceptron / MLP (Akurasi 98.04%)"])
    posko_nama = st.selectbox("Titik Posko Teknisi", df_gardu[nama_col].tolist(), index=0)
    gardu_nama = st.selectbox("Gardu Tujuan Dipantau", df_gardu[nama_col].tolist(), index=2)

    st.header("2. Parameter Kelistrikan")
    voltage = st.slider("Tegangan / Voltage (V)", 1700.0, 2400.0, 2020.0)
    current = st.slider("Arus / Current (A)", 150.0, 300.0, 248.0)
    power_load = st.slider("Beban Daya / Power Load (MW)", 35.0, 65.0, 54.5)
    temp_trafo = st.slider("Suhu Transformator (°C)", 25.0, 105.0, 84.0)
    wind_speed = st.slider("Kecepatan Angin Lokal (km/h)", 0.0, 60.0, 12.0)

    st.header("3. Kondisi Gardu & Cuaca Kendari")
    weather_cond = st.selectbox("Kondisi Cuaca", list(artefak["encoders"]["Weather Condition"].classes_))
    maint_status = st.selectbox("Status Perawatan", list(artefak["encoders"]["Maintenance Status"].classes_))
    comp_health = st.selectbox("Kesehatan Komponen", list(artefak["encoders"]["Component Health"].classes_))
    suhu_kdi = st.number_input("Suhu Udara Kendari (°C)", 22.0, 38.0, 31.5)
    lembap_kdi = st.number_input("Kelembapan Kendari (%)", 50.0, 100.0, 78.0)
    hujan_kdi = st.number_input("Curah Hujan Kendari (mm)", 0.0, 100.0, 0.5)
    angin_kdi = st.number_input("Angin Harian Kendari (km/h)", 0.0, 50.0, 11.0)

# 3. Susun 14 Fitur Input Persis seperti Sel 3
rasio_beban_arus = power_load / (current + 1e-5)
selisih_suhu = temp_trafo - suhu_kdi

data_input = pd.DataFrame([{
    "Voltage (V)": voltage,
    "Current (A)": current,
    "Power Load (MW)": power_load,
    "Temperature (°C)": temp_trafo,
    "Wind Speed (km/h)": wind_speed,
    "Weather Condition": artefak["encoders"]["Weather Condition"].transform([weather_cond])[0],
    "Maintenance Status": artefak["encoders"]["Maintenance Status"].transform([maint_status])[0],
    "Component Health": artefak["encoders"]["Component Health"].transform([comp_health])[0],
    "Suhu_Udara_Kendari_C": suhu_kdi,
    "Kelembapan_Kendari_Pct": lembap_kdi,
    "Curah_Hujan_Kendari_mm": hujan_kdi,
    "Kecepatan_Angin_Kendari_kmh": angin_kdi,
    "Rasio_Beban_Arus": rasio_beban_arus,
    "Selisih_Suhu_Trafo_Lingkungan": selisih_suhu
}])[artefak["fitur_kolom"]]

# 4. Eksekusi Prediksi AI & Rute A*
model_aktif = artefak["model_lgbm"] if "LightGBM" in pilihan_model else artefak["model_mlp"]
pred_kode = model_aktif.predict(data_input)[0]
pred_proba = model_aktif.predict_proba(data_input)[0]
hasil_gangguan = artefak["le_target"].inverse_transform([pred_kode])[0]

posko_row = df_gardu[df_gardu[nama_col] == posko_nama].iloc[0]
gardu_row = df_gardu[df_gardu[nama_col] == gardu_nama].iloc[0]

node_awal = cari_node_terdekat(G_kendari, float(posko_row[lat_col]), float(posko_row[lon_col]))
node_tujuan = cari_node_terdekat(G_kendari, float(gardu_row[lat_col]), float(gardu_row[lon_col]))
rute_astar = nx.astar_path(G_kendari, node_awal, node_tujuan, heuristic=heuristik_haversine, weight="length")
jarak_km = nx.astar_path_length(G_kendari, node_awal, node_tujuan, heuristic=heuristik_haversine, weight="length") / 1000
waktu_menit = (jarak_km / 40.0) * 60

# 5. Tampilkan Hasil & Peta Interaktif
col1, col2, col3 = st.columns(3)
col1.metric("Prediksi Jenis Gangguan", hasil_gangguan, f"Keyakinan: {max(pred_proba)*100:.1f}%")
col2.metric("Jarak Rute Tercepat (A*)", f"{jarak_km:.2f} km", f"{len(rute_astar)} persimpangan")
col3.metric("Estimasi Waktu Tiba Tim", f"{waktu_menit:.1f} menit", "Kecepatan rata-rata 40 km/jam")

koordinat_rute = [[float(G_kendari.nodes[n]["y"]), float(G_kendari.nodes[n]["x"])] for n in rute_astar]
peta = folium.Map(location=[float(gardu_row[lat_col]), float(gardu_row[lon_col])], zoom_start=13)
folium.Marker([float(posko_row[lat_col]), float(posko_row[lon_col])], popup=f"Posko: {posko_nama}", icon=folium.Icon(color="green")).add_to(peta)
folium.Marker([float(gardu_row[lat_col]), float(gardu_row[lon_col])], popup=f"Gardu: {gardu_nama} ({hasil_gangguan})", icon=folium.Icon(color="red")).add_to(peta)
folium.PolyLine(koordinat_rute, color="blue", weight=5, opacity=0.8).add_to(peta)

st.subheader("Visualisasi Jalur Respons Cepat Teknisi (Peta Kota Kendari)")
st_folium(peta, width=1100, height=450)