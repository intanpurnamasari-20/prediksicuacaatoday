# App.py
import streamlit as st
import xarray as xr
import pandas as pd
import numpy as np
import plotly.express as px
from sklearn.preprocessing import StandardScaler
from minisom import MiniSom
import matplotlib.pyplot as plt

st.set_page_config(layout="wide")
st.title("🌧️ Prediksi / Analisis Curah Hujan dengan SOM")

# ---------------- Helper functions ----------------
def pick_coord_names(ds):
    lat_candidates = ["lat", "latitude", "Latitude", "LAT", "y"]
    lon_candidates = ["lon", "longitude", "Longitude", "LON", "x"]

    lat_name = None
    lon_name = None
    for name in ds.coords:
        if name in lat_candidates:
            lat_name = name
        if name in lon_candidates:
            lon_name = name
    return lat_name, lon_name

def pick_time_name(ds):
    time_candidates = ["time", "Time", "TIME"]
    for name in ds.coords:
        if name in time_candidates:
            return name
    # sometimes time is a dimension but not coord
    for name in ds.dims:
        if name in time_candidates:
            return name
    return None

def pick_precip_var(ds):
    # daftar kandidat nama variabel curah hujan yang umum
    candidates = ["precipitation", "precip", "pr", "tp", "rain", "rainfall", "total_precipitation"]
    for c in candidates:
        if c in ds.data_vars:
            return c
    # fallback: pakai variabel pertama jika user setuju nanti
    if len(ds.data_vars) > 0:
        return list(ds.data_vars)[0]
    return None

def ds_to_matrix(var_da, time_dim, lat_dim, lon_dim):
    """
    Mengubah DataArray dengan dims (time, lat, lon) menjadi matrix 2D:
    shape = (n_time, n_points) di mana n_points = n_lat*n_lon
    Mengisi missing value dengan mean kolom.
    """
    arr = var_da.values
    # handle possible order of dims
    # ensure arr shape order time,lat,lon
    dims = var_da.dims
    # reorder if necessary
    if dims[0] != time_dim:
        arr = np.moveaxis(arr, var_da.get_axis_num(time_dim), 0)
    # after that, try to find lat/lon axes
    # assume arr now is (time, lat, lon) or (time, y, x)
    if arr.ndim != 3:
        raise ValueError("Data variabel tidak berformat (time, lat, lon). Saat ini ndim != 3")
    n_time, n_lat, n_lon = arr.shape
    mat = arr.reshape(n_time, n_lat * n_lon)
    # replace nan by column mean
    col_mean = np.nanmean(mat, axis=0)
    inds = np.where(np.isnan(mat))
    if inds[0].size > 0:
        mat[inds] = np.take(col_mean, inds[1])
    return mat, n_time, n_lat, n_lon

# ---------------- UI Upload ----------------
uploaded_file = st.file_uploader("Upload file NetCDF (.nc) — biasanya dataset waktu x lat x lon", type=["nc"])
if uploaded_file is None:
    st.info("Silakan upload file NetCDF (.nc). Contoh dataset: curah hujan model atau reanalysis.")
    st.stop()

try:
    ds = xr.open_dataset(uploaded_file, engine="netcdf4")
except Exception as e:
    st.error(f"Gagal membuka file NetCDF: {e}")
    st.stop()

st.success("File NetCDF berhasil dibuka.")
st.write("Isi dataset (ringkasan):")
st.write(ds)

# ---------------- Pilih variable & koordinat ----------------
precip_var = pick_precip_var(ds)
lat_name, lon_name = pick_coord_names(ds)
time_name = pick_time_name(ds)

col1, col2, col3 = st.columns([1,1,1])
with col1:
    var_choice = st.selectbox("Pilih variabel curah hujan (atau variabel lain)", options=list(ds.data_vars), index=list(ds.data_vars).index(precip_var) if precip_var else 0)
with col2:
    lat_choice = st.selectbox("Pilih koordinat latitude", options=[c for c in ds.coords], index=[c for c in ds.coords].index(lat_name) if lat_name in ds.coords else 0)
with col3:
    lon_choice = st.selectbox("Pilih koordinat longitude", options=[c for c in ds.coords], index=[c for c in ds.coords].index(lon_name) if lon_name in ds.coords else 0)

if time_name is None:
    st.warning("Dataset tidak menemukan koordinat waktu otomatis. Jika data tidak ber-waktu, SOM akan diproses pada dimensi yang tersedia.")
    time_name = st.selectbox("Pilih dim waktu (jika ada)", options=[d for d in ds.dims] + [None])
else:
    st.write(f"Koordinat waktu terdeteksi: **{time_name}**")

# Ambil DataArray
var_da = ds[var_choice]

# Pastikan dims mengandung time, lat, lon
dims = var_da.dims
st.write("Dims variabel:", dims)

# Jika dims tidak termasuk time, lat, lon, user harus memilih strategi
# Kita asumsikan ada axis time + 2D spatial
if len(dims) < 3:
    st.warning("Variabel ini tidak punya dimensi (time, lat, lon) yang jelas. Aplikasi mengharapkan 3-dimensi. Coba dataset lain atau ubah variabel.")
    st.stop()

# Reorder dims to time,lat,lon by user selected coords
# We'll find axis names
# Find time dim name:
if time_name not in dims:
    # try to guess first dim as time
    time_dim = dims[0]
else:
    time_dim = time_name

lat_dim = lat_choice
lon_dim = lon_choice

# Reorder to (time, lat, lon)
try:
    var_da_re = var_da.transpose(time_dim, lat_dim, lon_dim)
except Exception as e:
    st.error(f"Gagal reorder dims ke (time,lat,lon): {e}")
    st.stop()

# ---------------- Pilihan preprocessing ----------------
st.markdown("### Preprocessing")
agg_option = st.selectbox("Bagaimana menyiapkan data untuk SOM?", options=[
    "Setiap timestep jadi sample (time as sample) — cocok jika dataset ber-waktu",
    "Rata-rata spasial & gunakan time series (mengurangi dimensi)",
])
n_train = st.slider("Ukuran SOM (grid) — pilih lebar", min_value=5, max_value=30, value=10)
som_rows = n_train
som_cols = n_train

# Konversi ke matriks (n_time, n_points)
try:
    mat, n_time, n_lat, n_lon = ds_to_matrix(var_da_re, time_dim, lat_dim, lon_dim)
except Exception as e:
    st.error(f"Gagal ubah data ke matriks: {e}")
    st.stop()

st.write(f"Data disiapkan: n_time={n_time}, grid={n_lat}x{n_lon} -> features per sample = {n_lat*n_lon}")

if agg_option.startswith("Rata-rata"):
    # gunakan mean spatial -> series per time (scalar per time) -> tidak cocok untuk SOM 2D grid => just show timeseries
    series = mat.mean(axis=1)
    fig_ts = px.line(x=np.arange(len(series)), y=series, labels={"x":"time index","y":var_choice}, title="Rata-rata Spasial per Timestep")
    st.plotly_chart(fig_ts, use_container_width=True)
    st.info("Karena data sudah dirata-rata spasial, SOM 2D tidak cocok. Anda bisa gunakan clustering 1D atau metode lain.")
    st.stop()

# Jika setiap timestep jadi sample -> shape (n_time, n_points)
X = mat  # (samples, features)

# Standardize features (very important)
scaler = StandardScaler()
Xs = scaler.fit_transform(X)

st.write("Siap melatih SOM. Ukuran data (samples, features):", Xs.shape)

# ---------------- Latih SOM ----------------
with st.spinner("Melatih SOM — ini mungkin butuh beberapa detik..."):
    som = MiniSom(som_rows, som_cols, Xs.shape[1], sigma=1.0, learning_rate=0.5, neighborhood_function='gaussian', random_seed=42)
    som.random_weights_init(Xs)
    som.train_random(Xs, 1000)  # epoch sederhana; sesuaikan jika perlu

st.success("SOM selesai dilatih.")

# ---------------- Mapping time ke nodes ----------------
winner_nodes = np.array([som.winner(x) for x in Xs])  # list of (r,c)
# convert to single label index
labels = np.array([r * som_cols + c for r, c in winner_nodes])

# show U-matrix (distance map)
umatrix = som.distance_map()
fig1, ax1 = plt.subplots(figsize=(6,5))
im = ax1.imshow(umatrix.T, origin='lower')
ax1.set_title("U-Matrix (distance map) SOM")
plt.colorbar(im, ax=ax1)
st.pyplot(fig1)

# show distribution of samples over SOM nodes
counts = pd.Series(labels).value_counts().sort_index()
counts = counts.reindex(range(som_rows*som_cols), fill_value=0)
fig2 = px.bar(x=counts.index, y=counts.values, labels={"x":"node index", "y":"counts"}, title="Jumlah timestep per node")
st.plotly_chart(fig2, use_container_width=True)

# ---------------- Visualisasi peta cluster untuk timestep terpilih ----------------
st.markdown("### Visualisasi cluster untuk timestep terpilih")

t_idx = st.slider("Pilih timestep index", min_value=0, max_value=n_time-1, value=0)
node_for_t = labels[t_idx]
r_t, c_t = divmod(node_for_t, som_cols)
st.write(f"Timestep {t_idx} -> node (row,col)=({r_t},{c_t}), node_index={node_for_t}")

# buat DataFrame lat, lon, value untuk timestep t
vals_t = X[t_idx].reshape(n_lat, n_lon)  # original values (unscaled)
# Ambil arrays lat & lon coordinates
lats = ds[lat_dim].values
lons = ds[lon_dim].values

# jika lat/lon 1D
if lats.ndim == 1 and lons.ndim == 1:
    lon_grid, lat_grid = np.meshgrid(lons, lats)
else:
    # jika 2D coords
    lat_grid = ds[lat_dim].values
    lon_grid = ds[lon_dim].values

df_map = pd.DataFrame({
    "lat": lat_grid.flatten(),
    "lon": lon_grid.flatten(),
    var_choice: vals_t.flatten(),
    "node": labels[t_idx]  # same node for whole grid? careful: currently labels are per timestep, not per gridpoint
})

# Note: labels currently assign each timestep to a node. Jika ingin cluster per lokasi, SOM perlu dilatih dengan sampel = lokasi (features = waktu).
# Untuk sekarang kita visualisasikan nilai variabel dan beri warna node timestep.
fig_map = px.scatter(df_map, x="lon", y="lat", color=var_choice, size_max=6,
                     title=f"Sebaran {var_choice} pada timestep {t_idx} (node {node_for_t})",
                     labels={"lon":"Longitude", "lat":"Latitude"})
st.plotly_chart(fig_map, use_container_width=True)

st.markdown("""
**Catatan penting:**  
- Implementasi di atas melakukan **SOM pada setiap timestep sebagai satu sample**, di mana setiap sample berisi **seluruh grid (flatten)**.  
- Jadi satu timestep dipetakan ke satu node SOM — ini cocok jika tujuanmu adalah **mengenali pola spasial berbeda antar timestep** (mis. pola hujan berbeda).
- Jika tujuanmu adalah **mengelompokkan lokasi** (setiap gridpoint), maka harus melatih SOM dengan sampel = lokasi dan fitur = time-series per lokasi (ubah bentuk input).
""")
