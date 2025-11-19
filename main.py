# 1. Import tools
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')  # Non-interactive backend
import matplotlib.pyplot as plt
import seaborn as sns
from kmodes.kmodes import KModes
from sklearn.metrics import silhouette_score
import warnings
import os
warnings.filterwarnings('ignore')

# Buat folder untuk menyimpan gambar
if not os.path.exists('hasil_visualisasi'):
    os.makedirs('hasil_visualisasi')
print("Folder 'hasil_visualisasi' siap untuk menyimpan grafik\n")

# 2. Import data
df = pd.read_csv('adult.csv')
print("Dataset berhasil dimuat!")
print("\nBeberapa baris pertama data:")
print(df.head())

# 3. Amati bentuk data
print("\n" + "="*50)
print("BENTUK DATA")
print("="*50)
print(f"Jumlah baris dan kolom: {df.shape}")
print(f"Kolom-kolom: {df.columns.tolist()}")

# 4. Melihat ringkasan statistik deskriptif dari DataFrame
print("\n" + "="*50)
print("STATISTIK DESKRIPTIF")
print("="*50)
print(df.describe(include='all'))

# 5. Cek null data
print("\n" + "="*50)
print("CEK MISSING VALUES")
print("="*50)
print(df.isnull().sum())
print(f"\nTotal missing values: {df.isnull().sum().sum()}")

# 6. Cek outlier untuk kolom numerik (jika ada)
print("\n" + "="*50)
print("CEK OUTLIER (Kolom Numerik)")
print("="*50)
numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
if len(numeric_cols) > 0:
    for col in numeric_cols:
        Q1 = df[col].quantile(0.25)
        Q3 = df[col].quantile(0.75)
        IQR = Q3 - Q1
        outliers = df[(df[col] < Q1 - 1.5*IQR) | (df[col] > Q3 + 1.5*IQR)]
        print(f"{col}: {len(outliers)} outliers")
else:
    print("Tidak ada kolom numerik dalam dataset")

# 7. Visualisasi distribusi fitur kategorikal - DIPERBAIKI
print("\n" + "="*50)
print("VISUALISASI DATA KATEGORIKAL")
print("="*50)

categorical_cols = df.select_dtypes(include=['object']).columns.tolist()
categorical_cols = categorical_cols[:6]  # Ambil maksimal 6 kolom

if len(categorical_cols) > 0:
    plt.style.use('seaborn-v0_8-darkgrid')
    n_cols = 3
    n_rows = (len(categorical_cols) + n_cols - 1) // n_cols
    
    fig = plt.figure(figsize=(18, 6*n_rows))
    
    for i, col in enumerate(categorical_cols, 1):
        ax = plt.subplot(n_rows, n_cols, i)
        
        # Hitung frekuensi dan ambil top 10 kategori
        value_counts = df[col].value_counts().head(10)
        
        # Buat bar plot
        bars = ax.bar(range(len(value_counts)), value_counts.values, 
                      color='skyblue', edgecolor='black', linewidth=1.5)
        
        # Set judul dan label
        ax.set_title(f'Distribusi {col}', fontsize=14, fontweight='bold', pad=15)
        ax.set_xlabel(col, fontsize=11, fontweight='bold')
        ax.set_ylabel('Frekuensi', fontsize=11, fontweight='bold')
        
        # Perbaiki label x-axis agar tidak bertumpuk
        ax.set_xticks(range(len(value_counts)))
        ax.set_xticklabels(value_counts.index, rotation=45, ha='right', fontsize=9)
        
        # Tambahkan nilai di atas bar
        for bar in bars:
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height,
                   f'{int(height)}',
                   ha='center', va='bottom', fontsize=8)
        
        # Grid untuk memudahkan pembacaan
        ax.grid(axis='y', alpha=0.3, linestyle='--')
        ax.set_axisbelow(True)
    
    plt.tight_layout(pad=3.0)
    
    # Simpan gambar
    plt.savefig('hasil_visualisasi/01_distribusi_kategorikal.png', 
                dpi=300, bbox_inches='tight')
    print("✓ Grafik distribusi kategorikal disimpan: '01_distribusi_kategorikal.png'")
    plt.close()

# 8. Preprocessing untuk K-Modes
print("\n" + "="*50)
print("PREPROCESSING DATA")
print("="*50)

categorical_features = df.select_dtypes(include=['object']).columns.tolist()
print(f"Fitur kategorikal yang digunakan: {categorical_features}")

X_categorical = df[categorical_features].copy()
X_categorical = X_categorical.fillna('Unknown')

print(f"\nShape data untuk clustering: {X_categorical.shape}")

# 9. Elbow Method - DIPERBAIKI
print("\n" + "="*50)
print("ELBOW METHOD - MENCARI K OPTIMAL")
print("="*50)

cost = []
K_range = range(2, 11)

for k in K_range:
    print(f"Menghitung cost untuk k={k}...")
    kmodes_model = KModes(n_clusters=k, init='Huang', n_init=5, verbose=0, random_state=111)
    kmodes_model.fit(X_categorical)
    cost.append(kmodes_model.cost_)

# Plot Elbow Method - LEBIH RAPI
fig, ax = plt.subplots(figsize=(12, 7))

# Plot garis dan marker
ax.plot(K_range, cost, 'o-', linewidth=3, markersize=12, 
        color='#2E86AB', markerfacecolor='#A23B72', 
        markeredgecolor='white', markeredgewidth=2)

# Styling
ax.set_xlabel('Jumlah Cluster (k)', fontsize=14, fontweight='bold')
ax.set_ylabel('Cost', fontsize=14, fontweight='bold')
ax.set_title('Elbow Method untuk Menentukan K Optimal', 
             fontsize=16, fontweight='bold', pad=20)

# Grid dan ticks
ax.grid(True, alpha=0.3, linestyle='--', linewidth=1)
ax.set_xticks(K_range)
ax.tick_params(axis='both', labelsize=11)

# Tambahkan nilai cost di setiap titik
for k, c in zip(K_range, cost):
    ax.annotate(f'{c:.0f}', 
               xy=(k, c), 
               xytext=(0, 10),
               textcoords='offset points',
               ha='center',
               fontsize=9,
               bbox=dict(boxstyle='round,pad=0.3', facecolor='yellow', alpha=0.7))

plt.tight_layout()

# Simpan gambar
plt.savefig('hasil_visualisasi/02_elbow_method.png', 
            dpi=300, bbox_inches='tight')
print("\n✓ Grafik Elbow Method disimpan: '02_elbow_method.png'")
plt.close()

print("\nCost untuk setiap k:")
for k, c in zip(K_range, cost):
    print(f"k={k}: Cost={c:.2f}")

# 10. Membangun K-Modes dengan k optimal
print("\n" + "="*50)
print("MEMBANGUN MODEL K-MODES")
print("="*50)

k_optimal = 5  # Sesuaikan dengan hasil elbow method
print(f"Menggunakan k = {k_optimal}")

kmodes_final = KModes(n_clusters=k_optimal, init='Huang', n_init=10, verbose=1, random_state=111)
clusters = kmodes_final.fit_predict(X_categorical)

df['Cluster'] = clusters

print(f"\nJumlah data per cluster:")
print(df['Cluster'].value_counts().sort_index())

# 11. Analisis Cluster
print("\n" + "="*50)
print("ANALISIS KARAKTERISTIK SETIAP CLUSTER")
print("="*50)

for cluster_id in range(k_optimal):
    print(f"\n{'='*30}")
    print(f"CLUSTER {cluster_id}")
    print(f"{'='*30}")
    cluster_data = df[df['Cluster'] == cluster_id]
    print(f"Jumlah anggota: {len(cluster_data)}")
    
    for col in categorical_features[:5]:
        mode_value = cluster_data[col].mode()[0] if len(cluster_data[col].mode()) > 0 else 'N/A'
        print(f"  {col}: {mode_value}")

# 12. Visualisasi Cluster - DIPERBAIKI
print("\n" + "="*50)
print("VISUALISASI HASIL CLUSTERING")
print("="*50)

# Visualisasi 1: Distribusi cluster
fig, ax = plt.subplots(figsize=(12, 7))
cluster_counts = df['Cluster'].value_counts().sort_index()

bars = ax.bar(cluster_counts.index, cluster_counts.values, 
              color=['#FF6B6B', '#4ECDC4', '#45B7D1', '#FFA07A', '#98D8C8'][:k_optimal],
              edgecolor='black', linewidth=2)

ax.set_xlabel('Cluster', fontsize=14, fontweight='bold')
ax.set_ylabel('Jumlah Data', fontsize=14, fontweight='bold')
ax.set_title('Distribusi Data per Cluster', fontsize=16, fontweight='bold', pad=20)
ax.set_xticks(range(k_optimal))
ax.grid(axis='y', alpha=0.3, linestyle='--')

# Tambahkan nilai di atas bar
for bar in bars:
    height = bar.get_height()
    ax.text(bar.get_x() + bar.get_width()/2., height,
           f'{int(height)}',
           ha='center', va='bottom', fontsize=12, fontweight='bold')

plt.tight_layout()
plt.savefig('hasil_visualisasi/03_distribusi_cluster.png', 
            dpi=300, bbox_inches='tight')
print("✓ Grafik distribusi cluster disimpan: '03_distribusi_cluster.png'")
plt.close()

# Visualisasi 2: Karakteristik cluster - DIPERBAIKI
if len(categorical_features) >= 2:
    fig, axes = plt.subplots(1, 2, figsize=(18, 7))
    
    for idx, col in enumerate(categorical_features[:2]):
        cluster_feature = pd.crosstab(df['Cluster'], df[col])
        
        # Ambil hanya top 8 kategori per kolom
        top_categories = df[col].value_counts().head(8).index
        cluster_feature = cluster_feature[top_categories]
        
        cluster_feature.plot(kind='bar', ax=axes[idx], 
                            stacked=False, 
                            width=0.8,
                            edgecolor='black',
                            linewidth=1)
        
        axes[idx].set_title(f'Cluster vs {col}', 
                           fontsize=14, fontweight='bold', pad=15)
        axes[idx].set_xlabel('Cluster', fontsize=12, fontweight='bold')
        axes[idx].set_ylabel('Count', fontsize=12, fontweight='bold')
        axes[idx].legend(title=col, bbox_to_anchor=(1.05, 1), 
                        loc='upper left', fontsize=9)
        axes[idx].tick_params(axis='x', rotation=0)
        axes[idx].grid(axis='y', alpha=0.3, linestyle='--')
    
    plt.tight_layout()
    plt.savefig('hasil_visualisasi/04_karakteristik_cluster.png', 
                dpi=300, bbox_inches='tight')
    print("✓ Grafik karakteristik cluster disimpan: '04_karakteristik_cluster.png'")
    plt.close()

# 13. Evaluation - Silhouette Score
print("\n" + "="*50)
print("EVALUASI MODEL")
print("="*50)

from sklearn.preprocessing import LabelEncoder

X_encoded = X_categorical.copy()
label_encoders = {}

for col in X_encoded.columns:
    le = LabelEncoder()
    X_encoded[col] = le.fit_transform(X_encoded[col].astype(str))
    label_encoders[col] = le

try:
    silhouette_avg = silhouette_score(X_encoded, clusters)
    print(f"Silhouette Score: {silhouette_avg:.4f}")
    print("\nInterpretasi Silhouette Score:")
    print("  0.71 - 1.0  : Strong structure")
    print("  0.51 - 0.70 : Reasonable structure")
    print("  0.26 - 0.50 : Weak structure")
    print("  < 0.25      : No substantial structure")
except Exception as e:
    print(f"Tidak dapat menghitung Silhouette Score: {e}")

# 14. Simpan hasil
print("\n" + "="*50)
print("MENYIMPAN HASIL")
print("="*50)

df.to_csv('adult_with_clusters.csv', index=False)
print("✓ Hasil clustering disimpan ke 'adult_with_clusters.csv'")

print("\n" + "="*50)
print("CLUSTERING SELESAI!")
print("="*50)
print("\nSemua visualisasi tersimpan di folder 'hasil_visualisasi/':")
print("  1. 01_distribusi_kategorikal.png")
print("  2. 02_elbow_method.png")
print("  3. 03_distribusi_cluster.png")
print("  4. 04_karakteristik_cluster.png")