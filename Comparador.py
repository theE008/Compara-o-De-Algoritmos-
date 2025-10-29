# ===============================
# Comparação: K-Means, DBSCAN e HDBSCAN
# Base: Mall Customers (Kaggle)
# ===============================

import kagglehub
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans, DBSCAN
import hdbscan

# ===============================
# 1. Baixar e carregar o dataset
# ===============================

path = kagglehub.dataset_download("shwetabh123/mall-customers")
print("Caminho da base:", path)

dados = pd.read_csv(f"{path}/Mall_Customers.csv")

# ===============================
# 2. Selecionar colunas relevantes
# ===============================

dados_filtrados = dados[["Annual Income (k$)", "Spending Score (1-100)"]]

# ===============================
# 3. Padronizar os dados
# ===============================

padronizador = StandardScaler()
dados_padronizados = padronizador.fit_transform(dados_filtrados)

# ===============================
# 4. Aplicar os algoritmos
# ===============================

# K-Means
kmeans = KMeans(n_clusters=5, random_state=42)
rotulos_kmeans = kmeans.fit_predict(dados_padronizados)

# DBSCAN
dbscan = DBSCAN(eps=0.5, min_samples=5)
rotulos_dbscan = dbscan.fit_predict(dados_padronizados)

# HDBSCAN
hdb = hdbscan.HDBSCAN(min_cluster_size=5)
rotulos_hdbscan = hdb.fit_predict(dados_padronizados)

# ===============================
# 5. Plotar os resultados
# ===============================

fig, axs = plt.subplots(1, 3, figsize=(18, 5))

# K-Means
axs[0].scatter(dados_padronizados[:, 0], dados_padronizados[:, 1], c=rotulos_kmeans, cmap='rainbow')
axs[0].set_title("K-Means")

# DBSCAN
axs[1].scatter(dados_padronizados[:, 0], dados_padronizados[:, 1], c=rotulos_dbscan, cmap='rainbow')
axs[1].set_title("DBSCAN")

# HDBSCAN
axs[2].scatter(dados_padronizados[:, 0], dados_padronizados[:, 1], c=rotulos_hdbscan, cmap='rainbow')
axs[2].set_title("HDBSCAN")

for ax in axs:
    ax.set_xlabel("Renda Anual (padronizada)")
    ax.set_ylabel("Pontuação de Gasto (padronizada)")

plt.suptitle("Comparação de Algoritmos de Agrupamento")
plt.tight_layout()
plt.savefig("comparacao_clusters.png", dpi=300)
print("Gráfico salvo como comparacao_clusters.png")
