import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import joblib

from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.preprocessing import LabelEncoder

# Load dataset
df = pd.read_csv("Iris.csv")

# Show first 5 rows
print("FIRST 5 ROWS")
print(df.head())

# Dataset info
print("\nDATASET INFO")
print(df.info())

# Statistics
print("\nSTATISTICS")
print(df.describe())

# ----------------------------------------
# Prepare Data
# ----------------------------------------

# Remove Id column
df.drop("Id", axis=1, inplace=True)

# Encode Species column
le = LabelEncoder()

df["Species_Label"] = le.fit_transform(df["Species"])

# Features for clustering
X = df.drop(["Species", "Species_Label"], axis=1)

# ----------------------------------------
# Elbow Method
# ----------------------------------------

wcss = []

for i in range(1, 11):
    kmeans = KMeans(n_clusters=i, random_state=42)

    kmeans.fit(X)

    wcss.append(kmeans.inertia_)

# Plot Elbow Graph
plt.figure(figsize=(6, 4))

plt.plot(range(1, 11), wcss, marker='o')

plt.title("Elbow Method")
plt.xlabel("Number of Clusters")
plt.ylabel("WCSS")

plt.savefig("elbow_method.png")

print("\nElbow method graph saved!")

plt.close()

# ----------------------------------------
# K-Means Clustering
# ----------------------------------------

kmeans = KMeans(n_clusters=3, random_state=42)

clusters = kmeans.fit_predict(X)

# Add predicted clusters
df["Cluster"] = clusters

print("\nCLUSTER VALUES")
print(df[["Species", "Cluster"]].head())

# ----------------------------------------
# PCA Dimensional Reduction
# ----------------------------------------

pca = PCA(n_components=2)

pca_result = pca.fit_transform(X)

# Create PCA DataFrame
pca_df = pd.DataFrame()

pca_df["PCA1"] = pca_result[:, 0]
pca_df["PCA2"] = pca_result[:, 1]
pca_df["Cluster"] = clusters

# ----------------------------------------
# Cluster Visualization
# ----------------------------------------

plt.figure(figsize=(8, 6))

sns.scatterplot(
    x="PCA1",
    y="PCA2",
    hue="Cluster",
    data=pca_df,
    palette="Set1",
    s=100
)

plt.title("Iris Flower Clusters")

plt.savefig("pca_clusters.png")

print("\nPCA cluster graph saved!")

plt.close()

# ----------------------------------------
# Compare Actual vs Predicted
# ----------------------------------------

print("\nACTUAL LABELS")
print(df["Species"].value_counts())

print("\nPREDICTED CLUSTERS")
print(df["Cluster"].value_counts())

# ----------------------------------------
# Save Model
# ----------------------------------------

joblib.dump(kmeans, "kmeans_model.pkl")

print("\nK-Means model saved successfully!")

print("\nWEEK 3 COMPLETED SUCCESSFULLY!")