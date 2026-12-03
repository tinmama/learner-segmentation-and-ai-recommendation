# ============================================================
# LEARNING BEHAVIOUR SEGMENTATION USING LMS INTERACTION DATA
# ============================================================

# ============================================================
# 1. IMPORT LIBRARIES
# ============================================================

import pandas as pd
import numpy as np

import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.decomposition import PCA

from scipy.stats import f_oneway

# ============================================================
# 2. LOAD DATASET
# ============================================================

df = pd.read_csv(r"C:\Users\tinma\Downloads\student_learning_interaction_dataset.csv")

print("\nDataset Shape")
print(df.shape)

print("\nColumns")
print(df.columns.tolist())

print("\nFirst 5 Records")
print(df.head())

# ============================================================
# 3. DATA CLEANING
# ============================================================

print("\nMissing Values")
print(df.isnull().sum())

# Print duplicates
print("\nDuplicates")

duplicate_count = df.duplicated().sum()
print(f"Number of duplicate records: {duplicate_count}")

# Remove duplicates
df = df.drop_duplicates()


# ============================================================
# 4. FEATURE ENGINEERING
# ============================================================
#
#

student_features = (
    df.groupby("student_id")
      .agg(
          total_interactions=("pages_visited", "count"),
          avg_duration=("time_spent_minutes", "mean"),
          avg_assignment_score=("assignment_score", "mean"),
          #quiz_attempts=("quiz_score", "count"),
          avg_quiz_score=("quiz_score", "mean")
      )
      .reset_index()
)

# Replace missing quiz scores
student_features["avg_quiz_score"] = (
    student_features["avg_quiz_score"]
    .fillna(0)
)

print("\nStudent Features")
print(student_features.head())

# ============================================================
# 5. DESCRIPTIVE STATISTICS
# ============================================================

print("\nDescriptive Statistics")
print(student_features.describe())

# ============================================================
# 6. STANDARDIZATION
# ============================================================

X = student_features.drop("student_id", axis=1)

scaler = StandardScaler()

X_scaled = scaler.fit_transform(X)

print("\nData standardized successfully.")

# ============================================================
# 7. ELBOW METHOD
# ============================================================

wcss = []

K_values = range(2, 11)

for k in K_values:

    model = KMeans(
        n_clusters=k,
        random_state=42,
        n_init=10
    )

    model.fit(X_scaled)

    wcss.append(model.inertia_)

#pint k values from Elbow Method
print("\nK values from Elbow Method")

#for value in K_values:
#   print(value)

for kv,wc in zip(K_values, wcss):
    #print(f"{kv:<6} {wc:<6}")
    print(f"{kv} \t {wc:.4f}")

plt.figure(figsize=(8,5))

plt.plot(
    K_values,
    wcss,
    marker='o',
    linewidth=2
)

plt.title("Elbow Method")
plt.xlabel("Number of Clusters (K)")
plt.ylabel("WCSS")
plt.grid(True)

plt.show()

# ============================================================
# 8. SILHOUETTE ANALYSIS
# ============================================================

silhouette_scores = []

print("\nSilhouette Scores")

for k in range(2, 11):

    model = KMeans(
        n_clusters=k,
        random_state=42,
        n_init=10
    )

    cluster_labels = model.fit_predict(X_scaled)

    score = silhouette_score(
        X_scaled,
        cluster_labels
    )

    silhouette_scores.append(score)

    print(
        f"K = {k} | Silhouette Score = {score:.4f}"
    )

# ============================================================
# 9. SILHOUETTE PLOT
# ============================================================

plt.figure(figsize=(8,5))

plt.plot(
    range(2,11),
    silhouette_scores,
    marker='o',
    color='green',
    linewidth=2
)

plt.title("Silhouette Analysis")
plt.xlabel("Number of Clusters (K)")
plt.ylabel("Silhouette Score")
plt.grid(True)

plt.show()

# ============================================================
# 10. SELECT BEST K
# ============================================================

best_k = range(2,11)[
    silhouette_scores.index(
        max(silhouette_scores)
    )
]

print(
    f"\nBest K according to Silhouette Score = {best_k}"
)

# ============================================================
# 11. FINAL K-MEANS MODEL
# ============================================================

kmeans = KMeans(
    n_clusters=best_k,
    random_state=42,
    n_init=10
)

student_features["Cluster"] = (
    kmeans.fit_predict(X_scaled)
)

# ============================================================
# 12. FINAL SILHOUETTE SCORE
# ============================================================

final_score = silhouette_score(
    X_scaled,
    student_features["Cluster"]
)

print(
    f"\nFinal Silhouette Score = {final_score:.4f}"
)

# ============================================================
# 13. CLUSTER DISTRIBUTION
# ============================================================

print("\nCluster Distribution")

print(
    student_features["Cluster"]
    .value_counts()
)

# ============================================================
# 14. CLUSTER PROFILE
# ============================================================

cluster_profile = (
    student_features
    .groupby("Cluster")
    .mean(numeric_only=True)
    .round(2)
)

print("\nCluster Profiles")
print(cluster_profile)

# ============================================================
# 15. ASSIGN LEARNER LABELS
# ============================================================
#

unique_clusters = sorted(
    student_features["Cluster"].unique()
)

cluster_labels = {}

for idx, cluster in enumerate(unique_clusters):

    labels = [
            "Low Engagement Learners",
            "Consistent Learners",
            "Active Leaners",
            "High Achievers"
        ]

    cluster_labels[cluster] = labels[idx]

student_features["Learner_Type"] = (
    student_features["Cluster"]
    .map(cluster_labels)
)

print("\nLearner Types Assigned")

print(
    student_features[
        [
            "student_id",
            "Cluster",
            "Learner_Type"
        ]
    ].head()
)

# ============================================================
# 16. PCA FOR VISUALIZATION
# ============================================================

pca = PCA(n_components=2)

pca_result = pca.fit_transform(X_scaled)

student_features["PC1"] = pca_result[:,0]
student_features["PC2"] = pca_result[:,1]

# ============================================================
# 17. PLOT CLUSTERS
# ============================================================

plt.figure(figsize=(10,6))

sns.scatterplot(
    data=student_features,
    x="PC1",
    y="PC2",
    hue="Learner_Type",
    palette="Set2",
    s=100
)

plt.title(
    "Learning Behaviour Segmentation"
)

plt.show()

# ============================================================
# 18. PLOT SEGMENT DISTRIBUTION
# ============================================================

plt.figure(figsize=(8,5))

sns.countplot(
    data=student_features,
    x="Learner_Type",
    order=[
        "High Achievers",
        "Active Leaners",
        "Consistent Learners",
        "Low Engagement Learners"      
    ],
    hue="Learner_Type",
    palette="Set2"
)

    
plt.title(
    "Distribution of Learner Segmentation"
)

plt.xticks(rotation=-20)
plt.tight_layout()
plt.show()

# ============================================================
# 19. ANOVA VALIDATION
# ============================================================

anova_groups = []

for cluster in unique_clusters:

    subset = student_features[
        student_features["Cluster"] == cluster
    ]['avg_quiz_score']

    anova_groups.append(subset)

f_stat, p_value = f_oneway(*anova_groups)

print("\nANOVA RESULTS")
print("----------------------")
print("F-statistic =", round(f_stat,4))
print("P-value     =", round(p_value,6))

if p_value < 0.05:

    print(
        "\nConclusion:"
        " Significant differences exist between learner segments."
    )

else:

    print(
        "\nConclusion:"
        " No significant differences detected."
    )

# ============================================================
# 20. SAVE RESULTS
# ============================================================

student_features.to_csv(
    "Learner_Segmentation_Results.csv",
    index=False
)

print(
    "\nResults exported to:"
    " Learner_Segmentation_Results.csv"
)

# ============================================================
# 21. SAVE CLUSTER PROFILE
# ============================================================

cluster_profile.to_csv(
    "Cluster_Profile.csv"
)

print(
    "Cluster profile exported to:"
    " Cluster_Profile.csv"
)

# ============================================================
# END OF SCRIPT
# ============================================================