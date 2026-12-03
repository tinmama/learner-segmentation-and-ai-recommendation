# LEARNER SEGMENTATION/CLUSTERING MODULE

# Purpose : Performs learner segmentation using K-Means clustering.

# Process
# 1. Standardize learner features
# 2. Evaluate candidate K values
# 3. Apply Elbow Method
# 4. Apply Silhouette Analysis
# 5. Generate learner segments
# 6. Assign learner profile labels

# Input
# Learner feature dataset

# Output
# 1. Cluster labels
# 2. Learner profiles
# 3. Silhouette score

from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score


# Standardize numerical features
def scale_features(df):

    X = df.drop("student_id", axis=1)

    scaler = StandardScaler()

    X_scaled = scaler.fit_transform(X)

    return X_scaled, scaler


# Perform Elbow Method and Silhouette Analysis
def find_optimal_k(X_scaled):
    
    wcss = [] 
    silhouette_scores = []

    for k in range(2, 11):

        model = KMeans(
            n_clusters=k,
            random_state=42,
            n_init=10
        )

        labels = model.fit_predict(
            X_scaled
        )

        wcss.append(
            model.inertia_
        )

        silhouette_scores.append(
            silhouette_score(
                X_scaled,
                labels
            )
        )

    return wcss, silhouette_scores


def run_kmeans(
    X_scaled,
    n_clusters=3
):
# Execute final clustering model 
    model = KMeans(
        n_clusters=n_clusters,
        random_state=42,
        n_init=10
    )

    labels = model.fit_predict(
        X_scaled
    )

    return model, labels


def calculate_final_silhouette(
    X_scaled,
    labels
):
    # Evaluate final clustering quality
    return silhouette_score(
        X_scaled,
        labels
    )

# Convert cluster numbers into interpretable learner profiles
def assign_learner_profiles(df):

    unique_clusters = sorted(
        df["Cluster"].unique()
    )

    cluster_labels = {}

    labels = [
        "Active Learners",
        "Consistent Learners",
        "High Achievers"
    ]

    for idx, cluster in enumerate(
        unique_clusters
    ):

        cluster_labels[cluster] = (
            labels[idx]
        )

    df["Learner_Type"] = (
        df["Cluster"]
        .map(cluster_labels)
    )

    return df