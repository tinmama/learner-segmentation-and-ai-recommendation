# VALIDATION MODULE
# Purpose: Validates learner segmentation quality through visual and statistical analysis.

# Process
# 1. Perform PCA dimensionality reduction
# 2. Visualize learner distribution
# 3. Conduct ANOVA significance testing
# 4. Assess cluster separation quality

# Input
# Clustered learner dataset

# Output
# 1. PCA coordinates
# 2. ANOVA (F-statistics and P-values)
# 3. Validation results


from sklearn.decomposition import PCA
from scipy.stats import f_oneway

# Reduce dimensions for cluster visualization (PCA)
def perform_pca(X_scaled):
    

    pca = PCA(n_components=2)

    pca_result = pca.fit_transform(
        X_scaled
    )

    return (
        pca_result,
        pca.explained_variance_ratio_
    )

# Perform ANOVA test to determine  whether significant differences  exist between learner segments
def run_anova(
    df,
    cluster_column,
    feature_name
):
    
    groups = []

    for cluster in sorted(
        df[cluster_column].unique()
    ):

        groups.append(
            df[
                df[cluster_column]
                == cluster
            ][feature_name]
        )

    f_stat, p_value = f_oneway(
        *groups
    )

    return f_stat, p_value

# Interpret ANOVA significance

def interpret_anova(p_value):
    if p_value < 0.05:
        return (
            "Significant differences exist between learner segments."
        )

    return (
        "No significant differences detected between learner segments."
    )

# Execute complete validation process

def validate_segmentation(
    df,
    cluster_column,
    features
):
   
    results = {}

    for feature in features:

        f_stat, p_value = run_anova(
            df,
            cluster_column,
            feature
        )

        results[feature] = {
            "F-statistic": round(
                f_stat, 4
            ),
            "P-value": round(
                p_value, 6
            ),
            "Conclusion":
            interpret_anova(
                p_value
            )
        }

    return results