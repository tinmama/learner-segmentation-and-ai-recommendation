# FEATURE ENGINEERING MODULE 

# Purpose: Transforms raw LMS interaction records into learner-level behavioural features suitable for clustering analysis.

# Process
# 1. Aggregate LMS interaction data by student
# 2. Generate engagement indicators
# 3. Generate performance indicators
# 4. Generate participation indicators
# 5. Create final learner feature dataset

# Input
# student_learning_interaction_dataset.csv

# Output
# Learner feature dataset


import pandas as pd

# Aggregate LMS interactions into learner-level metrics
def create_student_features(df):
    student_features = (
        df.groupby("student_id")
        .agg(
            avg_interactions=("pages_visited", "mean"),
            avg_duration=("time_spent_minutes", "mean"),
            avg_assignment_score=("assignment_score", "mean"),
            avg_quiz_score=("quiz_score", "mean"),
            avg_notes_taken=("notes_taken", "mean"),
            avg_forum_posts=("forum_posts", "mean"),
            avg_click_events=("click_events", "mean"),
            avg_video_completion=("video_watched_percent", "mean")
        )
        .reset_index()
    )

    student_features["avg_quiz_score"] = (
        student_features["avg_quiz_score"]
        .fillna(0)
    )

    return student_features

# Engagement represents learner activity and interaction with LMS resources
def calculate_engagement_score(df):
    
    return (
        df["avg_duration"]
        + df["avg_interactions"]
        + df["avg_click_events"]
    ) / 3

# Performance combines assessment outcomes
def calculate_performance_score(df):
   
    return (
        df["avg_quiz_score"]
        + df["avg_assignment_score"]
    ) / 2

# Participation captures collaborative and learning-support activities
def calculate_participation_score(df):
    
    return (
        0.5 * (df["avg_notes_taken"] * 100)
        + 0.5 * (df["avg_forum_posts"] * 20)
    )

# Generate complete learner feature set
def build_features(df):
    features = create_student_features(df)

    features["engagement_score"] = (
        calculate_engagement_score(features)
    )

    features["performance_score"] = (
        calculate_performance_score(features)
    )

    features["participation_score"] = (
        calculate_participation_score(features)
    )

    return features