import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import ollama

# =====================================================
# PAGE CONFIGURATION
# =====================================================

st.set_page_config(
    page_title="Learner Analytics System",
    page_icon="🎓",
    layout="wide"
)

st.markdown("""
<style>

.block-container
{
    padding-top: 0.8rem;
    padding-bottom: 1rem;
}

</style>
""",
unsafe_allow_html=True)

# =====================================================
# LOAD DATA
# =====================================================

df = pd.read_csv("Learner_Segmentation_Results.csv")

#st.write(df["Learner_Type"].value_counts())

# =====================================================
# RISK LEVEL
# =====================================================

def calculate_risk(row):

    if (
        row["performance_score"] < 73
        or row["engagement_score"] < 21.5
    ):
        return "High Risk"

    elif (
        row["performance_score"] < 76
        or row["engagement_score"] < 22.5
    ):
        return "Medium Risk"

    return "Low Risk"

df["Risk_Level"] = df.apply(
    calculate_risk,
    axis=1
)


# =====================================================
# SIDEBAR NAVIGATION
# =====================================================

st.sidebar.title("Navigation")

page = st.sidebar.radio(
    "Select Page",
    [
        "📊 Learner Profiles Dashboard",
        "🤖 AI-Powered Recommendations"
    ]
)

# =====================================================
# PAGE 1
# =====================================================


if page == "📊 Learner Profiles Dashboard":

    st.title("📊 Learner Profiles Dashboard")

    st.markdown("""
This dashboard presents learner profiles generated using K-Means clustering based on learner engagement, participation, and academic performance. Three learner profiles were identified: Active Learners, Consistent Learners, and High Achievers. An AI-powered recommendation module using Ollama and an open-source LLM generates personalized recommendations to support targeted learning interventions.
""")

    # Metrics
# =====================================================
# DASHBOARD OVERVIEW
# =====================================================

    st.subheader("Dashboard Overview")

    total_students = len(df)

    high_count = len(
        df[df["Learner_Type"] == "High Achievers"]
        )

    active_count = len(
        df[df["Learner_Type"] == "Active Learners"]
        )

    consistent_count = len(
        df[df["Learner_Type"] == "Consistent Learners"]
        )

    # Percentages

    high_pct = (high_count / total_students) * 100
    active_pct = (active_count / total_students) * 100
    consistent_pct = (consistent_count / total_students) * 100
    
    k1, k2, k3, k4 = st.columns(4)

    k1.metric(
        "Total Students",
        total_students
    )

    k2.metric(
        "Active Learners",
        active_count,
        f"{active_pct:.1f}%"
    )

    k3.metric(
        "Consistent Learners",
        consistent_count,
        f"{consistent_pct:.1f}%"
    )

    k4.metric(
        "High Achievers",
        high_count,
        f"{high_pct:.1f}%"
    )

    #st.subheader("Learner Segment Distribution")

    segment_counts = (
        df["Learner_Type"]
        .value_counts()
        .reindex(
            [
                "Active Learners",
                "Consistent Learners",
                "High Achievers"
            ]
        )
    )
    risk_counts = (
        df["Risk_Level"]
        .value_counts()
        .reindex(
            [
                "High Risk",
                "Medium Risk",
                "Low Risk"
            ],
            fill_value=0
        )
    )

    #c1, c2 = st.columns(2)
    c1, c2 = st.columns(
        [3, 2],
        gap="medium"
    )

    # Bar Chart

    with c1:
        st.markdown("#### Learner Segment Distribution")
        fig1, ax1 = plt.subplots(
            figsize=(5,3)
        )
        segment_counts.plot(
            kind="bar",
            color=[
                "#3498DB",  # Active Learners
                "#F39C12",  # Consistent Learners
                "#2ECC71"   # High Achievers
            ],
            ax=ax1
        )

        ax1.set_ylabel(
            "Students"
        )

        ax1.set_xlabel(
            "Learner Type"
        )

        plt.xticks(rotation=-5)

        st.pyplot(fig1)
  
 

    with c2: 
        st.markdown("#### Risk Level Distribution")

        fig3, ax3 = plt.subplots(
            figsize=(4,4)
        )

        ax3.pie(
            risk_counts,
            labels=risk_counts.index,
            autopct='%1.1f%%',
            startangle=90,
            colors=[
            "#E74C3C",  # High Risk
            "#F39C12",  # Medium Risk
            "#58D68D"   # Low Risk
        ]
        )

        centre_circle = plt.Circle(
            (0, 0),
            0.70,
            fc='white'
        )

        fig3.gca().add_artist(
            centre_circle
        )

        ax3.text(
            0,
            0,
            f"{total_students}\nStudents",
            ha='center',
            va='center',
            fontsize=12,
            fontweight='bold'
        )

        # fig3.gca().add_artist(
        #     centre_circle
        # )

        st.pyplot(fig3)

        high_risk = risk_counts["High Risk"]
        medium_risk = risk_counts["Medium Risk"]
        low_risk = risk_counts["Low Risk"]

        r1, r2, r3 = st.columns(3)

        r1.metric(
            "🔴 High Risk",
            high_risk
        )

        r2.metric(
            "🟠 Medium Risk",
            medium_risk
        )

        r3.metric(
            "🟢 Low Risk",
            low_risk
        )
    
        
# =====================================================
# PAGE 2
# =====================================================

elif page == "🤖 AI-Powered Recommendations":

    st.title(
        "🤖 AI-Powered Recommendations"
    )

    selected_student = st.selectbox(
        "Select Student",
        df["student_id"]
    )

    selected_model = "phi3"

    

    student = (
        df[df["student_id"] == selected_student]
        .iloc[0]
    )

    st.subheader(
        "Learner Profile Summary"
    )

    st.write(
        f"**Student ID:** {student['student_id']}"
    )

    st.write(
        f"**Learner Type:** {student['Learner_Type']}"
    )

    st.write(
        f"**Risk Level:** {student['Risk_Level']}"
    )

    st.write(
    f"**Engagement Score:** {student['engagement_score']:.2f}"
    )
    
    st.write(
    f"**Participation Score:** {student['participation_score']:.2f}"
    )

    st.write(
    f"**Performance Score:** {student['performance_score']:.2f}"
    )

    
    # AI Generation

    if st.button(
        "Generate Recommendation"
    ):

        prompt = f"""
You are an educational advisor.

Learner Type:
{student['Learner_Type']}

Risk Level:
{student['Risk_Level']}

Participation Score:
{student['participation_score']:.2f}

Engagement Score:
{student['engagement_score']:.2f}

Performance Score:
{student['performance_score']:.2f}

Average Duration:
{student['avg_duration']}

Assignment Score:
{student['avg_assignment_score']}

Quiz Score:
{student['avg_quiz_score']}

Profile Description:

Active Learners:
Highly engaged and active in learning activities.

Consistent Learners:
Maintain stable and consistent learning behaviour.

High Achievers:
Demonstrate the highest academic performance.

Provide:

1. Strengths
2. Areas for Improvement
3. Recommended Actions

Use bullet points.
Maximum 150 words.
"""

        try:

            with st.spinner(
                "Generating recommendation..."
            ):

                response = ollama.chat(

                    model=selected_model,

                    messages=[
                        {
                            "role":"user",
                            "content":prompt
                        }
                    ]
                )

                recommendation = (
                    response["message"]["content"]
                )

                st.markdown(
                    recommendation
                )

                st.download_button(
                    "📥 Download Recommendation",
                    recommendation,
                    f"{selected_student}_Recommendation.txt",
                    "text/plain"
                )

        except Exception as e:

            st.error(
                f"""
Ollama Error:

{e}

Please ensure:

1. Ollama is running

ollama serve

2. Model exists

ollama pull phi3
"""
            )

# =====================================================
# FOOTER
# =====================================================

st.markdown("---")

st.caption(
    "Learning Behaviour Segmentation and AI-Powered Recommendations using LMS Interaction Data"
)