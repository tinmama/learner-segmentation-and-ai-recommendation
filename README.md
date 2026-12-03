# A Learning Analytics Framework for Learner Segmentation with AI-Generated Recommendations using LMS Interaction Data

![Python](https://img.shields.io/badge/Python-3.11-blue)
![Streamlit](https://img.shields.io/badge/Streamlit-Dashboard-red)
![scikit-learn](https://img.shields.io/badge/scikit--learn-KMeans-orange)
![Phi-3](https://img.shields.io/badge/Phi--3-LLM-green)
![Ollama](https://img.shields.io/badge/Ollama-Local_LLM-black)

An integrated learning analytics framework that utilizes LMS interaction data, K-Means clustering, and the Microsoft Phi-3 Large Language Model (LLM) to perform learner segmentation, learner profiling, risk-level assessment, and AI-driven personalized recommendation generation.

## Overview
This project presents an integrated learning analytics framework that combines learner segmentation, learner profiling, risk-level assessment, and AI-driven recommendation generation using Learning Management System (LMS) interaction data. K-Means clustering is applied to identify meaningful learner segments based on engagement, participation, and academic performance indicators.

An interactive Streamlit dashboard integrates the Microsoft Phi-3 Large Language Model (LLM) via Ollama to generate personalized learning recommendations, supporting data-driven educational interventions and learner success.

## Framework Architecture
<p align="center">
  <img src="figures/framework_architecture.png" width="600">
</p>

<p align="center">
  <em>Figure 1. Proposed Framework for for learner segmentation and AI-generated recommendations.</em>
</p>

## Key Contributions
- Developed a Learning Analytics Framework for learner segmentation using LMS interaction data.
- Applied K-Means clustering to identify meaningful learner segments.
- Developed learner profiles and risk-level assessment mechanisms.
- Validated segmentation quality using Elbow Method, Silhouette Analysis, PCA, and ANOVA.
- Designed and implemented an interactive Streamlit dashboard.
- Integrated Ollama and the Microsoft Phi-3 LLM to generate AI-powered personalized learning recommendations.

## Project Objectives
- To extract and analyze learner behavioral indicators from LMS interaction data.
- To identify distinct learner segments using the K-Means clustering algorithm.
- To validate the quality and interpretability of the identified learner segments using clustering evaluation and statistical analysis techniques.
- To develop learner profiles, determine learner risk levels, and visualize the results through an interactive dashboard.
- To generate AI-powered personalized learning recommendations based on learner profiles and risk levels using Ollama and the Microsoft Phi-3 Large Language Model (LLM).
  
## Dataset Description
This project uses the Student Learning Interaction Logs Dataset published on Kaggle by Ziya.<br>
Dataset Link: [Student Learning Interaction Logs Dataset](https://www.kaggle.com/datasets/ziya07/student-learning-interaction-logs-dataset)

### Dataset Characteristics
- More than 9,000 learning session records
- Approximately 300 learners
- 22 variables describing learner behavior and performance
- Suitable for time-series and behavioral learning analytics studies

## Methodology
```text
LMS Interaction Data
        ↓
Data Preprocessing
        ↓
Feature Engineering
        ├── Engagement Score
        ├── Performance Score
        └── Participation Score
        ↓
Data Standardization(StandardScaler)
        ↓
K-Means Clustering
        ↓
Cluster Evaluation and Selection
        ├── Elbow Method
        └── Silhouette Analysis
        ↓
Learner Segmentation
        └── K = 3 Selected (Improved Interpretability)
        ↓
Learner Profiles
        ├── Active Learners
        ├── Consistent Learners
        └── High Achievers
        ↓
Cluster Validation
        ├── PCA Visualization
        └── ANOVA Validation
        ↓
Interactive Streamlit Learner Profiles Dashboard
        ↓
AI-Generated Personalized Recommendations
(Ollama + Microsoft Phi-3 LLM)
```
**Note:** Although Silhouette Analysis indicated K=2 as the mathematically optimal solution, K=3 was selected to improve interpretability and provide more meaningful learner profile differentiation.

## Learner Profiles
The learner segmentation process identified three distinct learner profiles based on engagement, participation, and academic performance metrics extracted from LMS interaction data.

| Profile | Description |
|----------|-------------|
| Active Learners | Learners demonstrating high engagement and participation within the LMS environment. |
| Consistent Learners | Learners exhibiting balanced engagement, participation, and academic performance patterns. |
| High Achievers | Learners achieving the highest levels of academic performance alongside strong engagement behaviors. |

## Repository Structure
```
Learner-Segmentation-and-AI-Recommendation/
│
├── README.md            
├── INSTALLATION.md       
├── requirements.txt  
│    
├── dataset/                
│     └── student_learning_interaction_dataset.csv 
│       
├── results/       
│       ├── Learner_Segmentation_Results.csv
│       └── Cluster_Profile.csv
│
├── src/           
│   ├── learnerprofile.ipynb
│   └── learnerprofile_dashboard.py
│
├── figures/              
│   
└── models/             
    └── phi3 (local via Ollama)
   ```
## Component Descriptions

| Component | Description |
|-----------|-------------|
| `README.md` | Project overview and documentation |
| `INSTALLATION.md` | Detailed installation and setup guide |
| `requirements.txt` | Required Python packages |
| `dataset/` | Original LMS interaction dataset |
| `results/` | Generated clustering results and learner profiles |
| `src/learnerprofile.ipynb` | Complete learner segmentation workflow notebook |
| `src/learnerprofile_dashboard.py` | Streamlit dashboard for learner profiles and AI recommendations |
| `figures/` | Visualization figures and reports |
| `models/` | Local Phi-3 LLM accessed via Ollama |

## Dashboard Features
- Learner profile and risk-level visualization
- Learner segment distribution analysis
- Student-level learning analytics
- AI-generated personalized recommendations
- Recommendation export functionality

## Tech Stack
- Python
- Pandas
- NumPy
- Scikit-learn
- Matplotlib
- Streamlit
- Ollama
- Microsoft Phi-3 LLM
  
### Quick Start

```bash
# Clone the repository
git clone https://github.com/tinmama/Learner-Segmentation-and-AI-Recommendation.git

# Navigate to project folder
cd Learner-Segmentation-and-AI-Recommendation

# Create virtual environment
python -m venv venv

# Activate environment (Windows)
venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt

# Download Phi-3 model
ollama pull phi3
```

1. Open `src/learnerprofile.ipynb`

2. Run all notebook cells to generate:
   - Learner_Segmentation_Results.csv
   - Cluster_Profile.csv

3. Start Ollama:

```bash
ollama serve
```

4. Launch the Streamlit dashboard:

```bash
streamlit run src/learnerprofile_dashboard.py
```

For detailed setup instructions, please refer to the [Installation Guide](INSTALLATION.md).

## Results
The proposed framework successfully identified three learner profiles, Active Learners, Consistent Learners, and High Achievers, based on LMS interaction data. Statistical validation demonstrated significant differences in engagement, participation, and performance characteristics across the identified segments. The resulting learner profiles enabled learner risk assessment and AI-powered personalized recommendation generation using the Microsoft Phi-3 LLM through Ollama.

### Key Findings
The framework identified three meaningful learner segments:
- Active Learners
- Consistent Learners
- High Achievers

Although K=2 produced the highest silhouette score, K=3 was selected due to its comparable clustering quality and improved educational interpretability.

## Outputs
- Learner segmentation results (`Learner_Segmentation_Results.csv`)
- Cluster profile summaries (`Cluster_Profile.csv`)
- Cluster evaluation and validation visualizations
  - Elbow Method
  - Silhouette Analysis
  - PCA Cluster Visualization
  - Learner Distribution Analysis
- Interactive Streamlit dashboard
- AI-powered personalized learning recommendations

## Limitations
The current framework has several limitations:
- The analysis is primarily based on engineered engagement, participation, and performance indicators derived from LMS interaction data.
- The segmentation results may vary when applied to different datasets, educational contexts, or real-time LMS environments.
- The framework has not been validated using real institutional LMS datasets, which may affect its generalizability to operational learning environments.
- The identified learner segments are dependent on the assumptions of the K-Means clustering algorithm and may differ when alternative clustering techniques are employed.

## Future Work
Future enhancements to this framework may include:
- Incorporating additional LMS behavioral indicators and learner engagement features to enrich learner profiling and segmentation.
- Evaluating alternative clustering techniques, such as Hierarchical Clustering and DBSCAN, to compare clustering performance and interpretability.
- Integrating the framework with real-time Learning Management Systems (LMS) to support continuous learner monitoring and timely educational interventions.
- Applying additional cluster validation and stability assessment techniques to improve the robustness and reliability of learner segmentation results.
- Exploring advanced Large Language Models (LLMs) and retrieval-augmented recommendation approaches to enhance the quality and contextual relevance of AI-generated recommendations.


## References
1. Ziya. Student Learning Interaction Logs Dataset. Kaggle.
2. Joseph, B., & Abraham, S. (2023). Identifying slow learners in an e-learning environment using K-means clustering approach. Knowledge Management & E-Learning, 15(4), 539–553.
3. MacQueen, J. (1967). Some Methods for Classification and Analysis of Multivariate Observations. Proceedings of the Fifth Berkeley Symposium on Mathematical Statistics and Probability.
4. Pedregosa, F., et al. (2011). Scikit-learn: Machine Learning in Python. Journal of Machine Learning Research, 12, 2825–2830.

## License
This project was developed for academic and educational purposes as part of graduate-level research. The source code and associated materials are provided for learning and evaluation purposes.
