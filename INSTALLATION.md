# Installation Guide
This guide explains how to set up and run the Learner Segmentation and AI Recommendation project.

## Quick Start

```bash
git clone https://github.com/tinmama/Learner-Segmentation-and-AI-Recommendation.git
cd Learner-Segmentation-and-AI-Recommendation

python -m venv venv
venv\Scripts\activate

pip install -r requirements.txt

ollama pull phi3
ollama serve

streamlit run src/learnerprofile_dashboard.py
```

---
## Prerequisites
Before running the project, ensure the following software is installed:
- Python 3.10 or later
- Git
- Ollama
- Jupyter Notebook or VS Code
- Visual Studio Code
- Internet connection (for initial model download)
---
## 1. Clone the Repository
```bash
git clone https://github.com/tinmama/Learner-Segmentation-and-AI-Recommendation.git
```
Navigate to the project folder:
```bash
cd Learner-Segmentation-and-AI-Recommendation
```
---
## 2. Create a Virtual Environment (Recommended)
### Windows
```bash
python -m venv venv
venv\Scripts\activate
```
### macOS/Linux
```bash
python3 -m venv venv
source venv/bin/activate
```
---
## 3. Install Required Packages
Install all project dependencies:
```bash
pip install -r requirements.txt
```
Required Python libraries:
```text
pandas
numpy
matplotlib
seaborn
scikit-learn
scipy
streamlit
ollama
```
---
### 4. Download the Dataset
Dataset Source:
Student Learning Interaction Logs Dataset (Kaggle)
https://www.kaggle.com/datasets/ziya07/student-learning-interaction-logs-dataset
Place the dataset file in:
```text
Place the dataset in:

```text
dataset/
└── student_learning_interaction_dataset.csv
```
---
## 5. Run Learner Segmentation Analysis
Open Jupyter Notebook:
```bash
jupyter notebook
```
Open:
```text
src/learnerprofile.ipynb
```
Run all notebook cells sequentially.
The notebook will:
- Perform data cleaning
- Generate learner features
- Apply K-Means clustering
- Perform PCA visualization
- Conduct ANOVA validation
- Export learner profiles
Generated files:
```text
results/Learner_Segmentation_Results.csv
results/Cluster_Profile.csv
```
---
## 6. Install Ollama
Download Ollama:
https://ollama.com/download
Verify installation:
```bash
ollama --version
```
---
## 7. Download the Phi-3 Model
Pull the model:
```bash
ollama pull phi3
```
This may take several minutes depending on your internet connection.
---
## 8. Start Ollama
Before running the dashboard, start Ollama:
```bash
ollama serve
```
Keep this terminal window running.
---
## 9. Run the Streamlit Dashboard
Open a new terminal and execute:
```bash
streamlit run src/learnerprofile_dashboard.py
```
Streamlit will launch a local web application:
```text
http://localhost:8501
```
---
## 10. Dashboard Features
The dashboard provides:
- Learner Profile Overview
- Learner Segment Distribution
- Risk Level Analysis
- Student-Level Search
- AI-Powered Recommendations
- Recommendation Download
---
## Troubleshooting
### Module Not Found Error
Install missing packages:
```bash
pip install -r requirements.txt
```
### Ollama Not Running
Start Ollama:
```bash
ollama serve
```
### Model Not Found
Download the Phi-3 model:
```bash
ollama pull phi3
```
### Dashboard Does Not Start
Verify Streamlit installation:
```bash
streamlit --version
```
---
## Expected Outputs
After successful execution, the project generates:
- Learner segmentation results
- Cluster profiles
- PCA visualizations
- Learner distribution statistics
- Interactive dashboard
- AI-generated recommendations
---
## Project Workflow
```text
Dataset
↓
Data Preprocessing
↓
Feature Engineering
↓
K-Means Clustering
↓
Cluster Validation
↓
Learner Profiles & Risk Assessment
↓
Streamlit Dashboard
↓
AI Recommendations (Phi-3)

### Notes
The Microsoft Phi-3 model is executed locally through Ollama.
No external AI service or API key is required for generating personalized recommendations.