# Diabetes Prediction App
DiabPredict aims to help people with symptoms of diabetes  to find out the likelihood of having the disease or not. It uses a K-Nearest Neighbors model trained on clinical data to provide personalized risk assessments. The model analyzes 8 key health parameters including glucose levels, BMI, age, and family history to generate accurate predictions. All model performance results, visualizations, and analysis can be found in the results folder or in the notebook titled analysis.ipynb

## Tech Stack
HTML, CSS, JavaScript, Python, Flask, scikit-learn, pandas, numpy, matplotlib, seaborn, joblib

## Example


## Installation
1. Clone the repository:
```bash
git clone https://github.com/iamoidn/diabetes-prediction.git
cd diabetes-prediction
```

2. Install dependencies:
```bash
pip install -r requirements.txt
```

## Usage
To run the project, open a terminal and use the following command:
```bash
cd backend 
python app.py
```
Then, in another terminal use these commands:
```bash
cd website 
python -m http.server 8000
```
and then open the browser tab http://localhost:8000

