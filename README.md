# Diabetes Prediction App
DiabPredict aims to help people with symptoms of diabetes  to find out the likelihood of having the disease or not. It uses a K-Nearest Neighbors model trained on clinical data to provide personalized risk assessments. The model analyzes 8 key health parameters including glucose levels, BMI, age, and family history to generate accurate predictions. All model performance results, visualizations, and analysis can be found in the results folder or in the notebook titled analysis.ipynb

## Tech Stack
HTML, CSS, JavaScript, Python, Flask, scikit-learn, pandas, numpy, matplotlib, seaborn, joblib

## Example
<img width="1470" height="956" alt="photo1" src="https://github.com/user-attachments/assets/00b1f450-9cda-4393-8bca-cf7c650de599" />
<img width="1470" height="956" alt="photo2" src="https://github.com/user-attachments/assets/e103504c-b0ec-49af-b6f5-76b19614e33e" />
<img width="1470" height="956" alt="photo3" src="https://github.com/user-attachments/assets/209caab0-63a9-4496-9f32-eda5c527945e" />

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

