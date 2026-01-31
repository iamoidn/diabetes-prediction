from flask import Flask, request, jsonify
from flask_cors import CORS
import joblib
import numpy as np
import pandas as pd
import os

app = Flask(__name__)
CORS(app)  

MODEL_PATH = '../models/diabetes_knn_model.pkl'
SCALER_PATH = '../models/scaler.pkl'

try:
    model = joblib.load(MODEL_PATH)
    scaler = joblib.load(SCALER_PATH)
except Exception as e:
    print(f"❌ Error loading model: {e}")
    model = None
    scaler = None
FEATURES = ['Pregnancies', 'Glucose', 'BloodPressure', 'SkinThickness', 'Insulin', 'BMI', 'DiabetesPedigreeFunction', 'Age']

@app.route('/')  
def home():
    return jsonify({
        'message': 'Diabetes Prediction API',
        'status': 'Running',
        'endpoints': {
            '/predict': 'POST - Make prediction',
            '/health': 'GET - Check API health',
            '/features': 'GET - List required features'
        }
    })

@app.route('/health')
def health_check():
    return jsonify({
        'status': 'healthy' if model and scaler else 'unhealthy',
        'model_loaded': model is not None,
        'scaler_loaded': scaler is not None
    })

@app.route('/features')
def get_features():
    return jsonify({
        'features': FEATURES,
        'description': 'All features should be numerical values'
    })

@app.route('/predict', methods=['POST'])
def predict():
    """Make diabetes risk prediction"""
    if not model or not scaler:
        return jsonify({'error': 'Model not loaded'}), 500
    
    try:
        data = request.json
        features = []
        for feature in FEATURES:
            value = data.get(feature.lower(), 0)
            try:
                features.append(float(value))
            except:
                features.append(0.0)
        features_array = np.array(features).reshape(1, -1)
        scaled_features = scaler.transform(features_array)
        
        prediction = model.predict(scaled_features)[0]
        probability = model.predict_proba(scaled_features)[0][1]
        if probability > 0.7:
            risk_level = 'High'
            recommendation = "Consult a doctor for proper diagnosis and treatment."
        elif probability > 0.4:
            risk_level = 'Medium'
            recommendation = "Monitor your health and consider lifestyle changes."
        else:
            risk_level = 'Low'
            recommendation = "Maintain a healthy lifestyle with regular check-ups."
        
        insights = []
        if features[1] > 140:  
            insights.append(f"Glucose level ({features[1]}) is above normal range.")
        if features[5] > 25:  # BMI
            insights.append(f"BMI ({features[5]:.1f}) indicates overweight.")
        if features[7] > 45:  # Age
            insights.append("Age is a risk factor for diabetes.")
        
        result = {
            'prediction': int(prediction),
            'probability': round(float(probability), 4),
            'risk_level': risk_level,
            'recommendation': recommendation,
            'insights': insights if insights else ["All parameters look normal."],
            'interpretation': f'{probability:.1%} chance of diabetes'
        }
        
        return jsonify(result)
        
    except Exception as e:
        return jsonify({
            'error': str(e),
            'message': 'Please provide all 8 features as numbers'
        }), 400

@app.route('/predict/batch', methods=['POST'])
def predict_batch():
    """Predict for multiple patients at once"""
    if not model or not scaler:
        return jsonify({'error': 'Model not loaded'}), 500
    try:
        data = request.json
        patients = data.get('patients', [])
        
        if not patients:
            return jsonify({'error': 'No patients data provided'}), 400
        
        predictions = []
        for patient in patients:
            features = []
            for feature in FEATURES:
                value = patient.get(feature.lower(), 0)
                features.append(float(value))
            
            features_array = np.array(features).reshape(1, -1)
            scaled_features = scaler.transform(features_array)
            
            prediction = model.predict(scaled_features)[0]
            probability = model.predict_proba(scaled_features)[0][1]
            
            predictions.append({
                'prediction': int(prediction),
                'probability': round(float(probability), 4),
                'risk_level': 'High' if probability > 0.7 else 'Medium' if probability > 0.4 else 'Low'
            })
        
        return jsonify({
            'predictions': predictions,
            'count': len(predictions)
        })
        
    except Exception as e:
        return jsonify({'error': str(e)}), 400

if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=5001)