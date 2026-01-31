document.addEventListener('DOMContentLoaded', function() {
    const API_BASE_URL = 'http://localhost:5001';
    
    const form = document.getElementById('predictionForm');
    const predictBtn = document.getElementById('predictBtn');
    const resetBtn = document.getElementById('resetBtn');
    const printBtn = document.getElementById('printBtn');
    const loading = document.getElementById('loading');
    const resultCard = document.getElementById('resultCard');
    const featureMap = {
        'pregnancies': 'Pregnancies',
        'glucose': 'Glucose',
        'bloodpressure': 'BloodPressure',
        'skinthickness': 'SkinThickness',
        'insulin': 'Insulin',
        'bmi': 'BMI',
        'diabetespedigree': 'DiabetesPedigreeFunction', 
        'age': 'Age'
    };
    
    init();
    
    function init() {
        setupEventListeners();
        setSampleData();
    }
    
    function setupEventListeners() {
        form.addEventListener('submit', handleFormSubmit);
        resetBtn.addEventListener('click', resetForm);
        printBtn.addEventListener('click', printResult);
    }
    
    function setSampleData() {
        const sampleData = {
            pregnancies: 2,
            glucose: 138,
            bloodpressure: 72,
            skinthickness: 35,
            insulin: 0,
            bmi: 33.6,
            diabetespedigree: 0.627, 
            age: 50
        };
        
        Object.keys(sampleData).forEach(key => {
            const input = document.getElementById(key);
            if (input) input.value = sampleData[key];
        });
    }
    
    async function handleFormSubmit(e) {
        e.preventDefault();
        
        predictBtn.disabled = true;
        loading.classList.remove('hidden');
        resultCard.classList.add('hidden');
        
        const formData = new FormData(form);
        const patientData = {};
        
        for (let [key, value] of formData.entries()) {
            const apiKey = featureMap[key];
            if (apiKey) {
                patientData[apiKey.toLowerCase()] = parseFloat(value) || 0;
            }
        }
        
        try {
            const response = await fetch(`${API_BASE_URL}/predict`, {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify(patientData)
            });
            
            if (!response.ok) throw new Error(`HTTP error! status: ${response.status}`);
            
            const result = await response.json();
            if (result.error) throw new Error(result.error);
            
            updateResultsUI(result);
            
        } catch (error) {
            console.error('Prediction Error:', error);
            showError(error.message || 'Failed to get prediction. Please try again.');
        } finally {
            predictBtn.disabled = false;
            loading.classList.add('hidden');
        }
    }
    
    function updateResultsUI(result) {
        const riskLevel = document.getElementById('riskLevel');
        riskLevel.textContent = result.risk_level + ' Risk';
        riskLevel.className = 'risk-' + result.risk_level.toLowerCase();
        
        const probability = (result.probability * 100).toFixed(1);
        document.getElementById('probability').textContent = probability + '%';
        
        const predictionText = document.getElementById('predictionText');
        predictionText.textContent = result.prediction === 1 ? 
            'Higher probability of diabetes' : 'Lower probability of diabetes';
        predictionText.className = 'risk-' + (result.prediction === 1 ? 'high' : 'low');
        
        document.getElementById('recommendationText').textContent = result.recommendation;
        
        const insightsList = document.getElementById('insightsList');
        insightsList.innerHTML = '';
        result.insights.forEach(insight => {
            const li = document.createElement('li');
            li.textContent = insight;
            insightsList.appendChild(li);
        });
        
        const meterFill = document.getElementById('meterFill');
        meterFill.style.width = probability + '%';
        
        resultCard.className = 'result-card ' + 
            (result.risk_level === 'High' ? 'risk-high-bg' : 
             result.risk_level === 'Medium' ? 'risk-medium-bg' : 'risk-low-bg');
        
        resultCard.classList.remove('hidden');
        
        setTimeout(() => {
            meterFill.style.transition = 'width 1.5s ease';
        }, 100);
    }
    
    function showError(message) {
        const errorResult = {
            risk_level: 'Error',
            probability: 0,
            prediction: 0,
            recommendation: 'Please check your input and try again',
            insights: [message]
        };
        
        updateResultsUI(errorResult);
    }
    
    function resetForm() {
        form.reset();
        setSampleData();
        resultCard.classList.add('hidden');
    }
    
    function printResult() {
        window.print();
    }
});