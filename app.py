from flask import Flask, render_template, request
import pandas as pd
import joblib
import numpy as np

app = Flask(__name__)

# Load the saved model and pipeline
MODEL_FILE = "model.pkl"
PIPELINE_FILE = "pipeline.pkl"

model = joblib.load(MODEL_FILE)
pipeline = joblib.load(PIPELINE_FILE)

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    if request.method == 'POST':
        # Get data from form
        data = {
            'longitude': [float(request.form['longitude'])],
            'latitude': [float(request.form['latitude'])],
            'housing_median_age': [float(request.form['housing_median_age'])],
            'total_rooms': [float(request.form['total_rooms'])],
            'total_bedrooms': [float(request.form['total_bedrooms'])],
            'population': [float(request.form['population'])],
            'households': [float(request.form['households'])],
            'median_income': [float(request.form['median_income'])],
            'ocean_proximity': [request.form['ocean_proximity']]
        }
        
        # Convert to DataFrame
        df = pd.DataFrame(data)
        
        # Transform using the loaded pipeline
        prepared_data = pipeline.transform(df)
        
        # Predict
        prediction = model.predict(prepared_data)[0]
        
        return render_template('index.html', prediction=f"${prediction:,.2f}")

if __name__ == '__main__':
    app.run(debug=True)