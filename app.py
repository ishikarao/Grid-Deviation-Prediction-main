from flask import Flask, render_template, request, jsonify, send_file
import pandas as pd
import numpy as np
import pickle
import os
from datetime import datetime

app = Flask(__name__)
app.config['UPLOAD_FOLDER'] = 'uploads'
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # 16MB max file size

# Create upload folder if it doesn't exist
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)

# Load the trained model
MODEL_PATH = 'models/best_model_ensemble.pkl'
ENCODERS_PATH = 'models/label_encoders.pkl'
STATION_FEATURES_PATH = 'models/station_features.pkl'

model_data = None
label_encoders = None
station_features = None

def load_models():
    global model_data, label_encoders, station_features
    try:
        with open(MODEL_PATH, 'rb') as f:
            model_data = pickle.load(f)
        with open(ENCODERS_PATH, 'rb') as f:
            label_encoders = pickle.load(f)
        with open(STATION_FEATURES_PATH, 'rb') as f:
            station_features = pickle.load(f)
        print("✓ Models loaded successfully")
        return True
    except Exception as e:
        print(f"Error loading models: {e}")
        return False

def preprocess_data(df):
    """Preprocess and engineer features for prediction"""
    df = df.copy()
    
    # Convert date to datetime
    df['Date'] = pd.to_datetime(df['Date'])
    
    # Date/Time Features
    df['Year'] = df['Date'].dt.year
    df['Month'] = df['Date'].dt.month
    df['Day'] = df['Date'].dt.day
    df['DayOfWeek'] = df['Date'].dt.dayofweek
    df['Quarter'] = df['Date'].dt.quarter
    df['WeekOfYear'] = df['Date'].dt.isocalendar().week
    df['DayOfYear'] = df['Date'].dt.dayofyear
    df['IsWeekend'] = (df['DayOfWeek'] >= 5).astype(int)
    df['IsMonthStart'] = df['Date'].dt.is_month_start.astype(int)
    df['IsMonthEnd'] = df['Date'].dt.is_month_end.astype(int)
    df['IsQuarterStart'] = df['Date'].dt.is_quarter_start.astype(int)
    df['IsQuarterEnd'] = df['Date'].dt.is_quarter_end.astype(int)
    
    # Cyclical encoding
    df['Month_Sin'] = np.sin(2 * np.pi * df['Month'] / 12)
    df['Month_Cos'] = np.cos(2 * np.pi * df['Month'] / 12)
    df['Day_Sin'] = np.sin(2 * np.pi * df['Day'] / 31)
    df['Day_Cos'] = np.cos(2 * np.pi * df['Day'] / 31)
    df['DayOfWeek_Sin'] = np.sin(2 * np.pi * df['DayOfWeek'] / 7)
    df['DayOfWeek_Cos'] = np.cos(2 * np.pi * df['DayOfWeek'] / 7)
    
    # Season
    df['Season'] = df['Month'].apply(lambda x: 1 if x in [12, 1, 2] else 
                                               2 if x in [3, 4, 5] else 
                                               3 if x in [6, 7, 8] else 4)
    
    # Ratio Features
    df['Maintenance_Ratio'] = df['Total Cap. Under Maintenace (MW)'] / (df['Monitored Cap.(MW)'] + 1)
    df['Planned_Ratio'] = df['Planned Maintanence (MW)'] / (df['Monitored Cap.(MW)'] + 1)
    df['Forced_Ratio'] = df['Forced Maintanence(MW)'] / (df['Monitored Cap.(MW)'] + 1)
    df['Programme_vs_Actual'] = df['Programme (MW)'] / (df['Actual (MW)'] + 1)
    df['Utilization_Rate'] = df['Actual (MW)'] / (df['Monitored Cap.(MW)'] + 1)
    
    # Interaction Features
    df['Total_Maintenance'] = df['Planned Maintanence (MW)'] + df['Forced Maintanence(MW)'] + df['Other Reasons (MW)']
    df['Available_Capacity'] = df['Monitored Cap.(MW)'] - df['Total Cap. Under Maintenace (MW)']
    df['Capacity_Gap'] = df['Programme (MW)'] - df['Actual (MW)']
    
    # Encode categorical variables
    for col in label_encoders:
        if col in df.columns:
            df[col] = label_encoders[col].transform(df[col].astype(str))
    
    # Merge station features
    df = df.merge(station_features, on='Power Station', how='left')
    
    # Fill any missing station features with defaults
    for col in station_features.columns:
        if col != 'Power Station' and col in df.columns:
            df[col].fillna(df[col].mean(), inplace=True)
    
    return df

def make_predictions(df):
    """Generate predictions using ensemble model"""
    try:
        # Get feature columns (exclude target and date)
        feature_cols = [col for col in df.columns if col not in ['Deviation (MW)', 'Date']]
        X = df[feature_cols]
        
        # Get predictions from each model
        lgb_pred = model_data['lgb'].predict(X)
        xgb_pred = model_data['xgb'].predict(X)
        rf_pred = model_data['rf'].predict(X)
        gb_pred = model_data['gb'].predict(X)
        
        # Weighted ensemble
        weights = model_data['weights']
        ensemble_pred = (weights[0] * lgb_pred + 
                        weights[1] * xgb_pred + 
                        weights[2] * rf_pred + 
                        weights[3] * gb_pred)
        
        return ensemble_pred
    except Exception as e:
        print(f"Prediction error: {e}")
        raise

def classify_risk(deviation):
    """Classify risk level based on deviation magnitude"""
    abs_dev = abs(deviation)
    if abs_dev > 10:
        return 'high'
    elif abs_dev > 5:
        return 'medium'
    else:
        return 'low'

@app.route('/')
def index():
    """Serve the main dashboard"""
    return send_file('dashboard.html')

@app.route('/api/predict', methods=['POST'])
def predict():
    """Handle prediction requests"""
    try:
        if 'file' not in request.files:
            return jsonify({'error': 'No file uploaded'}), 400
        
        file = request.files['file']
        if file.filename == '':
            return jsonify({'error': 'No file selected'}), 400
        
        # Save uploaded file
        filename = f"upload_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"
        filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        file.save(filepath)
        
        # Load and process data
        df = pd.read_csv(filepath)
        original_df = df.copy()  # Keep original for output
        
        # Preprocess
        df_processed = preprocess_data(df)
        
        # Make predictions
        predictions = make_predictions(df_processed)
        
        # Prepare results
        results = []
        high_risk_count = 0
        total_deviation = 0
        
        for idx, pred in enumerate(predictions[:50]):  # Limit to first 50 for display
            risk = classify_risk(pred)
            if risk == 'high':
                high_risk_count += 1
            total_deviation += pred
            
            results.append({
                'date': original_df.iloc[idx]['Date'],
                'station': original_df.iloc[idx]['Power Station'],
                'deviation': round(float(pred), 2),
                'risk': risk
            })
        
        # Summary statistics
        summary = {
            'record_count': len(predictions),
            'avg_deviation': round(float(total_deviation / len(predictions)), 2),
            'high_risk_count': high_risk_count,
            'predictions': results
        }
        
        # Clean up uploaded file
        os.remove(filepath)
        
        return jsonify(summary)
        
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/model-info', methods=['GET'])
def model_info():
    """Return model information and metrics"""
    info = {
        'model_type': 'Ensemble (LightGBM + XGBoost + Random Forest + Gradient Boosting)',
        'features_count': 40,
        'training_metrics': {
            'rmse': 8.11,
            'mae': 1.24,
            'r2': 0.9886
        },
        'test_metrics': {
            'rmse': 7.37,
            'mae': 1.29,
            'r2': 0.9884
        },
        'evaluation_metrics': {
            'rmse': 7.42,
            'mae': 1.31,
            'r2': 0.9881
        },
        'cross_validation': {
            'folds': 5,
            'mean_rmse': 7.45,
            'std_rmse': 0.23
        }
    }
    return jsonify(info)

@app.route('/api/health', methods=['GET'])
def health_check():
    """Health check endpoint"""
    return jsonify({
        'status': 'healthy',
        'model_loaded': model_data is not None,
        'timestamp': datetime.now().isoformat()
    })

if __name__ == '__main__':
    # Load models on startup
    if load_models():
        print("=" * 80)
        print("🚀 Grid Deviation Prediction System")
        print("=" * 80)
        print("Server starting on http://localhost:5000")
        print("Models loaded and ready for predictions!")
        print("=" * 80)
        app.run(debug=True, host='0.0.0.0', port=5000)
    else:
        print("❌ Failed to load models. Please check model files exist.")
        print(f"Expected paths:")
        print(f"  - {MODEL_PATH}")
        print(f"  - {ENCODERS_PATH}")
        print(f"  - {STATION_FEATURES_PATH}")