# app.py - The final backend service with auto-detection logic

import joblib
import pandas as pd
import numpy as np
import json
from flask import Flask, request, jsonify, render_template
import os
import ipaddress

app = Flask(__name__)

# --- CONFIGURATION (ADJUST PATH) ---
# CRITICAL: This path must be correct for your local setup.
MODEL_PATH = 'models/' 

# --- CRITICAL: Feature Lists for Detection and Preprocessing ---
COWRIE_UNIQUE_FEATURE = 'cow_event_count'
CICIDS_UNIQUE_FEATURE = 'Flow Duration'

# NOTE: These lists must match the features used to train the respective models exactly.
COWRIE_NUMERIC_COLS = ['cow_event_count', 'cow_hour', 'cow_weekday', 'has_password', 'has_username', 'success_flag']
CICIDS_NUMERIC_COLS = [
    'Flow Duration', 'Total Fwd Packets', 'Total Length of Fwd Packets', 'Fwd Packet Length Max', 
    'Fwd Packet Length Min', 'Fwd Packet Length Mean', 'Fwd Packet Length Std', 'Bwd Packet Length Max', 
    'Bwd Packet Length Min', 'Bwd Packet Length Mean', 'Bwd Packet Length Std', 'Flow Bytes/s', 
    'Flow Packets/s', 'Flow IAT Mean', 'Flow IAT Std', 'Flow IAT Max', 'Flow IAT Min', 
    'Fwd IAT Total', 'Fwd IAT Mean', 'Fwd IAT Std', 'Fwd IAT Max', 'Fwd IAT Min', 
    'Bwd IAT Total', 'Bwd IAT Mean', 'Bwd IAT Std', 'Bwd IAT Max', 'Bwd IAT Min', 
    'Fwd Header Length', 'Bwd Header Length', 'Fwd Packets/s', 'Bwd Packets/s', 'Min Packet Length', 
    'Max Packet Length', 'Packet Length Mean', 'Packet Length Std', 'Packet Length Variance', 
    'FIN Flag Count', 'PSH Flag Count', 'ACK Flag Count', 'Average Packet Size', 
    'Subflow Fwd Bytes', 'Init_Win_bytes_forward', 'Init_Win_bytes_backward', 
    'act_data_pkt_fwd', 'min_seg_size_forward', 'Active Mean', 'Active Max', 'Active Min', 
    'Idle Mean', 'Idle Max', 'Idle Min'
]

# --- Load All Models and Preprocessors ---
try:
    # Models (Loading exact filenames provided)
    COWRIE_MODEL = joblib.load(os.path.join(MODEL_PATH, 'lgb_cowrie_model.pkl'))
    CICIDS_MODEL = joblib.load(os.path.join(MODEL_PATH, 'lgb_cicids_model.pkl'))
    META_CLF = joblib.load(os.path.join(MODEL_PATH, 'meta_clf.pkl'))
    
    # Preprocessors (Loading exact filenames provided)
    META_OHE = joblib.load(os.path.join(MODEL_PATH, 'meta_ohe.pkl'))
    COWRIE_IMPUTER = joblib.load(os.path.join(MODEL_PATH, 'imputer_cowrie.pkl'))
    COWRIE_SCALER = joblib.load(os.path.join(MODEL_PATH, 'scaler_cowrie.pkl'))
    CICIDS_IMPUTER = joblib.load(os.path.join(MODEL_PATH, 'imputer_cicids.pkl'))
    CICIDS_SCALER = joblib.load(os.path.join(MODEL_PATH, 'scaler_cicids.pkl'))
    
    print("✅ All models and transformers loaded successfully.")
    MODELS_LOADED = True
except Exception as e:
    print(f"❌ CRITICAL ERROR: Failed to load models. Check MODEL_PATH and file names. Error: {e}")
    MODELS_LOADED = False

# --- CORE LOGIC: AUTO-DETECTION AND FUSION ---

def detect_source(data):
    """Detects the source type based on unique feature presence."""
    if COWRIE_UNIQUE_FEATURE in data and CICIDS_UNIQUE_FEATURE not in data:
        return 'cowrie'
    elif CICIDS_UNIQUE_FEATURE in data and COWRIE_UNIQUE_FEATURE not in data:
        return 'cicids'
    else:
        return None 

def preprocess_and_predict(data, numeric_cols, imputer, scaler, model):
    """Scales data and runs specialized model prediction."""
    df_sample = pd.DataFrame([data])
    # Ensure all required columns are present in the DF (fillna(0) handles missing optional ones)
    X = df_sample.reindex(columns=numeric_cols).fillna(0) 
    
    X_imp = pd.DataFrame(imputer.transform(X), columns=X.columns)
    X_scaled = pd.DataFrame(scaler.transform(X_imp), columns=X_imp.columns)
    
    # Predict probability of being the positive class (Attack, or anomaly for Cowrie)
    prob = model.predict_proba(X_scaled)[:, 1][0]
    return prob

def compute_tpi_for_sample(df_sample, base_prob, source_type):
    """Calculates the TPI score (simplified heuristic used in the notebook)."""
    base_conf = base_prob
    ip_str = df_sample.get('src_ip', ['1.1.1.1']).iloc[0]
    
    def simple_ip_reputation(ip):
        try:
            ipobj = ipaddress.ip_address(str(ip))
            return 0.2 if ipobj.is_private else 0.8
        except:
            return 0.5
    
    # Weights from the notebook: w1,w2,w3,w4 = 0.5, 0.2, 0.2, 0.1
    if source_type == 'cowrie':
        # TPI is low when Cowrie model is confident (base_prob is high)
        impact = df_sample.get('cow_event_count', [1]).iloc[0]
        impact_norm = np.clip(impact / 1000, 0, 1) 
        behaviour = df_sample.get('has_password', [0]).iloc[0] * 0.5 + df_sample.get('success_flag', [0]).iloc[0] * 0.5
        
        tpi = 0.5 * (1 - base_conf) + 0.2 * impact_norm + 0.2 * simple_ip_reputation(ip_str) + 0.1 * behaviour
        
    else: # CICIDS
        # TPI is high when base_prob is high
        impact = df_sample.get('Flow Duration', [0]).iloc[0]
        impact_norm = np.clip(1 - (impact / 60000000), 0, 1) # High impact for short flows
        behaviour = 0.0
        
        tpi = 0.5 * base_conf + 0.2 * impact_norm + 0.2 * simple_ip_reputation(ip_str) + 0.1 * behaviour
        
    return (np.clip(tpi, 0.0, 1.0) * 100).round(2)


def get_fused_prediction_auto(data):
    source_type = detect_source(data)
    
    if source_type == 'cowrie':
        artifacts = {'numeric_cols': COWRIE_NUMERIC_COLS, 'imputer': COWRIE_IMPUTER, 'scaler': COWRIE_SCALER, 'model': COWRIE_MODEL}
    elif source_type == 'cicids':
        artifacts = {'numeric_cols': CICIDS_NUMERIC_COLS, 'imputer': CICIDS_IMPUTER, 'scaler': CICIDS_SCALER, 'model': CICIDS_MODEL}
    else:
        raise ValueError(f'Could not auto-detect source. Input must contain either "{COWRIE_UNIQUE_FEATURE}" or "{CICIDS_UNIQUE_FEATURE}".')
        
    # 1. Specialized Model Prediction
    base_prob = preprocess_and_predict(data, **artifacts)
    
    # 2. TPI Calculation
    tpi_score = compute_tpi_for_sample(pd.DataFrame([data]), base_prob, source_type)
    
    # 3. Fusion Layer Input
    meta_input = pd.DataFrame({'model_prob': [base_prob], 'tpi': [tpi_score], 'source': [source_type]})
    src_ohe = META_OHE.transform(meta_input[['source']])
    src_ohe_df = pd.DataFrame(src_ohe, columns=META_OHE.get_feature_names_out(['source']))
    meta_X = pd.concat([meta_input[['model_prob', 'tpi']], src_ohe_df], axis=1).fillna(0)

    # 4. Final Fused Prediction
    fused_prob = META_CLF.predict_proba(meta_X)[:, 1][0]
    fused_class = 'ATTACK' if fused_prob > 0.5 else 'BENIGN'

    return {
        'fused_probability': round(fused_prob, 4),
        'final_assessment': fused_class,
        'base_probability': round(base_prob, 4),
        'tpi_score': round(tpi_score, 2),
        'source_type': source_type
    }

# --- API Routes ---

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict_threat', methods=['POST'])
def predict_threat():
    if not MODELS_LOADED:
        return jsonify({'error': 'Backend server models failed to load.'}), 500
        
    # Check for file upload (as frontend is configured to send a file)
    if 'file' not in request.files:
        return jsonify({'error': 'No file part in the request.'}), 400
        
    file = request.files['file']
    
    if file.filename == '':
        return jsonify({'error': 'No file selected.'}), 400
        
    try:
        # Read file content and parse JSON
        file_content = file.read().decode('utf-8')
        data = json.loads(file_content)
        
        # Run the core prediction logic
        result = get_fused_prediction_auto(data)
        return jsonify(result)
        
    except json.JSONDecodeError:
        return jsonify({'error': 'Invalid JSON format in the uploaded file.'}), 400
    except ValueError as ve:
        return jsonify({'error': str(ve)}), 400
    except Exception as e:
        print(f"Prediction processing error: {e}")
        return jsonify({'error': f'Prediction Failed: Internal Error. ({type(e).__name__})'}), 500

if __name__ == '__main__':
    print("Starting Flask application...")
    app.run(debug=True, host='0.0.0.0', port=5000)