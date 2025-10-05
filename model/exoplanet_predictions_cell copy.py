# Universal Exoplanet Predictor - Input Spreadsheet → Output Predictions
print("\n" + "="*60)
print(" "*10 + "UNIVERSAL EXOPLANET PREDICTOR")
print("="*60)

import pandas as pd
import numpy as np
import joblib
from sklearn.preprocessing import RobustScaler
import os

def load_model():
    """Load the best available trained model"""
    model_files = ['ultra_tuned_lightgbm_model.pkl', 'simple_lightgbm_model.pkl', 'enhanced_lightgbm_model.pkl']
    
    for model_file in model_files:
        if os.path.exists(model_file):
            print(f"✓ Loading {model_file}")
            model = joblib.load(model_file)
            print(f"✓ Model expects {model.n_features_in_} features")
            return model
    
    raise FileNotFoundError("No trained model .pkl files found!")

def count_comment_lines(file_path):
    """Count the number of comment lines at the start of the file"""
    comment_lines = 0
    try:
        with open(file_path, 'r', encoding='utf-8') as file:
            for line in file:
                if line.strip().startswith('#'):
                    comment_lines += 1
                else:
                    break
    except:
        pass
    return comment_lines

def detect_input_format(df):
    """Detect the format of the input spreadsheet"""
    print("\n🔍 Analyzing input spreadsheet format...")
    
    # Common Kepler/TESS column patterns
    kepler_patterns = ['koi_', 'kepid', 'kepler']
    tess_patterns = ['tic_', 'ticid', 'tess']
    
    # Check for Kepler format
    kepler_cols = [col for col in df.columns if any(pattern in col.lower() for pattern in kepler_patterns)]
    if kepler_cols:
        print(f"✓ Detected Kepler format with {len(kepler_cols)} Kepler columns")
        return 'kepler', kepler_cols
    
    # Check for TESS format
    tess_cols = [col for col in df.columns if any(pattern in col.lower() for pattern in tess_patterns)]
    if tess_cols:
        print(f"✓ Detected TESS format with {len(tess_cols)} TESS columns")
        return 'tess', tess_cols
    
    # Generic exoplanet format
    exoplanet_patterns = ['period', 'duration', 'depth', 'radius', 'temperature', 'disposition']
    generic_cols = [col for col in df.columns if any(pattern in col.lower() for pattern in exoplanet_patterns)]
    if generic_cols:
        print(f"✓ Detected generic exoplanet format with {len(generic_cols)} relevant columns")
        return 'generic', generic_cols
    
    print("⚠️ Unknown format - will attempt to use all numeric columns")
    return 'unknown', df.select_dtypes(include=[np.number]).columns.tolist()

def map_features_to_model(df, format_type, available_cols):
    """Map input features to the model's expected features"""
    print(f"\n🔧 Mapping {format_type} features to model features...")
    
    # Model expects these features (from training)
    model_features = [
        'koi_period', 'koi_duration', 'koi_depth', 'koi_model_snr',
        'koi_prad', 'koi_teq', 'koi_insol', 'koi_impact',
        'koi_steff', 'koi_srad', 'koi_slogg', 'koi_time0bk'
    ]
    
    feature_mapping = {}
    
    if format_type == 'kepler':
        # Direct mapping for Kepler data
        for feature in model_features:
            if feature in df.columns:
                feature_mapping[feature] = feature
            else:
                print(f"⚠️ Missing feature: {feature}")
    
    elif format_type == 'tess':
        # Map TESS columns to Kepler equivalents
        tess_to_kepler = {
            'tic_period': 'koi_period',
            'tic_duration': 'koi_duration', 
            'tic_depth': 'koi_depth',
            'tic_snr': 'koi_model_snr',
            'tic_radius': 'koi_prad',
            'tic_teff': 'koi_teq',
            'tic_insol': 'koi_insol',
            'tic_impact': 'koi_impact',
            'tic_stellar_teff': 'koi_steff',
            'tic_stellar_radius': 'koi_srad',
            'tic_stellar_logg': 'koi_slogg',
            'tic_time0': 'koi_time0bk'
        }
        
        for tess_col, kepler_col in tess_to_kepler.items():
            if tess_col in df.columns:
                feature_mapping[kepler_col] = tess_col
            else:
                print(f"⚠️ Missing TESS feature: {tess_col}")
    
    else:
        # Generic mapping - try to match by name similarity
        for model_feature in model_features:
            feature_name = model_feature.replace('koi_', '')
            matching_cols = [col for col in df.columns if feature_name in col.lower()]
            if matching_cols:
                feature_mapping[model_feature] = matching_cols[0]
            else:
                print(f"⚠️ No match found for: {model_feature}")
    
    # If we still don't have enough features, try more flexible matching
    if len(feature_mapping) < 5:
        print("\n🔄 Trying flexible feature matching...")
        
        # More flexible keyword matching
        flexible_mappings = {
            'period': 'koi_period',
            'duration': 'koi_duration', 
            'depth': 'koi_depth',
            'snr': 'koi_model_snr',
            'radius': 'koi_prad',
            'temp': 'koi_teq',
            'teff': 'koi_teq',
            'insol': 'koi_insol',
            'impact': 'koi_impact',
            'stellar': 'koi_steff',
            'logg': 'koi_slogg',
            'time': 'koi_time0bk'
        }
        
        for keyword, model_feature in flexible_mappings.items():
            if model_feature not in feature_mapping:
                matching_cols = [col for col in df.columns if keyword in col.lower()]
                if matching_cols:
                    feature_mapping[model_feature] = matching_cols[0]
                    print(f"✓ Flexible match: {matching_cols[0]} → {model_feature}")
    
    # If still not enough, use any numeric columns as fallback
    if len(feature_mapping) < 5:
        print("\n🔄 Using numeric columns as fallback...")
        numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        
        # Remove any columns that are already mapped
        unmapped_numeric = [col for col in numeric_cols if col not in feature_mapping.values()]
        
        # Map remaining numeric columns to available model features
        remaining_model_features = [f for f in model_features if f not in feature_mapping]
        
        for i, col in enumerate(unmapped_numeric[:len(remaining_model_features)]):
            if i < len(remaining_model_features):
                feature_mapping[remaining_model_features[i]] = col
                print(f"✓ Fallback mapping: {col} → {remaining_model_features[i]}")
    
    print(f"✓ Successfully mapped {len(feature_mapping)} features")
    return feature_mapping

def predict_exoplanets(input_file):
    """Main function to predict exoplanets from input spreadsheet"""
    print(f"\n📊 Loading input spreadsheet: {input_file}")
    
    # Load input data
    try:
        if input_file.endswith('.csv'):
            # Count comment lines for NASA Exoplanet Archive files
            n_comments = count_comment_lines(input_file)
            print(f"📝 Found {n_comments} comment lines")
            
            # Try different CSV parsing options for problematic files
            try:
                # First try with comment handling for NASA Exoplanet Archive files
                df_input = pd.read_csv(input_file, low_memory=False, comment='#')
            except pd.errors.ParserError:
                print("⚠️ Standard CSV parsing failed, trying with error handling...")
                df_input = pd.read_csv(input_file, low_memory=False, on_bad_lines='skip', comment='#')
            except Exception as e:
                print(f"⚠️ Comment parsing failed: {e}")
                print("🔄 Trying without comment handling...")
                df_input = pd.read_csv(input_file, low_memory=False, on_bad_lines='skip')
        elif input_file.endswith(('.xlsx', '.xls')):
            df_input = pd.read_excel(input_file)
        else:
            raise ValueError("Unsupported file format. Use .csv, .xlsx, or .xls")
    except Exception as e:
        print(f"❌ Error loading file: {e}")
        print("💡 Try using a different file format or check if the file is corrupted")
        return None
    
    print(f"✓ Loaded {len(df_input):,} rows, {len(df_input.columns)} columns")
    print(f"📋 Available columns: {list(df_input.columns)[:10]}{'...' if len(df_input.columns) > 10 else ''}")
    
    # Detect format and available features
    format_type, available_cols = detect_input_format(df_input)
    
    # Map features to model requirements
    feature_mapping = map_features_to_model(df_input, format_type, available_cols)
    
    if len(feature_mapping) < 3:
        print("❌ Insufficient features mapped. Need at least 3 features for predictions.")
        print(f"Available columns: {list(df_input.columns)}")
        return None
    
    # Load trained model
    model = load_model()
    expected_features = model.n_features_in_
    
    # Prepare features for prediction
    print(f"\n🔧 Preparing features for prediction...")
    print(f"📊 Model expects {expected_features} features")
    
    # Get all numeric columns from input data
    numeric_cols = df_input.select_dtypes(include=[np.number]).columns.tolist()
    print(f"📋 Found {len(numeric_cols)} numeric columns in input data")
    
    # Create feature matrix
    X_pred = pd.DataFrame()
    
    # Add mapped features first (prioritize known features)
    for model_feature, input_feature in feature_mapping.items():
        if input_feature in df_input.columns:
            X_pred[model_feature] = df_input[input_feature]
    
    # Add remaining numeric columns to reach expected feature count
    remaining_cols = [col for col in numeric_cols if col not in feature_mapping.values()]
    
    # Use as many numeric columns as needed to reach expected_features
    cols_to_use = remaining_cols[:expected_features - len(X_pred.columns)]
    
    for i, col in enumerate(cols_to_use):
        feature_name = f'feature_{i+len(X_pred.columns)}'
        X_pred[feature_name] = df_input[col]
    
    # If we still don't have enough features, pad with zeros
    while len(X_pred.columns) < expected_features:
        feature_name = f'feature_{len(X_pred.columns)}'
        X_pred[feature_name] = 0.0
        print(f"⚠️ Added padding feature: {feature_name}")
    
    # Ensure we have exactly the right number of features
    if len(X_pred.columns) > expected_features:
        X_pred = X_pred.iloc[:, :expected_features]
    
    print(f"✓ Feature matrix shape: {X_pred.shape}")
    print(f"✓ Using {len(X_pred.columns)} features for prediction")
    
    # Handle missing values
    X_pred = X_pred.fillna(X_pred.median())
    
    # Scale features
    scaler = RobustScaler()
    X_pred_scaled = scaler.fit_transform(X_pred)
    
    # Make predictions
    print("\n🔮 Making exoplanet predictions...")
    predictions = model.predict(X_pred_scaled)
    prediction_probabilities = model.predict_proba(X_pred_scaled)[:, 1]
    
    # Create results dataframe
    results_df = df_input.copy()
    results_df['ai_exoplanet_prediction'] = ['EXOPLANET' if pred == 1 else 'NOT_EXOPLANET' for pred in predictions]
    results_df['ai_confidence_score'] = prediction_probabilities
    results_df['ai_confidence_percentage'] = (prediction_probabilities * 100).round(2)
    
    # Sort by confidence score
    results_df = results_df.sort_values('ai_confidence_score', ascending=False)
    
    # Generate summary statistics
    total_candidates = len(results_df)
    predicted_exoplanets = (results_df['ai_exoplanet_prediction'] == 'EXOPLANET').sum()
    high_confidence_exoplanets = results_df[
        results_df['ai_confidence_percentage'] >= 80
    ].shape[0]
    
    print(f"\n📈 Prediction Summary:")
    print(f"  Total candidates analyzed: {total_candidates:,}")
    print(f"  Predicted exoplanets: {predicted_exoplanets:,} ({predicted_exoplanets/total_candidates*100:.1f}%)")
    print(f"  High confidence predictions (≥80%): {high_confidence_exoplanets:,}")
    
    # Save results
    output_filename = f"exoplanet_predictions_{os.path.splitext(os.path.basename(input_file))[0]}.csv"
    results_df.to_csv(output_filename, index=False)
    
    # Create simplified version
    simple_cols = ['ai_exoplanet_prediction', 'ai_confidence_percentage']
    if 'kepid' in results_df.columns:
        simple_cols = ['kepid'] + simple_cols
    elif 'ticid' in results_df.columns:
        simple_cols = ['ticid'] + simple_cols
    else:
        simple_cols = [results_df.columns[0]] + simple_cols  # Use first column as ID
    
    simple_results = results_df[simple_cols].copy()
    simple_filename = f"exoplanet_predictions_simple_{os.path.splitext(os.path.basename(input_file))[0]}.csv"
    simple_results.to_csv(simple_filename, index=False)
    
    # Create top candidates list
    top_candidates = results_df.head(20)[simple_cols].copy()
    top_filename = f"top_20_exoplanet_candidates_{os.path.splitext(os.path.basename(input_file))[0]}.csv"
    top_candidates.to_csv(top_filename, index=False)
    
    print(f"\n💾 Output files created:")
    print(f"  • {output_filename} - Complete predictions with all original data")
    print(f"  • {simple_filename} - Simplified predictions")
    print(f"  • {top_filename} - Top 20 highest confidence candidates")
    
    # Display top 10 predictions
    print(f"\n🔝 Top 10 Highest Confidence Exoplanet Predictions:")
    print("="*70)
    top_10 = results_df.head(10)
    for i, (_, row) in enumerate(top_10.iterrows(), 1):
        id_col = simple_cols[0]
        print(f"{i:2d}. {row[id_col]:<15} | Confidence: {row['ai_confidence_percentage']:5.1f}% | Prediction: {row['ai_exoplanet_prediction']}")
    
    return results_df

# Example usage function
def run_prediction_example():
    """Example of how to use the predictor"""
    print("\n" + "="*60)
    print("EXAMPLE USAGE")
    print("="*60)
    
    # Look for input files in the directory
    input_files = []
    for file in os.listdir('.'):
        if file.endswith(('.csv', '.xlsx', '.xls')) and 'prediction' not in file.lower():
            input_files.append(file)
    
    if not input_files:
        print("❌ No input spreadsheet files found!")
        print("Please place a .csv, .xlsx, or .xls file in the directory.")
        return
    
    print(f"Found {len(input_files)} potential input files:")
    for i, file in enumerate(input_files, 1):
        print(f"  {i}. {file}")
    
    # Use the first file found
    input_file = input_files[0]
    print(f"\n🚀 Processing: {input_file}")
    
    results = predict_exoplanets(input_file)
    
    if results is not None:
        print(f"\n✅ Successfully generated exoplanet predictions!")
        print("="*60)
    else:
        print(f"\n❌ Failed to generate predictions.")
        print("="*60)


# Run the example
run_prediction_example()
