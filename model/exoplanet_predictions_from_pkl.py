# Generate Exoplanet Predictions Spreadsheet using Saved .pkl Files
print("\n" + "="*50)
print(" "*5 + "EXOPLANET PREDICTIONS FROM SAVED MODEL")
print("="*50)

import pandas as pd
import numpy as np
import joblib
from sklearn.preprocessing import RobustScaler

# Load the saved model (using the ultra-tuned one for best performance)
print("\n📦 Loading saved model...")
try:
    model = joblib.load('ultra_tuned_lightgbm_model.pkl')
    print("✓ Loaded ultra_tuned_lightgbm_model.pkl")
except:
    try:
        model = joblib.load('simple_lightgbm_model.pkl')
        print("✓ Loaded simple_lightgbm_model.pkl")
    except:
        print("❌ No model .pkl files found!")
        exit()

# Load the original data
print("\n📊 Loading Kepler exoplanet data...")
df_original = pd.read_csv('cumulative_2025.10.03_23.35.51.csv', low_memory=False, comment='#')
print(f"✓ Loaded {len(df_original):,} candidates")

# Define the features used in training (based on the notebook)
priority_features = [
    'koi_period',           # Orbital period
    'koi_duration',         # Transit duration
    'koi_depth',            # Transit depth
    'koi_model_snr',        # Signal-to-noise ratio
    'koi_prad',             # Planet radius
    'koi_teq',              # Equilibrium temperature
    'koi_insol',            # Insolation flux
    'koi_impact',           # Impact parameter
    'koi_steff',            # Stellar temperature
    'koi_srad',             # Stellar radius
    'koi_slogg',            # Stellar surface gravity
    'koi_time0bk',          # Transit epoch
]

# Filter to only candidates that have the required features
available_features = [f for f in priority_features if f in df_original.columns]
print(f"✓ Using {len(available_features)} features: {available_features}")

# Create target variable for validation
df_original['label'] = (df_original['koi_disposition'] == 'CONFIRMED').astype(int)

# Filter to candidates with sufficient data
df_filtered = df_original[['kepid', 'koi_name', 'koi_disposition', 'label'] + available_features].copy()
df_filtered = df_filtered.dropna(thresh=len(available_features) * 0.7)

print(f"✓ Found {len(df_filtered):,} candidates with sufficient data")

# Prepare features for prediction
X_predict = df_filtered[available_features].copy()

# Handle missing values
print("\n🔧 Preprocessing data...")
X_predict = X_predict.fillna(X_predict.median())

# Create and fit scaler (since we don't have the saved scaler)
scaler = RobustScaler()
X_predict_scaled = scaler.fit_transform(X_predict)

# Make predictions
print("\n🔮 Making exoplanet predictions...")
predictions = model.predict(X_predict_scaled)
prediction_probabilities = model.predict_proba(X_predict_scaled)[:, 1]

# Create the results dataframe
results_df = pd.DataFrame({
    'kepid': df_filtered['kepid'],
    'koi_name': df_filtered['koi_name'],
    'actual_disposition': df_filtered['koi_disposition'],
    'actual_label': df_filtered['label'],
    'ai_prediction': ['EXOPLANET' if pred == 1 else 'NOT_EXOPLANET' for pred in predictions],
    'ai_label': predictions,
    'confidence_score': prediction_probabilities,
    'confidence_percentage': (prediction_probabilities * 100).round(2)
})

# Add feature values to the results
for feature in available_features:
    results_df[f'{feature}_value'] = df_filtered[feature].values

# Sort by confidence score (highest first)
results_df = results_df.sort_values('confidence_score', ascending=False)

# Create summary statistics
total_candidates = len(results_df)
predicted_exoplanets = (results_df['ai_prediction'] == 'EXOPLANET').sum()
actual_exoplanets = results_df['actual_label'].sum()
high_confidence_exoplanets = results_df[
    (results_df['ai_prediction'] == 'EXOPLANET') & 
    (results_df['confidence_percentage'] >= 80)
].shape[0]

# Calculate accuracy metrics
correct_predictions = (results_df['ai_prediction'] == 'EXOPLANET') == (results_df['actual_label'] == 1)
accuracy = correct_predictions.sum() / len(correct_predictions)

print(f"\n📈 Prediction Summary:")
print(f"  Total candidates analyzed: {total_candidates:,}")
print(f"  Actual exoplanets: {actual_exoplanets:,} ({actual_exoplanets/total_candidates*100:.1f}%)")
print(f"  Predicted exoplanets: {predicted_exoplanets:,} ({predicted_exoplanets/total_candidates*100:.1f}%)")
print(f"  High confidence exoplanets (≥80%): {high_confidence_exoplanets:,}")
print(f"  Prediction accuracy: {accuracy*100:.1f}%")

# Save the main results spreadsheet
output_filename = 'ai_exoplanet_predictions_from_pkl.csv'
results_df.to_csv(output_filename, index=False)

# Create a simplified version for easy viewing
simple_results = results_df[['kepid', 'koi_name', 'ai_prediction', 'confidence_percentage', 'actual_disposition']].copy()
simple_filename = 'ai_exoplanet_predictions_simple_from_pkl.csv'
simple_results.to_csv(simple_filename, index=False)

# Create top candidates list
top_candidates = results_df.head(20)[['kepid', 'koi_name', 'ai_prediction', 'confidence_percentage', 'actual_disposition']].copy()
top_filename = 'top_20_exoplanet_candidates_from_pkl.csv'
top_candidates.to_csv(top_filename, index=False)

# Create high confidence exoplanets list
high_conf_exoplanets = results_df[
    (results_df['ai_prediction'] == 'EXOPLANET') & 
    (results_df['confidence_percentage'] >= 80)
][['kepid', 'koi_name', 'confidence_percentage', 'actual_disposition']].copy()
high_conf_filename = 'high_confidence_exoplanets_from_pkl.csv'
high_conf_exoplanets.to_csv(high_conf_filename, index=False)

print(f"\n💾 Spreadsheet files created:")
print(f"  • {output_filename} - Complete predictions with all features")
print(f"  • {simple_filename} - Simplified predictions")
print(f"  • {top_filename} - Top 20 highest confidence candidates")
print(f"  • {high_conf_filename} - High confidence exoplanet predictions")

# Display top 10 predictions
print(f"\n🔝 Top 10 Highest Confidence Exoplanet Predictions:")
print("="*80)
top_10 = results_df.head(10)
for i, (_, row) in enumerate(top_10.iterrows(), 1):
    status = "✓" if row['actual_label'] == 1 else "✗"
    print(f"{i:2d}. {row['koi_name']:<15} | Confidence: {row['confidence_percentage']:5.1f}% | Actual: {row['actual_disposition']:<12} | {status}")

# Show some interesting cases
print(f"\n🔍 Interesting Cases:")
print("="*50)

# High confidence predictions that are actually confirmed
confirmed_high_conf = results_df[
    (results_df['ai_prediction'] == 'EXOPLANET') & 
    (results_df['confidence_percentage'] >= 90) &
    (results_df['actual_disposition'] == 'CONFIRMED')
]
print(f"High confidence predictions that are confirmed: {len(confirmed_high_conf)}")

# High confidence predictions that are false positives
false_positives = results_df[
    (results_df['ai_prediction'] == 'EXOPLANET') & 
    (results_df['confidence_percentage'] >= 80) &
    (results_df['actual_disposition'] != 'CONFIRMED')
]
print(f"High confidence false positives: {len(false_positives)}")

# Missed exoplanets (low confidence on actual exoplanets)
missed_exoplanets = results_df[
    (results_df['actual_disposition'] == 'CONFIRMED') &
    (results_df['confidence_percentage'] < 50)
]
print(f"Missed exoplanets (low confidence): {len(missed_exoplanets)}")

print(f"\n✅ Exoplanet predictions spreadsheet ready!")
print("="*50)
