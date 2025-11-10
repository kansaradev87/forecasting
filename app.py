# """
# 🚀 INDIAN MONSOON FORECASTING API
# Complete Flask backend with NASA POWER integration
# """

# from flask import Flask, request, jsonify, send_from_directory
# from flask_cors import CORS
# from datetime import datetime, timedelta
# import joblib
# import pandas as pd
# import numpy as np
# import requests
# import os
# import xgboost as xgb
# from location_data import get_countries, get_states, get_cities, get_popular_regions

# app = Flask(__name__)
# CORS(app)

# # Try to load optimized model
# try:
#     model = joblib.load('models/monsoon_model_xgboost.pkl')
#     feature_names = joblib.load('models/feature_names_xgboost.pkl')
#     print("🚀 OPTIMIZED XGBoost Model loaded successfully!")
#     print(f"📊 Model expects {len(feature_names)} features")
# except Exception as e:
#     print(f"⚠ Model loading error: {e}")
#     print("💡 Please run train_model.py first")
#     model = None
#     feature_names = []

# class NASAPowerAPI:
#     """NASA POWER API for Indian locations"""
    
#     BASE_URL = "https://power.larc.nasa.gov/api/temporal/daily/point"
    
#     PARAMETERS = [
#         'PRECTOTCORR',  # Precipitation
#         'T2M',          # Temperature
#         'RH2M',         # Humidity
#         'WS10M',        # Wind Speed
#         'PS',           # Pressure
#     ]
    
#     @classmethod
#     def fetch_clean_data(cls, latitude, longitude, days=60):
#         """Fetch and clean NASA POWER data"""
#         end_date = datetime.now()
#         start_date = end_date - timedelta(days=days)
        
#         params = {
#             'parameters': ','.join(cls.PARAMETERS),
#             'community': 'ag',
#             'longitude': longitude,
#             'latitude': latitude,
#             'start': start_date.strftime('%Y%m%d'),
#             'end': end_date.strftime('%Y%m%d'),
#             'format': 'JSON'
#         }
        
#         try:
#             print(f"📡 Fetching {days} days of data for ({latitude}, {longitude})...")
#             response = requests.get(cls.BASE_URL, params=params, timeout=30)
#             response.raise_for_status()
            
#             data = response.json()
            
#             if 'properties' not in data or 'parameter' not in data['properties']:
#                 print("❌ No valid data in response")
#                 return None
                
#             parameter_data = data['properties']['parameter']
            
#             if cls.PARAMETERS[0] not in parameter_data:
#                 print("❌ No precipitation data available")
#                 return None
                
#             dates = list(parameter_data[cls.PARAMETERS[0]].keys())
            
#             if not dates:
#                 print("❌ No dates in response")
#                 return None
            
#             records = []
            
#             for date in dates:
#                 record = {'date': datetime.strptime(date, '%Y%m%d')}
                
#                 for param in cls.PARAMETERS:
#                     value = parameter_data[param].get(date, np.nan)
                    
#                     # Handle NASA POWER missing values
#                     if value in [-999, None, '']:
#                         value = np.nan
                    
#                     record[param] = value
                
#                 records.append(record)
            
#             df = pd.DataFrame(records)
            
#             # Rename columns
#             column_mapping = {
#                 'PRECTOTCORR': 'rainfall',
#                 'T2M': 'temperature',
#                 'RH2M': 'humidity',
#                 'WS10M': 'wind_speed',
#                 'PS': 'pressure',
#             }
            
#             df = df.rename(columns=column_mapping)
            
#             # Data quality report
#             print(f"✅ Data fetched: {len(df)} records")
            
#             # Clean data
#             df = cls.clean_dataframe(df)
            
#             return df
            
#         except Exception as e:
#             print(f"❌ NASA POWER API error: {e}")
#             return None
    
#     @staticmethod
#     def clean_dataframe(df):
#         """Clean and fill missing values"""
#         df = df.copy()
        
#         # Fill missing values
#         for col in ['temperature', 'humidity', 'pressure', 'wind_speed']:
#             if col in df.columns:
#                 df[col] = df[col].ffill().bfill()
                
#                 # Reasonable defaults for India
#                 if col == 'temperature':
#                     df[col] = df[col].fillna(27.0)
#                 elif col == 'humidity':
#                     df[col] = df[col].fillna(65.0)
#                 elif col == 'pressure':
#                     df[col] = df[col].fillna(101.3)
#                 elif col == 'wind_speed':
#                     df[col] = df[col].fillna(3.0)
        
#         # For rainfall, 0 is reasonable for missing
#         if 'rainfall' in df.columns:
#             df['rainfall'] = df['rainfall'].fillna(0)
        
#         return df

# def create_prediction_features(df):
#     """Create features for prediction"""
#     df = df.copy()
    
#     # Ensure date is datetime
#     df['date'] = pd.to_datetime(df['date'])
#     df = df.sort_values('date').reset_index(drop=True)
    
#     # 1. Basic temporal features
#     df['month'] = df['date'].dt.month
#     df['day_of_year'] = df['date'].dt.dayofyear
#     df['day_of_year_sin'] = np.sin(2 * np.pi * df['day_of_year'] / 365)
#     df['day_of_year_cos'] = np.cos(2 * np.pi * df['day_of_year'] / 365)
    
#     # 2. Indian monsoon progression
#     df['days_since_june1'] = (df['date'] - pd.to_datetime(df['date'].dt.year.astype(str) + '-06-01')).dt.days
#     df['monsoon_progress'] = df['days_since_june1'].clip(lower=0, upper=122) / 122
    
#     # 3. Rolling statistics
#     windows = [3, 7, 14]
#     for window in windows:
#         if 'rainfall' in df.columns:
#             df[f'rainfall_ma{window}'] = df['rainfall'].rolling(window, min_periods=1).mean()
#         if 'temperature' in df.columns:
#             df[f'temperature_ma{window}'] = df['temperature'].rolling(window, min_periods=1).mean()
#         if 'humidity' in df.columns:
#             df[f'humidity_ma{window}'] = df['humidity'].rolling(window, min_periods=1).mean()
    
#     # 4. Lag features
#     lags = [1, 2, 3, 7]
#     for lag in lags:
#         if 'rainfall' in df.columns:
#             df[f'rainfall_lag{lag}'] = df['rainfall'].shift(lag)
#         if 'temperature' in df.columns:
#             df[f'temperature_lag{lag}'] = df['temperature'].shift(lag)
#         if 'humidity' in df.columns:
#             df[f'humidity_lag{lag}'] = df['humidity'].shift(lag)
    
#     # 5. Change features
#     if 'temperature' in df.columns:
#         df['temperature_change'] = df['temperature'].diff()
#     if 'pressure' in df.columns:
#         df['pressure_change'] = df['pressure'].diff()
#     if 'humidity' in df.columns:
#         df['humidity_change'] = df['humidity'].diff()
    
#     # 6. Indian seasonal markers
#     df['is_pre_monsoon'] = ((df['month'] >= 3) & (df['month'] <= 5)).astype(int)
#     df['is_monsoon_season'] = ((df['month'] >= 6) & (df['month'] <= 9)).astype(int)
#     df['is_post_monsoon'] = ((df['month'] >= 10) & (df['month'] <= 12)).astype(int)
    
#     # 7. Weather interactions
#     df['temp_humidity_index'] = df['temperature'] * (df['humidity'] / 100)
#     df['rain_wind_interaction'] = df['rainfall'] * df['wind_speed']
    
#     # 8. Cumulative rainfall
#     df['cumulative_rainfall_7d'] = df['rainfall'].rolling(7, min_periods=1).sum()
#     df['cumulative_rainfall_30d'] = df['rainfall'].rolling(30, min_periods=1).sum()
    
#     # Fill NaN values
#     df = df.ffill().bfill().fillna(0)
#     df = df.replace([np.inf, -np.inf], 0)
    
#     return df

# def generate_farming_advice(probability, month, location_name, current_weather):
#     """Generate contextual farming advice"""
    
#     # Determine season
#     if month in [6, 7, 8, 9]:
#         season = "Southwest Monsoon Season"
#         season_context = "🌧️ Peak monsoon period (June-September)"
#     elif month in [3, 4, 5]:
#         season = "Pre-Monsoon Season"
#         season_context = "☀️ Pre-monsoon period - monsoon onset expected soon"
#     elif month in [10, 11]:
#         season = "Post-Monsoon/Northeast Monsoon"
#         season_context = "🍂 Post-monsoon period - retreating monsoon"
#     else:
#         season = "Winter Season"
#         season_context = "❄️ Winter period - monsoon inactive"
    
#     # Generate advice based on probability
#     if probability >= 0.7:
#         level = "HIGH"
#         message = f"Strong monsoon activity predicted for {location_name}!"
#         advice = "Prepare for significant rainfall. Ensure proper drainage systems are in place."
#         crops = ["Rice", "Maize", "Cotton", "Sugarcane", "Groundnut", "Soybean"]
#         actions = [
#             "🌱 Plant water-intensive crops like rice and sugarcane",
#             "🚜 Prepare fields with proper drainage channels",
#             "💧 Install water harvesting systems to capture excess rainfall",
#             "🔧 Check irrigation equipment for monsoon season",
#             "📦 Store seeds in waterproof containers",
#             "🛡️ Apply preventive fungicides to protect crops from excess moisture"
#         ]
#         timeline = "Next 7-14 days - Immediate preparation recommended"
#         risk_level = "Low risk of drought, prepare for potential flooding"
        
#     elif probability >= 0.5:
#         level = "MEDIUM HIGH"
#         message = f"Moderate to high monsoon activity expected in {location_name}."
#         advice = "Good conditions for most crops. Monitor weather closely."
#         crops = ["Rice", "Cotton", "Maize", "Pulses", "Vegetables", "Millets"]
#         actions = [
#             "🌾 Plant medium water-requirement crops",
#             "📊 Monitor soil moisture levels regularly",
#             "🌡️ Track temperature and humidity changes",
#             "💧 Maintain balanced irrigation schedules",
#             "🌿 Plant cover crops to prevent soil erosion",
#             "📅 Plan staggered planting for continuous harvest"
#         ]
#         timeline = "Next 14-21 days - Good planting window"
#         risk_level = "Moderate - balanced conditions expected"
        
#     elif probability >= 0.3:
#         level = "MEDIUM"
#         message = f"Uncertain monsoon patterns predicted for {location_name}."
#         advice = "Exercise caution. Opt for drought-resistant crops and maintain irrigation readiness."
#         crops = ["Millets", "Sorghum", "Groundnut", "Pulses", "Cotton"]
#         actions = [
#             "🏜️ Focus on drought-resistant crop varieties",
#             "💦 Ensure irrigation systems are fully operational",
#             "🌱 Use drip irrigation for water efficiency",
#             "🛢️ Build water storage capacity",
#             "📈 Diversify crop portfolio to manage risk",
#             "🔬 Consider soil moisture retention techniques"
#         ]
#         timeline = "Next 21-30 days - Exercise caution"
#         risk_level = "Moderate to High - prepare for variable conditions"
        
#     else:
#         level = "LOW"
#         message = f"Low monsoon probability for {location_name}. Drought conditions possible."
#         advice = "Critical: Prioritize drought-resistant crops and water conservation."
#         crops = ["Millets", "Sorghum", "Groundnut", "Chickpea", "Sesame"]
#         actions = [
#             "🌵 Plant only drought-resistant crops",
#             "💧 Implement strict water conservation measures",
#             "🚰 Maximize irrigation efficiency with drip systems",
#             "🌾 Reduce crop area to match water availability",
#             "📊 Monitor groundwater levels closely",
#             "🔄 Consider crop insurance for risk management",
#             "🌱 Use mulching to retain soil moisture"
#         ]
#         timeline = "Immediate action required - next 7 days"
#         risk_level = "HIGH - Drought conditions likely"
    
#     return {
#         "level": level,
#         "message": message,
#         "advice": advice,
#         "crops": crops,
#         "actions": actions,
#         "season": season,
#         "season_context": season_context,
#         "timeline": timeline,
#         "risk_level": risk_level
#     }

# # API Routes

# @app.route('/')
# def home():
#     """Serve the HTML dashboard"""
#     return send_from_directory('.', 'index.html')

# @app.route('/api/health', methods=['GET'])
# def health_check():
#     """API health check"""
#     return jsonify({
#         'status': 'online',
#         'model_loaded': model is not None,
#         'features': len(feature_names) if feature_names else 0,
#         'timestamp': datetime.now().isoformat()
#     })

# @app.route('/api/locations/countries', methods=['GET'])
# def get_countries_route():
#     """Get available countries"""
#     try:
#         countries = get_countries()
#         return jsonify({'countries': countries})
#     except Exception as e:
#         return jsonify({'error': str(e)}), 500

# @app.route('/api/locations/states/<country>', methods=['GET'])
# def get_states_route(country):
#     """Get states for a country"""
#     try:
#         states = get_states(country)
#         return jsonify({'states': states})
#     except Exception as e:
#         return jsonify({'error': str(e)}), 500

# @app.route('/api/locations/cities/<country>/<state>', methods=['GET'])
# def get_cities_route(country, state):
#     """Get cities for a state"""
#     try:
#         cities = get_cities(country, state)
#         return jsonify({'cities': cities})
#     except Exception as e:
#         return jsonify({'error': str(e)}), 500

# @app.route('/api/locations/popular', methods=['GET'])
# def get_popular_route():
#     """Get popular agricultural regions"""
#     try:
#         regions = get_popular_regions()
#         # Add country field for consistency
#         for region in regions:
#             region['country'] = 'India'
#         return jsonify({'regions': regions})
#     except Exception as e:
#         return jsonify({'error': str(e)}), 500

# @app.route('/api/forecast', methods=['POST'])
# def get_forecast():
#     """Get monsoon forecast for a location"""
#     try:
#         data = request.json
#         latitude = float(data.get('latitude'))
#         longitude = float(data.get('longitude'))
#         location_name = data.get('location_name', 'Unknown Location')
        
#         print(f"\n🎯 Forecast request: {location_name} ({latitude}, {longitude})")
        
#         # Check if model is loaded
#         if model is None or not feature_names:
#             return jsonify({
#                 'error': 'Model not loaded. Please train the model first by running train_model.py'
#             }), 503
        
#         # Fetch NASA POWER data
#         df = NASAPowerAPI.fetch_clean_data(latitude, longitude, days=60)
        
#         if df is None or len(df) < 10:
#             return jsonify({
#                 'error': 'Unable to fetch sufficient weather data for this location'
#             }), 500
        
#         # Create features
#         df_features = create_prediction_features(df)
        
#         # Get most recent data point for prediction
#         latest_data = df_features.iloc[-1:].copy()
        
#         # Ensure all required features are present
#         missing_features = set(feature_names) - set(latest_data.columns)
#         if missing_features:
#             print(f"⚠️ Missing features: {missing_features}")
#             for feature in missing_features:
#                 latest_data[feature] = 0
        
#         # Select only the features used by the model
#         X_pred = latest_data[feature_names]
        
#         # Make prediction
#         prediction = model.predict(X_pred)[0]
#         probability = model.predict_proba(X_pred)[0][1]
        
#         print(f"📊 Prediction: {prediction}, Probability: {probability:.3f}")
        
#         # Get current weather from latest data
#         latest_raw = df.iloc[-1]
#         current_weather = {
#             'temperature': f"{latest_raw['temperature']:.1f}°C",
#             'humidity': f"{latest_raw['humidity']:.1f}%",
#             'rainfall': f"{latest_raw['rainfall']:.1f}mm",
#             'wind_speed': f"{latest_raw['wind_speed']:.1f}m/s"
#         }
        
#         # Determine confidence level
#         if probability >= 0.8 or probability <= 0.2:
#             confidence = "HIGH"
#         elif probability >= 0.6 or probability <= 0.4:
#             confidence = "MEDIUM"
#         else:
#             confidence = "LOW"
        
#         # Generate farming advice
#         current_month = datetime.now().month
#         advice = generate_farming_advice(probability, current_month, location_name, current_weather)
        
#         # Prepare response
#         response = {
#             'success': True,
#             'location': {
#                 'name': location_name,
#                 'latitude': latitude,
#                 'longitude': longitude,
#                 'coordinates': f"{latitude:.4f}, {longitude:.4f}"
#             },
#             'forecast': {
#                 'prediction': int(prediction),
#                 'monsoon_probability': float(probability),
#                 'confidence': confidence,
#                 'forecast_date': datetime.now().isoformat()
#             },
#             'current_weather': current_weather,
#             'advice': advice,
#             'data_quality': {
#                 'records_used': len(df),
#                 'data_source': 'NASA POWER Satellite',
#                 'model': 'XGBoost Optimized',
#                 'last_update': df['date'].max().strftime('%Y-%m-%d')
#             }
#         }
        
#         print(f"✅ Forecast generated successfully for {location_name}")
#         return jsonify(response)
        
#     except Exception as e:
#         print(f"❌ Error generating forecast: {e}")
#         import traceback
#         traceback.print_exc()
#         return jsonify({
#             'error': f'Error generating forecast: {str(e)}'
#         }), 500

# if __name__ == '__main__':
#     print("\n" + "="*60)
#     print("🌧️ INDIAN MONSOON FORECASTING API")
#     print("="*60)
#     print("🚀 Starting Flask server...")
#     print("📡 API will be available at: http://localhost:5000")
#     print("🌐 Open your browser and navigate to: http://localhost:5000")
#     print("="*60 + "\n")
    
#     app.run(debug=True, host='0.0.0.0', port=5000)
"""
🚀 AI-DRIVEN MONSOON FORECASTING API
Future date predictions for farmers with multi-day forecasts
"""

from flask import Flask, request, jsonify, send_from_directory
from flask_cors import CORS
from datetime import datetime, timedelta
import joblib
import pandas as pd
import numpy as np
import requests
import os
import xgboost as xgb
from location_data import get_countries, get_states, get_cities, get_popular_regions

app = Flask(__name__)
CORS(app)

# Load trained model
try:
    model = joblib.load('models/monsoon_model_xgboost.pkl')
    feature_names = joblib.load('models/feature_names_xgboost.pkl')
    print("🚀 XGBoost Model loaded successfully!")
    print(f"📊 Model expects {len(feature_names)} features")
except Exception as e:
    print(f"⚠ Model loading error: {e}")
    print("💡 Please run train_model.py first")
    model = None
    feature_names = []

class NASAPowerAPI:
    """NASA POWER API for weather data"""
    
    BASE_URL = "https://power.larc.nasa.gov/api/temporal/daily/point"
    
    PARAMETERS = [
        'PRECTOTCORR',  # Precipitation
        'T2M',          # Temperature
        'RH2M',         # Humidity
        'WS10M',        # Wind Speed
        'PS',           # Pressure
    ]
    
    @classmethod
    def fetch_clean_data(cls, latitude, longitude, days=90):
        """Fetch historical data for predictions"""
        end_date = datetime.now()
        start_date = end_date - timedelta(days=days)
        
        params = {
            'parameters': ','.join(cls.PARAMETERS),
            'community': 'ag',
            'longitude': longitude,
            'latitude': latitude,
            'start': start_date.strftime('%Y%m%d'),
            'end': end_date.strftime('%Y%m%d'),
            'format': 'JSON'
        }
        
        try:
            print(f"📡 Fetching {days} days of data...")
            response = requests.get(cls.BASE_URL, params=params, timeout=30)
            response.raise_for_status()
            
            data = response.json()
            
            if 'properties' not in data or 'parameter' not in data['properties']:
                return None
                
            parameter_data = data['properties']['parameter']
            
            if cls.PARAMETERS[0] not in parameter_data:
                return None
                
            dates = list(parameter_data[cls.PARAMETERS[0]].keys())
            
            if not dates:
                return None
            
            records = []
            
            for date in dates:
                record = {'date': datetime.strptime(date, '%Y%m%d')}
                
                for param in cls.PARAMETERS:
                    value = parameter_data[param].get(date, np.nan)
                    if value in [-999, None, '']:
                        value = np.nan
                    record[param] = value
                
                records.append(record)
            
            df = pd.DataFrame(records)
            
            column_mapping = {
                'PRECTOTCORR': 'rainfall',
                'T2M': 'temperature',
                'RH2M': 'humidity',
                'WS10M': 'wind_speed',
                'PS': 'pressure',
            }
            
            df = df.rename(columns=column_mapping)
            df = cls.clean_dataframe(df)
            
            return df
            
        except Exception as e:
            print(f"❌ NASA POWER API error: {e}")
            return None
    
    @staticmethod
    def clean_dataframe(df):
        """Clean and fill missing values"""
        df = df.copy()
        
        for col in ['temperature', 'humidity', 'pressure', 'wind_speed']:
            if col in df.columns:
                df[col] = df[col].ffill().bfill()
                
                if col == 'temperature':
                    df[col] = df[col].fillna(27.0)
                elif col == 'humidity':
                    df[col] = df[col].fillna(65.0)
                elif col == 'pressure':
                    df[col] = df[col].fillna(101.3)
                elif col == 'wind_speed':
                    df[col] = df[col].fillna(3.0)
        
        if 'rainfall' in df.columns:
            df['rainfall'] = df['rainfall'].fillna(0)
        
        return df

def create_prediction_features(df):
    """Create features for prediction"""
    df = df.copy()
    df['date'] = pd.to_datetime(df['date'])
    df = df.sort_values('date').reset_index(drop=True)
    
    # Temporal features
    df['month'] = df['date'].dt.month
    df['day_of_year'] = df['date'].dt.dayofyear
    df['day_of_year_sin'] = np.sin(2 * np.pi * df['day_of_year'] / 365)
    df['day_of_year_cos'] = np.cos(2 * np.pi * df['day_of_year'] / 365)
    
    # Monsoon progression
    df['days_since_june1'] = (df['date'] - pd.to_datetime(df['date'].dt.year.astype(str) + '-06-01')).dt.days
    df['monsoon_progress'] = df['days_since_june1'].clip(lower=0, upper=122) / 122
    
    # Rolling statistics
    windows = [3, 7, 14]
    for window in windows:
        if 'rainfall' in df.columns:
            df[f'rainfall_ma{window}'] = df['rainfall'].rolling(window, min_periods=1).mean()
        if 'temperature' in df.columns:
            df[f'temperature_ma{window}'] = df['temperature'].rolling(window, min_periods=1).mean()
        if 'humidity' in df.columns:
            df[f'humidity_ma{window}'] = df['humidity'].rolling(window, min_periods=1).mean()
    
    # Lag features
    lags = [1, 2, 3, 7]
    for lag in lags:
        if 'rainfall' in df.columns:
            df[f'rainfall_lag{lag}'] = df['rainfall'].shift(lag)
        if 'temperature' in df.columns:
            df[f'temperature_lag{lag}'] = df['temperature'].shift(lag)
        if 'humidity' in df.columns:
            df[f'humidity_lag{lag}'] = df['humidity'].shift(lag)
    
    # Change features
    if 'temperature' in df.columns:
        df['temperature_change'] = df['temperature'].diff()
    if 'pressure' in df.columns:
        df['pressure_change'] = df['pressure'].diff()
    if 'humidity' in df.columns:
        df['humidity_change'] = df['humidity'].diff()
    
    # Seasonal markers
    df['is_pre_monsoon'] = ((df['month'] >= 3) & (df['month'] <= 5)).astype(int)
    df['is_monsoon_season'] = ((df['month'] >= 6) & (df['month'] <= 9)).astype(int)
    df['is_post_monsoon'] = ((df['month'] >= 10) & (df['month'] <= 12)).astype(int)
    
    # Weather interactions
    df['temp_humidity_index'] = df['temperature'] * (df['humidity'] / 100)
    df['rain_wind_interaction'] = df['rainfall'] * df['wind_speed']
    
    # Cumulative rainfall
    df['cumulative_rainfall_7d'] = df['rainfall'].rolling(7, min_periods=1).sum()
    df['cumulative_rainfall_30d'] = df['rainfall'].rolling(30, min_periods=1).sum()
    
    df = df.ffill().bfill().fillna(0)
    df = df.replace([np.inf, -np.inf], 0)
    
    return df

def predict_future_dates(df_historical, target_date, model, feature_names):
    """Predict monsoon for future dates using historical patterns"""
    df = df_historical.copy()
    
    # Create feature-rich dataset
    df_features = create_prediction_features(df)
    
    # Get latest values for projection
    latest_row = df_features.iloc[-1].copy()
    
    # Create future prediction rows
    predictions = []
    current_date = df['date'].max()
    
    while current_date < target_date:
        current_date += timedelta(days=1)
        
        # Create new row with projected features
        new_row = latest_row.copy()
        new_row['date'] = current_date
        new_row['month'] = current_date.month
        new_row['day_of_year'] = current_date.timetuple().tm_yday
        new_row['day_of_year_sin'] = np.sin(2 * np.pi * new_row['day_of_year'] / 365)
        new_row['day_of_year_cos'] = np.cos(2 * np.pi * new_row['day_of_year'] / 365)
        
        # Update monsoon progression
        june1 = datetime(current_date.year, 6, 1)
        new_row['days_since_june1'] = (current_date - june1).days
        new_row['monsoon_progress'] = max(0, min(new_row['days_since_june1'] / 122, 1))
        
        # Update seasonal markers
        new_row['is_pre_monsoon'] = 1 if 3 <= current_date.month <= 5 else 0
        new_row['is_monsoon_season'] = 1 if 6 <= current_date.month <= 9 else 0
        new_row['is_post_monsoon'] = 1 if current_date.month >= 10 or current_date.month <= 2 else 0
        
        # Make prediction
        X_pred = pd.DataFrame([new_row[feature_names]])
        prob = model.predict_proba(X_pred)[0][1]
        pred = model.predict(X_pred)[0]
        
        predictions.append({
            'date': current_date,
            'probability': float(prob),
            'prediction': int(pred)
        })
        
        # Update latest_row for next iteration
        latest_row = new_row
    
    return predictions

def generate_farming_advice(probability, month, location_name, forecast_date, days_ahead):
    """Generate farming advice based on prediction"""
    
    # Determine season
    if month in [6, 7, 8, 9]:
        season = "Southwest Monsoon Season"
        season_context = f"🌧️ Peak monsoon period (June-September) - Forecast for {days_ahead} days ahead"
    elif month in [3, 4, 5]:
        season = "Pre-Monsoon Season"
        season_context = f"☀️ Pre-monsoon period - Monsoon onset prediction for {days_ahead} days ahead"
    elif month in [10, 11]:
        season = "Post-Monsoon/Northeast Monsoon"
        season_context = f"🍂 Post-monsoon period - Forecast for {days_ahead} days ahead"
    else:
        season = "Winter Season"
        season_context = f"❄️ Winter period - Forecast for {days_ahead} days ahead"
    
    if probability >= 0.7:
        level = "HIGH"
        message = f"Strong monsoon activity predicted for {location_name} on {forecast_date}!"
        advice = "Heavy rainfall expected. Prepare drainage, protect crops from excess water."
        crops = ["Rice", "Maize", "Cotton", "Sugarcane", "Groundnut", "Soybean"]
        actions = [
            "🌱 Perfect time for planting water-intensive crops",
            "🚜 Ensure proper field drainage to prevent waterlogging",
            "💧 Set up rainwater harvesting systems",
            "🔧 Inspect irrigation equipment before monsoon arrives",
            "📦 Protect stored seeds from moisture",
            "🛡️ Apply preventive fungicides for crop protection"
        ]
        timeline = f"Prepare immediately - monsoon expected in {days_ahead} days"
        risk_level = "Low drought risk, prepare for potential flooding"
        
    elif probability >= 0.5:
        level = "MEDIUM HIGH"
        message = f"Moderate to high monsoon activity expected in {location_name} by {forecast_date}."
        advice = "Good conditions predicted. Plan crop activities accordingly."
        crops = ["Rice", "Cotton", "Maize", "Pulses", "Vegetables", "Millets"]
        actions = [
            "🌾 Good window for planting medium water-requirement crops",
            "📊 Start soil preparation now",
            "🌡️ Monitor weather updates daily",
            "💧 Prepare irrigation as backup",
            "🌿 Consider staggered planting",
            "📅 Plan harvesting schedule for current crops"
        ]
        timeline = f"Start preparation now - activity expected in {days_ahead} days"
        risk_level = "Moderate - balanced conditions predicted"
        
    elif probability >= 0.3:
        level = "MEDIUM"
        message = f"Uncertain monsoon patterns predicted for {location_name} around {forecast_date}."
        advice = "Exercise caution. Maintain irrigation readiness as backup."
        crops = ["Millets", "Sorghum", "Groundnut", "Pulses", "Cotton"]
        actions = [
            "🏜️ Consider drought-resistant varieties as backup",
            "💦 Ensure irrigation systems are operational",
            "🌱 Use drip irrigation for efficiency",
            "🛢️ Build water storage capacity",
            "📈 Diversify crop portfolio",
            "🔬 Test soil moisture regularly"
        ]
        timeline = f"Prepare for uncertainty over next {days_ahead} days"
        risk_level = "Moderate to High - prepare for variable conditions"
        
    else:
        level = "LOW"
        message = f"Low monsoon probability for {location_name} on {forecast_date}. Dry conditions likely."
        advice = "Critical: Prioritize drought management strategies."
        crops = ["Millets", "Sorghum", "Groundnut", "Chickpea", "Sesame"]
        actions = [
            "🌵 Plant only drought-resistant crops",
            "💧 Implement water conservation measures NOW",
            "🚰 Maximize drip irrigation efficiency",
            "🌾 Reduce planted area to match water availability",
            "📊 Monitor groundwater levels",
            "🔄 Consider crop insurance",
            "🌱 Apply mulching to retain soil moisture"
        ]
        timeline = f"Immediate action required - dry period ahead ({days_ahead} days)"
        risk_level = "HIGH - Drought conditions very likely"
    
    return {
        "level": level,
        "message": message,
        "advice": advice,
        "crops": crops,
        "actions": actions,
        "season": season,
        "season_context": season_context,
        "timeline": timeline,
        "risk_level": risk_level
    }

# API Routes

@app.route('/')
def home():
    return send_from_directory('.', 'index.html')

@app.route('/api/health', methods=['GET'])
def health_check():
    return jsonify({
        'status': 'online',
        'model_loaded': model is not None,
        'features': len(feature_names) if feature_names else 0,
        'timestamp': datetime.now().isoformat()
    })

@app.route('/api/locations/countries', methods=['GET'])
def get_countries_route():
    try:
        countries = get_countries()
        return jsonify({'countries': countries})
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/locations/states/<country>', methods=['GET'])
def get_states_route(country):
    try:
        states = get_states(country)
        return jsonify({'states': states})
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/locations/cities/<country>/<state>', methods=['GET'])
def get_cities_route(country, state):
    try:
        cities = get_cities(country, state)
        return jsonify({'cities': cities})
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/locations/popular', methods=['GET'])
def get_popular_route():
    try:
        regions = get_popular_regions()
        for region in regions:
            region['country'] = 'India'
        return jsonify({'regions': regions})
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/forecast', methods=['POST'])
def get_forecast():
    """Get monsoon forecast for specific future date"""
    try:
        data = request.json
        latitude = float(data.get('latitude'))
        longitude = float(data.get('longitude'))
        location_name = data.get('location_name', 'Unknown Location')
        forecast_days = int(data.get('forecast_days', 7))  # Default 7 days ahead
        
        print(f"\n🎯 Forecast request: {location_name} ({latitude}, {longitude}) - {forecast_days} days ahead")
        
        if model is None or not feature_names:
            return jsonify({
                'error': 'Model not loaded. Please train the model first.'
            }), 503
        
        # Fetch historical data
        df = NASAPowerAPI.fetch_clean_data(latitude, longitude, days=90)
        
        if df is None or len(df) < 30:
            return jsonify({
                'error': 'Unable to fetch sufficient weather data'
            }), 500
        
        # Calculate target date
        target_date = datetime.now() + timedelta(days=forecast_days)
        
        # Get predictions for future dates
        future_predictions = predict_future_dates(df, target_date, model, feature_names)
        
        if not future_predictions:
            return jsonify({'error': 'Unable to generate forecast'}), 500
        
        # Get target date prediction
        target_prediction = future_predictions[-1]
        probability = target_prediction['probability']
        
        # Get current weather
        latest_data = df.iloc[-1]
        current_weather = {
            'temperature': f"{latest_data['temperature']:.1f}°C",
            'humidity': f"{latest_data['humidity']:.1f}%",
            'rainfall': f"{latest_data['rainfall']:.1f}mm",
            'wind_speed': f"{latest_data['wind_speed']:.1f}m/s",
            'date': latest_data['date'].strftime('%Y-%m-%d')
        }
        
        # Confidence level
        if probability >= 0.8 or probability <= 0.2:
            confidence = "HIGH"
        elif probability >= 0.6 or probability <= 0.4:
            confidence = "MEDIUM"
        else:
            confidence = "LOW"
        
        # Generate advice
        advice = generate_farming_advice(
            probability, 
            target_date.month, 
            location_name,
            target_date.strftime('%B %d, %Y'),
            forecast_days
        )
        
        # Create 7-day forecast summary
        daily_forecast = []
        step = max(1, len(future_predictions) // 7)
        for i in range(0, len(future_predictions), step):
            if len(daily_forecast) >= 7:
                break
            pred = future_predictions[i]
            daily_forecast.append({
                'date': pred['date'].strftime('%Y-%m-%d'),
                'day': pred['date'].strftime('%a'),
                'probability': round(pred['probability'] * 100, 1),
                'prediction': 'Rain Likely' if pred['prediction'] == 1 else 'Dry'
            })
        
        response = {
            'success': True,
            'location': {
                'name': location_name,
                'latitude': latitude,
                'longitude': longitude
            },
            'forecast': {
                'target_date': target_date.strftime('%Y-%m-%d'),
                'days_ahead': forecast_days,
                'monsoon_probability': float(probability),
                'prediction': 'Rain Likely' if target_prediction['prediction'] == 1 else 'Dry Conditions',
                'confidence': confidence,
                'forecast_generated': datetime.now().isoformat()
            },
            'daily_forecast': daily_forecast,
            'current_weather': current_weather,
            'advice': advice,
            'data_quality': {
                'historical_records': len(df),
                'data_source': 'NASA POWER Satellite',
                'model': 'XGBoost AI',
                'last_data_date': df['date'].max().strftime('%Y-%m-%d')
            }
        }
        
        print(f"✅ Forecast generated: {probability:.1%} probability for {target_date.strftime('%Y-%m-%d')}")
        return jsonify(response)
        
    except Exception as e:
        print(f"❌ Error: {e}")
        import traceback
        traceback.print_exc()
        return jsonify({'error': f'Error generating forecast: {str(e)}'}), 500

if __name__ == '__main__':
    print("\n" + "="*60)
    print("🌧️ AI-DRIVEN MONSOON FORECASTING API")
    print("="*60)
    print("🚀 Starting Flask server...")
    print("📡 API: http://localhost:5000")
    print("🌐 Dashboard: http://localhost:5000")
    print("="*60 + "\n")
    
    app.run(debug=True, host='0.0.0.0', port=5000)