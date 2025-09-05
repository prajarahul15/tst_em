"""
Enhanced Forecasting Module
- Univariate: Uses only Actual values (from fixed_forecasting.py)
- Multivariate: Uses Actual + external business variables from MV Parameter.xlsx
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import mean_absolute_percentage_error, mean_absolute_error, r2_score
import plotly.graph_objects as go
import plotly.express as px
from datetime import datetime, timedelta
import warnings
warnings.filterwarnings('ignore')

def load_mv_data():
    """Load MV Parameter data with external business variables"""
    try:
        df = pd.read_excel(r"E:\TS\Multi\MV Parameter.xlsx")
        df.head()
        # Convert DATE to datetime
        df['DATE'] = pd.to_datetime(df['DATE'], format='%d-%m-%Y', errors='coerce')
        df = df.dropna(subset=['DATE'])
        
        # Sort by date and lineup
        df = df.sort_values(['Lineup', 'DATE'])
        
        # Create time features
        df['month'] = df['DATE'].dt.month
        df['year'] = df['DATE'].dt.year
        df['quarter'] = df['DATE'].dt.quarter
        df['day_of_year'] = df['DATE'].dt.dayofyear
        df['time_index'] = df.groupby('Lineup').cumcount()
        
        print(f"✅ Loaded MV Parameter data: {df.shape}")
        print(f"📊 Available columns: {df.columns.tolist()}")
        print(f"🎯 Lineups: {df['Lineup'].unique()}")
        
        return df
    except Exception as e:
        print(f"❌ Error loading MV Parameter data: {e}")
        return pd.DataFrame()

def create_univariate_features(df):
    """Create univariate features (only using Actual values) - Keep original logic"""
    print("🔄 Creating univariate features...")
    
    # Create lag features (previous month values)
    df['lag_1'] = df.groupby('Lineup')['Actual'].shift(1)
    df['lag_2'] = df.groupby('Lineup')['Actual'].shift(2)
    df['lag_3'] = df.groupby('Lineup')['Actual'].shift(3)
    df['lag_6'] = df.groupby('Lineup')['Actual'].shift(6)
    df['lag_12'] = df.groupby('Lineup')['Actual'].shift(12)
    
    # Create rolling statistics
    df['rolling_mean_3'] = df.groupby('Lineup')['Actual'].rolling(window=3, min_periods=1).mean().reset_index(0, drop=True)
    df['rolling_mean_6'] = df.groupby('Lineup')['Actual'].rolling(window=6, min_periods=1).mean().reset_index(0, drop=True)
    df['rolling_std_3'] = df.groupby('Lineup')['Actual'].rolling(window=3, min_periods=1).std().reset_index(0, drop=True)
    df['rolling_std_6'] = df.groupby('Lineup')['Actual'].rolling(window=6, min_periods=1).std().reset_index(0, drop=True)
    
    # Create seasonal features
    df['sin_month'] = np.sin(2 * np.pi * df['month'] / 12)
    df['cos_month'] = np.cos(2 * np.pi * df['month'] / 12)
    df['sin_quarter'] = np.sin(2 * np.pi * df['quarter'] / 4)
    df['cos_quarter'] = np.cos(2 * np.pi * df['quarter'] / 4)
    
    # Create trend features
    df['trend'] = df['time_index']
    df['trend_squared'] = df['time_index'] ** 2
    
    # Create interaction features
    df['month_trend'] = df['month'] * df['trend']
    df['quarter_trend'] = df['quarter'] * df['trend']
    
    # Create difference features
    df['diff_1'] = df.groupby('Lineup')['Actual'].diff(1)
    df['diff_2'] = df.groupby('Lineup')['Actual'].diff(2)
    
    # Create percentage change features
    df['pct_change_1'] = df.groupby('Lineup')['Actual'].pct_change(1)
    df['pct_change_3'] = df.groupby('Lineup')['Actual'].pct_change(3)
    
    # Fill NaN values
    df = df.fillna({
        'lag_1': df.groupby('Lineup')['Actual'].transform('mean'),
        'lag_2': df.groupby('Lineup')['Actual'].transform('mean'),
        'lag_3': df.groupby('Lineup')['Actual'].transform('mean'),
        'lag_6': df.groupby('Lineup')['Actual'].transform('mean'),
        'lag_12': df.groupby('Lineup')['Actual'].transform('mean'),
        'rolling_mean_3': df.groupby('Lineup')['Actual'].transform('mean'),
        'rolling_mean_6': df.groupby('Lineup')['Actual'].transform('mean'),
        'rolling_std_3': 0,
        'rolling_std_6': 0,
        'diff_1': 0,
        'diff_2': 0,
        'pct_change_1': 0,
        'pct_change_3': 0
    })
    
    return df

def create_multivariate_features(df):
    """Create multivariate features using external business variables from MV Parameter"""
    print("🔄 Creating multivariate features with external variables...")
    
    # First, create all univariate features
    df = create_univariate_features(df)
    
    # External Variables (from MV Parameter file)
    external_vars = [
        'Consumer Price Index', 'Dow_Jones_Bank', 'S&P Index', 
        'FED_FUND_RATE', 'NASDAQ_TECH', 'KBW_FINTECH', 'FIS Price', 'FIS_Volue'
    ]
    
    # Clean and normalize external variables
    for var in external_vars:
        if var in df.columns:
            # Convert to numeric, handle any string formatting
            df[var] = pd.to_numeric(df[var], errors='coerce')
            
            # Create lag features for external variables
            df[f'{var}_lag1'] = df.groupby('Lineup')[var].shift(1)
            df[f'{var}_lag3'] = df.groupby('Lineup')[var].shift(3)
            
            # Create rolling features for external variables
            df[f'{var}_rolling_mean3'] = df.groupby('Lineup')[var].rolling(window=3, min_periods=1).mean().reset_index(0, drop=True)
            
            # Create percentage change for external variables
            df[f'{var}_pct_change'] = df.groupby('Lineup')[var].pct_change(1)
            
            # Create interaction with Actual
            df[f'{var}_actual_interaction'] = df[var] * df['lag_1']
    
    # Business Categorical Variables (encode them)
    categorical_vars = ['Profile', 'Line_Item', 'Site', 'Token', 'Body']
    label_encoders = {}
    
    for var in categorical_vars:
        if var in df.columns:
            le = LabelEncoder()
            df[f'{var}_encoded'] = le.fit_transform(df[var].astype(str))
            label_encoders[var] = le
    
    # Create business variable interactions
    if 'Profile_encoded' in df.columns and 'Line_Item_encoded' in df.columns:
        df['profile_lineitem_interaction'] = df['Profile_encoded'] * df['Line_Item_encoded']
    
    # Fill NaN values for new features
    new_features = [col for col in df.columns if any(ext in col for ext in external_vars)]
    for feature in new_features:
        if df[feature].dtype in ['float64', 'int64']:
            df[feature] = df[feature].fillna(df[feature].mean())
    
    print(f"✅ Created multivariate features. Total columns: {len(df.columns)}")
    return df, label_encoders

def train_univariate_model(df, lineup_value):
    """Train univariate model (unchanged from fixed_forecasting.py)"""
    print(f"🎯 Training univariate model for lineup: {lineup_value}")
    
    # Filter data for specific lineup
    lineup_data = df[df['Lineup'] == lineup_value].copy()
    
    if len(lineup_data) < 15:
        print(f"⚠️ Insufficient data for lineup {lineup_value}")
        return None
    
    # Univariate features (only Actual-based)
    feature_columns = ['time_index', 'month', 'year', 'quarter', 'day_of_year',
                      'lag_1', 'lag_2', 'lag_3', 'lag_6', 'lag_12',
                      'rolling_mean_3', 'rolling_mean_6', 'rolling_std_3', 'rolling_std_6',
                      'sin_month', 'cos_month', 'sin_quarter', 'cos_quarter',
                      'trend', 'trend_squared', 'month_trend', 'quarter_trend',
                      'diff_1', 'diff_2', 'pct_change_1', 'pct_change_3']
    
    X = lineup_data[feature_columns]
    y = lineup_data['Actual']
    
    # Train-test split: 32 training, 4 testing
    total_points = len(X)
    test_size = 4
    train_size = total_points - test_size
    
    X_train = X.iloc[:train_size]
    X_test = X.iloc[train_size:]
    y_train = y.iloc[:train_size] 
    y_test = y.iloc[train_size:]
    
    print(f"📊 Univariate split: {len(X_train)} training, {len(X_test)} testing points")
    
    # Train model
    model = RandomForestRegressor(n_estimators=100, random_state=42, max_depth=10)
    model.fit(X_train, y_train)
    
    # Evaluate
    y_pred = model.predict(X_test)
    mape = mean_absolute_percentage_error(y_test, y_pred) * 100
    mae = mean_absolute_error(y_test, y_pred)
    r2 = r2_score(y_test, y_pred)
    
    # Calculate additional accuracy metrics for univariate
    forecast_bias = np.mean(y_pred - y_test)  # Forecast bias
    tracking_signal = np.sum(y_pred - y_test) / np.sum(np.abs(y_pred - y_test)) if np.sum(np.abs(y_pred - y_test)) != 0 else 0
    
    # Create test period analysis for univariate
    test_start_idx = train_size
    test_dates = lineup_data.iloc[test_start_idx:test_start_idx + len(y_test)]['DATE'].values
    test_analysis = pd.DataFrame({
        'Date': test_dates,
        'Actual': y_test.values,
        'Predicted': y_pred,
        'Error': y_pred - y_test.values,
        'Absolute_Error': np.abs(y_pred - y_test.values),
        'Percentage_Error': np.abs((y_pred - y_test.values) / y_test.values) * 100
    })
    
    print(f"✅ Univariate Model - MAPE: {mape:.2f}%, MAE: {mae:.2f}, R²: {r2:.4f}")
    print(f"📊 Forecast Bias: {forecast_bias:.2f}, Tracking Signal: {tracking_signal:.4f}")
    
    return {
        'model': model,
        'feature_columns': feature_columns,
        'mape': mape,
        'mae': mae,
        'r2': r2,
        'forecast_bias': forecast_bias,
        'tracking_signal': tracking_signal,
        'test_analysis': test_analysis,
        'model_type': 'Univariate'
    }

def train_multivariate_model(df, lineup_value, label_encoders):
    """Train multivariate model using external business variables"""
    print(f"🎯 Training multivariate model for lineup: {lineup_value}")
    
    # Filter data for specific lineup
    lineup_data = df[df['Lineup'] == lineup_value].copy()
    
    if len(lineup_data) < 15:
        print(f"⚠️ Insufficient data for lineup {lineup_value}")
        return None
    
    # Multivariate features (Actual + External Variables + Business Variables)
    univariate_features = ['time_index', 'month', 'year', 'quarter', 'day_of_year',
                          'lag_1', 'lag_2', 'lag_3', 'lag_6', 'lag_12',
                          'rolling_mean_3', 'rolling_mean_6', 'rolling_std_3', 'rolling_std_6',
                          'sin_month', 'cos_month', 'sin_quarter', 'cos_quarter',
                          'trend', 'trend_squared', 'month_trend', 'quarter_trend',
                          'diff_1', 'diff_2', 'pct_change_1', 'pct_change_3']
    
    # External business variables
    external_features = []
    external_vars = ['Consumer Price Index', 'Dow_Jones_Bank', 'S&P Index', 
                    'FED_FUND_RATE', 'NASDAQ_TECH', 'KBW_FINTECH', 'FIS Price', 'FIS_Volue']
    
    for var in external_vars:
        if var in df.columns:
            external_features.extend([
                var,
                f'{var}_lag1',
                f'{var}_lag3', 
                f'{var}_rolling_mean3',
                f'{var}_pct_change',
                f'{var}_actual_interaction'
            ])
    
    # Business categorical variables
    business_features = []
    categorical_vars = ['Profile_encoded', 'Line_Item_encoded', 'Site_encoded', 'Token_encoded', 'Body_encoded']
    for var in categorical_vars:
        if var in df.columns:
            business_features.append(var)
    
    # Add interaction features
    if 'profile_lineitem_interaction' in df.columns:
        business_features.append('profile_lineitem_interaction')
    
    # Combine all features
    all_features = univariate_features + external_features + business_features
    
    # Filter only existing columns
    available_features = [col for col in all_features if col in lineup_data.columns]
    
    print(f"📊 Using {len(available_features)} features:")
    print(f"   - Univariate: {len(univariate_features)}")
    print(f"   - External: {len([f for f in external_features if f in lineup_data.columns])}")
    print(f"   - Business: {len([f for f in business_features if f in lineup_data.columns])}")
    
    X = lineup_data[available_features]
    y = lineup_data['Actual']
    
    # Handle any remaining NaN values
    X = X.fillna(X.mean())
    
    # Train-test split: 32 training, 4 testing
    total_points = len(X)
    test_size = 4
    train_size = total_points - test_size
    
    X_train = X.iloc[:train_size]
    X_test = X.iloc[train_size:]
    y_train = y.iloc[:train_size] 
    y_test = y.iloc[train_size:]
    
    print(f"📊 Multivariate split: {len(X_train)} training, {len(X_test)} testing points")
    
    # Train model with more trees for complex relationships
    model = RandomForestRegressor(n_estimators=200, random_state=42, max_depth=15, 
                                 min_samples_split=3, min_samples_leaf=2)
    model.fit(X_train, y_train)
    
    # Evaluate
    y_pred = model.predict(X_test)
    mape = mean_absolute_percentage_error(y_test, y_pred) * 100
    mae = mean_absolute_error(y_test, y_pred)
    r2 = r2_score(y_test, y_pred)
    
    # Calculate additional accuracy metrics
    forecast_bias = np.mean(y_pred - y_test)  # Forecast bias
    tracking_signal = np.sum(y_pred - y_test) / np.sum(np.abs(y_pred - y_test)) if np.sum(np.abs(y_pred - y_test)) != 0 else 0
    
    # Create test period analysis
    test_start_idx = train_size
    test_dates = lineup_data.iloc[test_start_idx:test_start_idx + len(y_test)]['DATE'].values
    test_analysis = pd.DataFrame({
        'Date': test_dates,
        'Actual': y_test.values,
        'Predicted': y_pred,
        'Error': y_pred - y_test.values,
        'Absolute_Error': np.abs(y_pred - y_test.values),
        'Percentage_Error': np.abs((y_pred - y_test.values) / y_test.values) * 100
    })
    
    # Feature importance analysis
    feature_importance = dict(zip(available_features, model.feature_importances_))
    top_features = sorted(feature_importance.items(), key=lambda x: x[1], reverse=True)[:10]
    
    print(f"✅ Multivariate Model - MAPE: {mape:.2f}%, MAE: {mae:.2f}, R²: {r2:.4f}")
    print(f"📊 Forecast Bias: {forecast_bias:.2f}, Tracking Signal: {tracking_signal:.4f}")
    print(f"🔝 Top 5 features:")
    for feature, importance in top_features[:5]:
        print(f"   {feature}: {importance:.4f}")
    
    return {
        'model': model,
        'feature_columns': available_features,
        'mape': mape,
        'mae': mae,
        'r2': r2,
        'forecast_bias': forecast_bias,
        'tracking_signal': tracking_signal,
        'test_analysis': test_analysis,
        'model_type': 'Multivariate',
        'feature_importance': feature_importance,
        'top_features': top_features
    }

def generate_univariate_forecast(df, lineup_value, months_ahead=12):
    """Generate univariate forecast (unchanged logic)"""
    print(f"🎯 Generating univariate forecast for {lineup_value}")
    
    lineup_data = df[df['Lineup'] == lineup_value].copy()
    
    if len(lineup_data) < 12:
        return None
    
    # Simple trend + seasonal approach
    actual_values = lineup_data['Actual'].values
    dates = lineup_data['DATE'].values
    
    # Calculate trend
    x = np.arange(len(actual_values))
    trend_coef = np.polyfit(x, actual_values, 1)[0]
    
    # Calculate seasonal pattern
    monthly_pattern = {}
    for i, row in lineup_data.iterrows():
        month = row['DATE'].month
        if month not in monthly_pattern:
            monthly_pattern[month] = []
        monthly_pattern[month].append(row['Actual'])
    
    # Average seasonal factors
    seasonal_factors = {}
    overall_mean = np.mean(actual_values)
    for month, values in monthly_pattern.items():
        seasonal_factors[month] = np.mean(values) / overall_mean
    
    # Generate forecasts
    last_date = dates[-1]
    recent_mean = np.mean(actual_values[-6:])
    
    forecasts = []
    forecast_dates = []
    
    for i in range(1, months_ahead + 1):
        next_date = last_date + pd.DateOffset(months=i)
        forecast_dates.append(next_date)
        
        # Base forecast with trend
        base_forecast = recent_mean + (trend_coef * i)
        
        # Apply seasonal factor
        month = next_date.month
        seasonal_factor = seasonal_factors.get(month, 1.0)
        forecast_value = base_forecast * seasonal_factor
        
        forecast_value = max(0, forecast_value)
        forecasts.append(forecast_value)
    
    return {
        'dates': forecast_dates,
        'forecasts': forecasts,
        'method': 'Univariate',
        'trend': trend_coef,
        'seasonal_factors': seasonal_factors
    }

def generate_multivariate_forecast(df, lineup_value, model_result, months_ahead=12):
    """Generate multivariate forecast using external business variables"""
    print(f"🎯 Generating multivariate forecast for {lineup_value}")
    
    if not model_result or model_result['model_type'] != 'Multivariate':
        return None
    
    lineup_data = df[df['Lineup'] == lineup_value].copy()
    last_data = lineup_data.iloc[-1]
    last_date = last_data['DATE']
    
    model = model_result['model']
    feature_columns = model_result['feature_columns']
    
    forecasts = []
    forecast_dates = []
    
    # Get latest external variable values for projection
    latest_external_values = {}
    external_vars = ['Consumer Price Index', 'Dow_Jones_Bank', 'S&P Index', 
                    'FED_FUND_RATE', 'NASDAQ_TECH', 'KBW_FINTECH', 'FIS Price', 'FIS_Volue']
    
    for var in external_vars:
        if var in df.columns:
            # Use last known value or trend
            recent_values = lineup_data[var].dropna().tail(6)
            if len(recent_values) > 1:
                # Simple trend projection
                trend = np.polyfit(range(len(recent_values)), recent_values, 1)[0]
                latest_external_values[var] = recent_values.iloc[-1]
                latest_external_values[f'{var}_trend'] = trend
            else:
                latest_external_values[var] = recent_values.iloc[-1] if len(recent_values) > 0 else 0
                latest_external_values[f'{var}_trend'] = 0
    
    for i in range(1, months_ahead + 1):
        next_date = last_date + pd.DateOffset(months=i)
        forecast_dates.append(next_date)
        
        # Create feature vector for this forecast period
        features = {}
        
        # Time features
        features['time_index'] = last_data['time_index'] + i
        features['month'] = next_date.month
        features['year'] = next_date.year
        features['quarter'] = (next_date.month - 1) // 3 + 1
        features['day_of_year'] = next_date.timetuple().tm_yday
        
        # Lag features (use recent forecasts or historical data)
        features['lag_1'] = forecasts[-1] if forecasts else last_data['Actual']
        features['lag_2'] = forecasts[-2] if len(forecasts) >= 2 else last_data['Actual']
        features['lag_3'] = forecasts[-3] if len(forecasts) >= 3 else last_data['Actual']
        features['lag_6'] = forecasts[-6] if len(forecasts) >= 6 else last_data['Actual']
        features['lag_12'] = last_data['Actual']  # Use historical for lag_12
        
        # Rolling features
        recent_actuals = [forecasts[-j] if j <= len(forecasts) else last_data['Actual'] for j in range(1, 7)]
        features['rolling_mean_3'] = np.mean(recent_actuals[:3])
        features['rolling_mean_6'] = np.mean(recent_actuals)
        features['rolling_std_3'] = np.std(recent_actuals[:3])
        features['rolling_std_6'] = np.std(recent_actuals)
        
        # Seasonal features
        features['sin_month'] = np.sin(2 * np.pi * features['month'] / 12)
        features['cos_month'] = np.cos(2 * np.pi * features['month'] / 12)
        features['sin_quarter'] = np.sin(2 * np.pi * features['quarter'] / 4)
        features['cos_quarter'] = np.cos(2 * np.pi * features['quarter'] / 4)
        
        # Trend features
        features['trend'] = features['time_index']
        features['trend_squared'] = features['time_index'] ** 2
        features['month_trend'] = features['month'] * features['trend']
        features['quarter_trend'] = features['quarter'] * features['trend']
        
        # Difference features
        features['diff_1'] = features['lag_1'] - features['lag_2']
        features['diff_2'] = features['lag_2'] - features['lag_3']
        features['pct_change_1'] = (features['lag_1'] - features['lag_2']) / features['lag_2'] if features['lag_2'] != 0 else 0
        features['pct_change_3'] = (features['lag_1'] - features['lag_3']) / features['lag_3'] if features['lag_3'] != 0 else 0
        
        # External variable features
        for var in external_vars:
            if var in latest_external_values:
                # Project external variable using trend
                projected_value = latest_external_values[var] + (latest_external_values[f'{var}_trend'] * i)
                features[var] = projected_value
                
                # Lag features for external variables
                features[f'{var}_lag1'] = latest_external_values[var]
                features[f'{var}_lag3'] = latest_external_values[var]
                
                # Rolling features for external variables
                features[f'{var}_rolling_mean3'] = latest_external_values[var]
                
                # Percentage change
                features[f'{var}_pct_change'] = latest_external_values[f'{var}_trend'] / latest_external_values[var] if latest_external_values[var] != 0 else 0
                
                # Interaction with Actual
                features[f'{var}_actual_interaction'] = projected_value * features['lag_1']
        
        # Business categorical features (use last known values)
        categorical_vars = ['Profile_encoded', 'Line_Item_encoded', 'Site_encoded', 'Token_encoded', 'Body_encoded']
        for var in categorical_vars:
            if var in last_data:
                features[var] = last_data[var]
        
        # Interaction features
        if 'Profile_encoded' in features and 'Line_Item_encoded' in features:
            features['profile_lineitem_interaction'] = features['Profile_encoded'] * features['Line_Item_encoded']
        
        # Create feature vector in correct order
        feature_vector = []
        for col in feature_columns:
            if col in features:
                feature_vector.append(features[col])
            else:
                feature_vector.append(0)  # Default value for missing features
        
        # Make prediction
        forecast_value = model.predict([feature_vector])[0]
        forecast_value = max(0, forecast_value)
        forecasts.append(forecast_value)
    
    return {
        'dates': forecast_dates,
        'forecasts': forecasts,
        'method': 'Multivariate',
        'feature_importance': model_result['feature_importance'],
        'top_features': model_result['top_features']
    }

def create_feature_importance_spider_chart(model_result, top_n=10):
    """Create spider/radar chart for feature importance"""
    if not model_result or 'feature_importance' not in model_result:
        return None
    
    # Get top N features
    top_features = model_result['top_features'][:top_n]
    
    if not top_features:
        return None
    
    # Prepare data for spider chart
    features = [item[0] for item in top_features]
    importances = [item[1] for item in top_features]
    
    # Normalize importances to 0-100 scale for better visualization
    max_importance = max(importances)
    normalized_importances = [(imp / max_importance) * 100 for imp in importances]
    
    # Create spider chart
    fig = go.Figure()
    
    fig.add_trace(go.Scatterpolar(
        r=normalized_importances,
        theta=features,
        fill='toself',
        name=f'{model_result["model_type"]} Variables',
        line=dict(color='#667eea', width=3),
        fillcolor='rgba(102, 126, 234, 0.4)',
        marker=dict(size=8, color='#667eea')
    ))
    
    fig.update_layout(
        polar=dict(
            radialaxis=dict(
                visible=True,
                range=[0, 100],
                ticksuffix='%',
                tickfont=dict(size=10),
                gridcolor='rgba(0,0,0,0.1)'
            ),
            angularaxis=dict(
                tickfont=dict(size=10),
                rotation=90,
                direction='clockwise'
            )
        ),
        title=f"🕸️ Variable Importance Spider Chart - {model_result['model_type']} Model",
        title_font_size=16,
        height=500,
        showlegend=True,
        font=dict(size=12)
    )
    
    return fig

def create_feature_category_breakdown(model_result):
    """Create breakdown of feature importance by category"""
    if not model_result or 'feature_importance' not in model_result:
        return None
    
    feature_importance = model_result['feature_importance']
    
    # Categorize features
    categories = {
        'Temporal': ['time_index', 'month', 'year', 'quarter', 'day_of_year', 'sin_month', 'cos_month', 
                    'sin_quarter', 'cos_quarter', 'trend', 'trend_squared', 'month_trend', 'quarter_trend'],
        'Lag_Features': ['lag_1', 'lag_2', 'lag_3', 'lag_6', 'lag_12'],
        'Rolling_Stats': ['rolling_mean_3', 'rolling_mean_6', 'rolling_std_3', 'rolling_std_6'],
        'Differences': ['diff_1', 'diff_2', 'pct_change_1', 'pct_change_3'],
        'External_Variables': [],
        'Business_Variables': []
    }
    
    # Identify external and business variable features
    external_vars = ['Consumer Price Index', 'Dow_Jones_Bank', 'S&P Index', 
                    'FED_FUND_RATE', 'NASDAQ_TECH', 'KBW_FINTECH', 'FIS Price', 'FIS_Volue']
    business_vars = ['Profile', 'Line_Item', 'Site', 'Token', 'Body']
    
    for feature in feature_importance.keys():
        if any(ext in feature for ext in external_vars):
            categories['External_Variables'].append(feature)
        elif any(bus in feature for bus in business_vars) or 'encoded' in feature:
            categories['Business_Variables'].append(feature)
    
    # Calculate category importance
    category_importance = {}
    for category, features in categories.items():
        total_importance = sum(feature_importance.get(feature, 0) for feature in features)
        category_importance[category] = total_importance
    
    # Create bar chart for category breakdown
    fig = go.Figure(data=[
        go.Bar(
            x=list(category_importance.keys()),
            y=list(category_importance.values()),
            marker_color=['#667eea', '#4CAF50', '#2196F3', '#FF9800', '#9C27B0', '#F44336']
        )
    ])
    
    fig.update_layout(
        title='📊 Feature Importance by Category',
        xaxis_title='Feature Category',
        yaxis_title='Total Importance',
        height=400,
        template='plotly_white'
    )
    
    return fig, category_importance

def analyze_top_variables_by_lineup(df, top_n=5):
    """Analyze top important variables for each lineup"""
    lineup_analysis = {}
    
    # Get all lineups
    lineups = df['Lineup'].unique()
    
    print(f"🔍 Analyzing top variables for {len(lineups)} lineups...")
    
    for lineup in lineups:
        print(f"\n📊 Analyzing lineup: {lineup}")
        
        # Prepare multivariate features for this lineup
        df_mv, label_encoders = create_multivariate_features(df.copy())
        
        # Train multivariate model
        mv_model = train_multivariate_model(df_mv, lineup, label_encoders)
        
        if mv_model:
            top_features = mv_model['top_features'][:top_n]
            lineup_analysis[lineup] = {
                'top_features': top_features,
                'model_performance': {
                    'mape': mv_model['mape'],
                    'mae': mv_model['mae'],
                    'r2': mv_model['r2']
                }
            }
            
            print(f"✅ Top {top_n} variables for {lineup}:")
            for i, (feature, importance) in enumerate(top_features, 1):
                print(f"   {i}. {feature}: {importance:.4f}")
    
    return lineup_analysis

def create_comparative_radar_chart(lineup_analysis, top_n=8):
    """Create comparative radar chart for multiple lineups"""
    if not lineup_analysis:
        return None
    
    fig = go.Figure()
    
    colors = ['#667eea', '#4CAF50', '#FF9800', '#9C27B0', '#F44336', '#00BCD4']
    
    for i, (lineup, analysis) in enumerate(lineup_analysis.items()):
        top_features = analysis['top_features'][:top_n]
        
        if top_features:
            features = [item[0] for item in top_features]
            importances = [item[1] for item in top_features]
            
            # Normalize to 0-100 scale
            max_importance = max(importances)
            normalized_importances = [(imp / max_importance) * 100 for imp in importances]
            
            fig.add_trace(go.Scatterpolar(
                r=normalized_importances,
                theta=features,
                fill='toself',
                name=f'Lineup {lineup}',
                line_color=colors[i % len(colors)],
                fillcolor=f'rgba{tuple(list(int(colors[i % len(colors)][j:j+2], 16) for j in (1, 3, 5)) + [0.2])}'
            ))
    
    fig.update_layout(
        polar=dict(
            radialaxis=dict(
                visible=True,
                range=[0, 100],
                ticksuffix='%'
            )
        ),
        title=f"🕸️ Comparative Feature Importance - Top {top_n} Variables by Lineup",
        title_font_size=16,
        height=600,
        showlegend=True
    )
    
    return fig

def run_enhanced_forecasting(lineup_value, forecast_type="both", months_ahead=12):
    """Main function to run enhanced forecasting"""
    
    # Load MV data
    print("📂 Loading MV Parameter data...")
    df = load_mv_data()
    
    if df.empty:
        print("❌ No data available")
        return None
    
    results = {}
    
    if forecast_type in ["univariate", "both"]:
        # Prepare univariate features
        df_univariate = create_univariate_features(df.copy())
        
        # Train univariate model
        univariate_model = train_univariate_model(df_univariate, lineup_value)
        
        if univariate_model:
            # Generate univariate forecast
            univariate_forecast = generate_univariate_forecast(df_univariate, lineup_value, months_ahead)
            results['univariate'] = {
                'model': univariate_model,
                'forecast': univariate_forecast
            }
    
    if forecast_type in ["multivariate", "both"]:
        # Prepare multivariate features
        df_multivariate, label_encoders = create_multivariate_features(df.copy())
        
        # Train multivariate model
        multivariate_model = train_multivariate_model(df_multivariate, lineup_value, label_encoders)
        
        if multivariate_model:
            # Generate multivariate forecast
            multivariate_forecast = generate_multivariate_forecast(df_multivariate, lineup_value, multivariate_model, months_ahead)
            
            # Create feature importance visualizations
            radar_chart = create_feature_importance_spider_chart(multivariate_model, top_n=10)
            category_chart, category_breakdown = create_feature_category_breakdown(multivariate_model)
            
            results['multivariate'] = {
                'model': multivariate_model,
                'forecast': multivariate_forecast,
                'radar_chart': radar_chart,
                'category_chart': category_chart,
                'category_breakdown': category_breakdown
            }
    
    return results

if __name__ == "__main__":
    # Test the enhanced forecasting with feature importance analysis
    lineup = "ABC234006"  # Example lineup
    
    print("🚀 Running Enhanced Forecasting with Feature Importance Analysis")
    print("="*80)
    
    # Load data for comprehensive analysis
    df = load_mv_data()
    
    if not df.empty:
        # Analyze all lineups to find most important variables
        print("\n🔍 STEP 1: Analyzing Top Variables for All Lineups")
        lineup_analysis = analyze_top_variables_by_lineup(df, top_n=5)
        
        # Create comparative radar chart
        if lineup_analysis:
            print(f"\n📊 STEP 2: Creating Comparative Analysis")
            comparative_radar = create_comparative_radar_chart(lineup_analysis, top_n=8)
            
            if comparative_radar:
                # Save the chart as HTML for viewing
                comparative_radar.write_html("comparative_feature_importance.html")
                print("✅ Comparative radar chart saved to 'comparative_feature_importance.html'")
        
        # Run detailed forecasting for specific lineup
        print(f"\n🎯 STEP 3: Detailed Forecasting for {lineup}")
        results = run_enhanced_forecasting(lineup, "both", 12)
        
        if results:
            print(f"\n{'='*60}")
            print("DETAILED FORECASTING RESULTS")
            print(f"{'='*60}")
            
            for method, data in results.items():
                print(f"\n📊 {method.upper()} RESULTS:")
                model_info = data['model']
                forecast_info = data['forecast']
                
                print(f"   Model Performance:")
                print(f"   - MAPE: {model_info['mape']:.2f}%")
                print(f"   - MAE: {model_info['mae']:.2f}")
                print(f"   - R²: {model_info['r2']:.4f}")
                
                if forecast_info:
                    avg_forecast = np.mean(forecast_info['forecasts'])
                    print(f"   Forecast:")
                    print(f"   - Average 12-month: {avg_forecast:.2f}")
                    print(f"   - Total 12-month: {np.sum(forecast_info['forecasts']):.2f}")
                
                # Save radar chart if available
                if method == 'multivariate' and 'radar_chart' in data:
                    radar_chart = data['radar_chart']
                    if radar_chart:
                        radar_chart.write_html(f"{lineup}_{method}_feature_importance.html")
                        print(f"   ✅ Feature importance radar chart saved to '{lineup}_{method}_feature_importance.html'")
                    
                    # Show category breakdown
                    if 'category_breakdown' in data:
                        print(f"   📊 Feature Category Breakdown:")
                        for category, importance in data['category_breakdown'].items():
                            print(f"      {category}: {importance:.4f}")
        
        # Summary of most important variables across all lineups
        print(f"\n{'='*80}")
        print("SUMMARY: MOST IMPORTANT VARIABLES BY LINEUP")
        print(f"{'='*80}")
        
        if lineup_analysis:
            # Find most common important features
            all_features = {}
            for lineup, analysis in lineup_analysis.items():
                print(f"\n🎯 Lineup {lineup} (MAPE: {analysis['model_performance']['mape']:.2f}%):")
                for i, (feature, importance) in enumerate(analysis['top_features'], 1):
                    print(f"   {i}. {feature}: {importance:.4f}")
                    
                    # Track feature frequency
                    if feature not in all_features:
                        all_features[feature] = []
                    all_features[feature].append(importance)
            
            # Find most consistently important features
            print(f"\n🏆 MOST CONSISTENTLY IMPORTANT VARIABLES:")
            feature_consistency = {}
            for feature, importances in all_features.items():
                if len(importances) > 1:  # Feature appears in multiple lineups
                    avg_importance = np.mean(importances)
                    consistency_score = len(importances) * avg_importance
                    feature_consistency[feature] = {
                        'avg_importance': avg_importance,
                        'frequency': len(importances),
                        'consistency_score': consistency_score
                    }
            
            # Sort by consistency score
            top_consistent_features = sorted(feature_consistency.items(), 
                                           key=lambda x: x[1]['consistency_score'], reverse=True)[:10]
            
            for i, (feature, stats) in enumerate(top_consistent_features, 1):
                print(f"   {i}. {feature}:")
                print(f"      - Average Importance: {stats['avg_importance']:.4f}")
                print(f"      - Appears in {stats['frequency']}/{len(lineup_analysis)} lineups")
                print(f"      - Consistency Score: {stats['consistency_score']:.4f}")
    
    print(f"\n{'='*80}")
    print("✅ ENHANCED FORECASTING ANALYSIS COMPLETE!")
    print("📊 Check generated HTML files for radar chart visualizations")
    print(f"{'='*80}")
