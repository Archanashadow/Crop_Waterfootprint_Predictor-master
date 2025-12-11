import pandas as pd
import numpy as np
import os
import pickle
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import mean_squared_error, r2_score
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go

# =========================================
# CUSTOM CSS FOR NATURE THEME
# =========================================
def apply_custom_css():
    st.markdown("""
    <style>
    /* Import Google Fonts */
    @import url('https://fonts.googleapis.com/css2?family=Poppins:wght@300;400;500;600;700&display=swap');
    
    /* Global styling */
    * {
        font-family: 'Poppins', sans-serif;
    }
    
    /* Main background with nature theme */
    .stApp {
        background: linear-gradient(135deg, #e8f5e9 0%, #c8e6c9 50%, #a5d6a7 100%);
    }
    
    /* Main content area */
    .main .block-container {
        background-color: rgba(255, 255, 255, 0.95);
        border-radius: 15px;
        padding: 2rem;
        box-shadow: 0 4px 6px rgba(0, 0, 0, 0.1);
    }
    
    /* Sidebar background */
    .stSidebar {
        background: linear-gradient(180deg, #1b5e20 0%, #2e7d32 50%, #388e3c 100%) !important;
    }
    
    /* Sidebar input styling for better visibility */
    .stSidebar [data-baseweb="select"] > div,
    .stSidebar [data-baseweb="input"] > div,
    .stSidebar input,
    .stSidebar .stSelectbox > div > div,
    .stSidebar .stNumberInput > div > div > input {
        color: #1b5e20 !important;
        font-weight: 500 !important;
        background-color: white !important;
    }
    
    /* Sidebar select dropdown text */
    .stSidebar [data-baseweb="select"] span {
        color: #1b5e20 !important;
        font-weight: 500 !important;
    }
    
    /* Sidebar labels */
    .stSidebar label {
        color: #e8f5e9 !important;
        font-weight: 600 !important;
        font-size: 14px !important;
    }
    
    /* Sidebar markdown text */
    .stSidebar .markdown-text-container {
        color: #e8f5e9 !important;
    }
    
    /* Sidebar headers */
    .stSidebar h3 {
        color: #ffffff !important;
        font-weight: 600 !important;
    }
    
    /* Number input text */
    .stSidebar input[type="number"] {
        color: #1b5e20 !important;
        font-weight: 600 !important;
    }
    
    /* Dropdown menu items */
    [data-baseweb="popover"] [role="option"] {
        color: #1b5e20 !important;
    }
    
    /* Selected option in dropdown */
    [data-baseweb="select"] [data-baseweb="tag"] {
        background-color: #e8f5e9 !important;
        color: #1b5e20 !important;
    }
    
    /* Sidebar button styling */
    .stSidebar button[kind="primary"] {
        background: linear-gradient(135deg, #4caf50 0%, #66bb6a 100%) !important;
        color: white !important;
        font-weight: 600 !important;
        border: none !important;
        border-radius: 8px !important;
        padding: 0.5rem 1rem !important;
        box-shadow: 0 2px 4px rgba(0, 0, 0, 0.2) !important;
    }
    
    .stSidebar button[kind="primary"]:hover {
        background: linear-gradient(135deg, #66bb6a 0%, #81c784 100%) !important;
        box-shadow: 0 4px 8px rgba(0, 0, 0, 0.3) !important;
    }
    
    /* Expander styling */
    .streamlit-expanderHeader {
        background-color: #e8f5e9 !important;
        border-radius: 8px !important;
        font-weight: 600 !important;
        color: #1b5e20 !important;
    }
    
    /* Metric cards */
    [data-testid="stMetricValue"] {
        font-size: 2rem !important;
        font-weight: 700 !important;
    }
    
    /* Success/Warning/Info boxes */
    .stSuccess, .stWarning, .stInfo {
        border-radius: 10px !important;
        padding: 1rem !important;
    }
    
    /* Headers */
    h1, h2, h3, h4 {
        color: #1b5e20 !important;
        font-weight: 600 !important;
    }
    
    /* Plotly charts */
    .js-plotly-plot {
        border-radius: 10px !important;
        box-shadow: 0 2px 4px rgba(0, 0, 0, 0.1) !important;
    }
    </style>
    """, unsafe_allow_html=True)

# =========================================
# MACHINE LEARNING MODEL
# =========================================
class WaterFootprintPredictor:
    def __init__(self):
        self.model = None
        self.scaler = StandardScaler()
        self.encoders = {}
        self.feature_cols = []
        self.trained = False
        self.model_file = "wf_model.pkl"
        self.scaler_file = "wf_scaler.pkl"
        self.encoder_file = "wf_encoders.pkl"
        self.feature_means = {}
        self.fallback_values = {}

    def engineer_features(self, df):
        """Engineer features from raw data"""
        df = df.copy()
        
        required_cols = ['Yield', 'Rainfall_mm', 'Temp_Max_C', 'Temp_Min_C', 'Total_WF_L_kg']
        df = df.dropna(subset=required_cols)
        
        df['temperature_range'] = df['Temp_Max_C'] - df['Temp_Min_C']
        df['precipitation_factor'] = 1 / (1 + df['Rainfall_mm'] / 100)
        df['season_factor'] = df['Season'].map({
            'Kharif': 0.8,
            'Rabi': 1.2,
            'Whole Year': 1.0
        }).fillna(1.0)
        
        return df

    def prepare_features(self, df, is_training=False):
        """Prepare features for training or prediction"""
        categorical_cols = ['Crop', 'Season', 'State', 'District']
        numerical_cols = [
            'Yield', 'Rainfall_mm', 'Temp_Max_C', 'Temp_Min_C',
            'temperature_range', 'precipitation_factor', 'season_factor'
        ]
        
        optional_cols = ['Humidity_percent', 'Wind_Speed_ms', 'Solar_Radiation_MJ',
                        'ET0_mm_day', 'Crop_ET_mm', 'Effective_Rainfall_mm']
        
        for col in optional_cols:
            if col in df.columns:
                numerical_cols.append(col)
        
        for col in categorical_cols:
            if col in df.columns:
                if is_training:
                    self.encoders[col] = LabelEncoder()
                    df[f'{col}_encoded'] = self.encoders[col].fit_transform(df[col].astype(str))
                    self.fallback_values[col] = df[col].mode()[0]
                else:
                    df[f'{col}_encoded'] = df[col].astype(str).apply(
                        lambda x: self._safe_encode(col, x)
                    )
        
        encoded_cols = [f'{col}_encoded' for col in categorical_cols if col in df.columns]
        available_numerical = [col for col in numerical_cols if col in df.columns]
        feature_cols = encoded_cols + available_numerical
        
        X = df[feature_cols].copy()
        
        if is_training:
            self.feature_means = X.mean().to_dict()
            self.feature_cols = feature_cols
        
        for col in X.columns:
            if col in self.feature_means:
                X[col] = X[col].fillna(self.feature_means[col])
            else:
                X[col] = X[col].fillna(X[col].mean())
        
        if 'Total_WF_L_kg' in df.columns:
            y = df['Total_WF_L_kg']
            return X, y, feature_cols
        else:
            return X, None, feature_cols

    def _safe_encode(self, col, value):
        """Safely encode categorical values, handling unseen categories"""
        try:
            return self.encoders[col].transform([value])[0]
        except (ValueError, KeyError):
            fallback = self.fallback_values.get(col, self.encoders[col].classes_[0])
            return self.encoders[col].transform([fallback])[0]

    def save_model(self):
        """Save trained model, scaler, and encoders"""
        try:
            with open(self.model_file, "wb") as f:
                pickle.dump(self.model, f, protocol=4)
            
            with open(self.scaler_file, "wb") as f:
                pickle.dump({
                    'scaler': self.scaler,
                    'feature_means': self.feature_means,
                    'feature_cols': self.feature_cols,
                    'fallback_values': self.fallback_values
                }, f, protocol=4)
            
            with open(self.encoder_file, "wb") as f:
                pickle.dump(self.encoders, f, protocol=4)
            
            print("✅ Model saved successfully.")
        except Exception as e:
            print(f"⚠️ Error saving model: {e}")

    def load_model(self):
        """Load trained model, scaler, and encoders"""
        try:
            if all(os.path.exists(f) for f in [self.model_file, self.scaler_file, self.encoder_file]):
                with open(self.model_file, "rb") as f:
                    self.model = pickle.load(f)
                
                with open(self.scaler_file, "rb") as f:
                    scaler_data = pickle.load(f)
                    self.scaler = scaler_data['scaler']
                    self.feature_means = scaler_data['feature_means']
                    self.feature_cols = scaler_data['feature_cols']
                    self.fallback_values = scaler_data.get('fallback_values', {})
                
                with open(self.encoder_file, "rb") as f:
                    self.encoders = pickle.load(f)
                
                self.trained = True
                print("✅ Model loaded successfully.")
                return True
        except Exception as e:
            print(f"⚠️ Model load failed: {e}")
            return False
        
        return False

    def train_and_save(self, df):
        """Train the model and save it"""
        print("🔄 Training model...")
        
        df = self.engineer_features(df)
        X, y, _ = self.prepare_features(df, is_training=True)
        
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42
        )
        
        X_train_scaled = self.scaler.fit_transform(X_train)
        X_test_scaled = self.scaler.transform(X_test)
        
        self.model = RandomForestRegressor(
            n_estimators=50,
            max_depth=15,
            min_samples_split=5,
            min_samples_leaf=2,
            random_state=42,
            n_jobs=-1
        )
        
        self.model.fit(X_train_scaled, y_train)
        
        y_pred = self.model.predict(X_test_scaled)
        mse = mean_squared_error(y_test, y_pred)
        r2 = r2_score(y_test, y_pred)
        
        self.trained = True
        self.save_model()
        
        print(f"✅ Model trained! R² = {r2:.3f}, RMSE = {np.sqrt(mse):.2f}")
        return {"rmse": np.sqrt(mse), "r2": r2, "y_test": y_test, "y_pred": y_pred}

    def predict(self, input_df):
        """Make predictions using the trained model"""
        if not self.trained:
            raise ValueError("❌ Model not trained yet!")
        
        input_df = input_df.copy()
        
        input_df['temperature_range'] = input_df['Temp_Max_C'] - input_df['Temp_Min_C']
        input_df['precipitation_factor'] = 1 / (1 + input_df['Rainfall_mm'] / 100)
        input_df['season_factor'] = input_df['Season'].map({
            'Kharif': 0.8,
            'Rabi': 1.2,
            'Whole Year': 1.0
        }).fillna(1.0)
        
        X, _, _ = self.prepare_features(input_df, is_training=False)
        
        for col in self.feature_cols:
            if col not in X.columns:
                X[col] = self.feature_means.get(col, 0)
        
        X = X[self.feature_cols]
        X_scaled = self.scaler.transform(X)
        predictions = self.model.predict(X_scaled)
        
        return predictions

# =========================================
# HELPER FUNCTIONS
# =========================================
def get_regional_climate_data(df, state, district, season):
    """Get average climate data for the selected region and season"""
    regional_data = df[
        (df['State'] == state) & 
        (df['District'] == district) & 
        (df['Season'] == season)
    ]
    
    if len(regional_data) == 0:
        regional_data = df[(df['State'] == state) & (df['Season'] == season)]
    
    if len(regional_data) == 0:
        regional_data = df[df['Season'] == season]
    
    climate_data = {
        'Rainfall_mm': regional_data['Rainfall_mm'].mean(),
        'Temp_Max_C': regional_data['Temp_Max_C'].mean(),
        'Temp_Min_C': regional_data['Temp_Min_C'].mean(),
    }
    
    return climate_data

def get_regional_crops(df, state, district):
    """Get crops that are actually grown in the selected region"""
    regional_crops = df[
        (df['State'] == state) & 
        (df['District'] == district)
    ]['Crop'].dropna().unique().tolist()
    
    if len(regional_crops) == 0:
        regional_crops = df[df['State'] == state]['Crop'].dropna().unique().tolist()
    
    return sorted(regional_crops)

def recommend_crop(crop, state, district, season, score, df, predicted_wf):
    """Recommend alternative crops ONLY from the same region"""
    regional_data = df[
        (df['State'] == state) & 
        (df['District'] == district) & 
        (df['Season'] == season)
    ]
    
    if len(regional_data) < 3:
        regional_data = df[(df['State'] == state) & (df['Season'] == season)]
    
    crop_wf = regional_data.groupby('Crop')['Total_WF_L_kg'].mean().sort_values()
    better_crops = crop_wf[crop_wf < predicted_wf]
    
    if len(better_crops) == 0:
        better_crops = crop_wf.head(3)
    else:
        better_crops = better_crops.head(3)
    
    crop_list = ', '.join(better_crops.index.tolist())
    
    if score < 60:
        suggestion = f"⚠️ **High Water Usage Alert**\n\n"
        suggestion += f"{crop} needs **{predicted_wf:.0f} liters** of water per kg. This is high water consumption.\n\n"
        
        if len(better_crops) > 0 and predicted_wf > crop_wf.min():
            suggestion += f"**💡 Consider These Water-Efficient Alternatives:**\n{crop_list}\n\n"
        
        suggestion += f"**💧 Recommended Irrigation Methods to Save Water:**\n\n"
        suggestion += f"1. **Drip Irrigation System** ✅\n"
        suggestion += f"   - Saves 30-50% water compared to flood irrigation\n"
        suggestion += f"   - Delivers water directly to plant roots\n"
        suggestion += f"   - Best option for high water usage crops\n\n"
        suggestion += f"2. **Sprinkler Irrigation** 🌊\n"
        suggestion += f"   - Saves 20-40% water\n"
        suggestion += f"   - Good for uniform water distribution\n\n"
        suggestion += f"3. **Rainwater Harvesting** 🌧️\n"
        suggestion += f"   - Collect and store rainwater\n"
        suggestion += f"   - Use stored water during dry periods"
    
    elif 60 <= score < 80:
        suggestion = f"ℹ️ **Moderate Water Usage**\n\n"
        suggestion += f"{crop} uses **{predicted_wf:.0f} liters** per kg. Water usage is moderate but can be improved.\n\n"
        
        if len(better_crops) > 0 and predicted_wf > crop_wf.min():
            suggestion += f"**💡 More Water-Efficient Alternatives in Your Region:**\n{crop_list}\n\n"
        
        suggestion += f"**💧 Suggested Irrigation Methods for Better Efficiency:**\n\n"
        suggestion += f"1. **Drip Irrigation** ✅\n"
        suggestion += f"   - Further reduce water usage by 30-40%\n"
        suggestion += f"   - More efficient than current methods\n\n"
        suggestion += f"2. **Mulching** 🌿\n"
        suggestion += f"   - Cover soil with organic materials\n"
        suggestion += f"   - Retain soil moisture and reduce evaporation\n"
        suggestion += f"   - Reduces irrigation frequency"
    
    else:
        suggestion = f"✅ **Excellent Choice!**\n\n"
        suggestion += f"{crop} is **water-efficient** at only **{predicted_wf:.0f} liters** per kg.\n\n"
        suggestion += f"**Your crop choice is optimal for water conservation!**\n\n"
        suggestion += f"Continue with your current practices. Your farming methods are sustainable."
    
    return suggestion, better_crops

# =========================================
# STREAMLIT DASHBOARD
# =========================================
def create_dashboard(predictor, df):
    st.set_page_config(
        page_title="🌱 Crop Water Advisor",
        page_icon="💧",
        layout="wide"
    )
    
    # Apply custom CSS
    apply_custom_css()
    
    # Header with nature theme
    st.markdown("""
        <div style='text-align: center; padding: 20px; background: linear-gradient(135deg, #667eea 0%, #764ba2 100%); border-radius: 10px; margin-bottom: 20px;'>
            <h1 style='color: white; margin: 0;'>🌾 Crop Water Footprint Prediction System 💧</h1>
            <p style='color: #e8f5e9; margin-top: 10px; font-size: 16px;'>Water Conservation Guidance for Sustainable Agriculture</p>
        </div>
    """, unsafe_allow_html=True)
    
    st.markdown("---")
    
    # Sidebar inputs
    st.sidebar.markdown("### 🌍 Select Your Region")
    
    states = sorted(df['State'].dropna().unique().tolist())
    state = st.sidebar.selectbox("🗺️ State", states)
    
    districts_in_state = sorted(df[df['State'] == state]['District'].dropna().unique().tolist())
    district = st.sidebar.selectbox("📍 District", districts_in_state)
    
    st.sidebar.markdown("---")
    st.sidebar.markdown("### 🌾 Crop Details")
    
    region_crops = get_regional_crops(df, state, district)
    if not region_crops:
        region_crops = sorted(df['Crop'].dropna().unique().tolist())
    
    crop = st.sidebar.selectbox("🌱 Crop", region_crops)
    
    available_seasons = sorted(df[
        (df['State'] == state) & 
        (df['District'] == district) & 
        (df['Crop'] == crop)
    ]['Season'].dropna().unique().tolist())
    
    if not available_seasons:
        available_seasons = sorted(df[
            (df['State'] == state) & 
            (df['Crop'] == crop)
        ]['Season'].dropna().unique().tolist())
    
    if not available_seasons:
        available_seasons = ['Kharif', 'Rabi', 'Whole Year']
    
    season = st.sidebar.selectbox("🗓️ Season", available_seasons)
    
    st.sidebar.markdown("---")
    st.sidebar.markdown("### 📊 Yield Information")
    
    yield_val = st.sidebar.number_input(
        "🌾 Yield (tonnes/hectare)",
        min_value=0.1,
        max_value=50.0,
        value=2.5,
        step=0.1,
        help="Expected crop yield from your field"
    )
    
    climate_data = get_regional_climate_data(df, state, district, season)
    
    with st.sidebar.expander("🌤️ Your Region's Climate"):
        st.markdown(f"""
            <div style='background-color: #e8f5e9; padding: 15px; border-radius: 10px;'>
                <p style='margin: 5px 0; color: #1b5e20;'><strong>🌧️ Average Rainfall:</strong> {climate_data['Rainfall_mm']:.0f} mm</p>
                <p style='margin: 5px 0; color: #1b5e20;'><strong>🌡️ Max Temperature:</strong> {climate_data['Temp_Max_C']:.1f}°C</p>
                <p style='margin: 5px 0; color: #1b5e20;'><strong>❄️ Min Temperature:</strong> {climate_data['Temp_Min_C']:.1f}°C</p>
                <hr style='margin: 10px 0;'>
                <p style='margin: 5px 0; font-size: 12px; color: #2e7d32;'>📌 Based on historical data for your region</p>
            </div>
        """, unsafe_allow_html=True)
    
    st.sidebar.markdown("---")
    
    if st.sidebar.button("🔍 Analyze Water Usage", type="primary"):
        try:
            input_data = pd.DataFrame({
                'Crop': [crop],
                'State': [state],
                'District': [district],
                'Season': [season],
                'Yield': [yield_val],
                'Rainfall_mm': [climate_data['Rainfall_mm']],
                'Temp_Max_C': [climate_data['Temp_Max_C']],
                'Temp_Min_C': [climate_data['Temp_Min_C']]
            })
            
            predicted_footprint = predictor.predict(input_data)[0]
            
            WFp = predicted_footprint
            WFmin = df['Total_WF_L_kg'].min()
            WFmax = df['Total_WF_L_kg'].max()
            sustainability_score = 100 * (1 - (WFp - WFmin) / (WFmax - WFmin))
            sustainability_score = max(0, min(100, sustainability_score))
            
            # Results header
            st.markdown(f"""
                <div style='background: linear-gradient(135deg, #4caf50 0%, #81c784 100%); padding: 20px; border-radius: 10px; margin-bottom: 20px;'>
                    <h2 style='color: white; margin: 0;'>💧 Water Analysis for {crop}</h2>
                    <p style='color: #e8f5e9; margin-top: 5px;'>📍 {district}, {state} | 🗓️ {season} Season</p>
                </div>
            """, unsafe_allow_html=True)
            
            # Metric cards
            col1, col2, col3 = st.columns(3)
            
            with col1:
                st.markdown("""
                    <div style='text-align: center; padding: 10px; background-color: #e3f2fd; border-radius: 8px;'>
                        <h4 style='color: #1565c0; margin: 5px 0;'>💧 Water Usage</h4>
                    </div>
                """, unsafe_allow_html=True)
                
                st.markdown(f"""
                    <div style='text-align: center; padding: 20px; background-color: white; border-radius: 8px; margin-top: 10px; box-shadow: 0 2px 4px rgba(0,0,0,0.1);'>
                        <h2 style='color: #1565c0; margin: 0;'>{predicted_footprint:.0f} L/kg</h2>
                    </div>
                """, unsafe_allow_html=True)
                
                avg_wf = df['Total_WF_L_kg'].mean()
                diff = predicted_footprint - avg_wf
                if diff > 0:
                    st.markdown(f"<p style='text-align: center; color: #d32f2f; margin-top: 10px;'>⬆️ Above average by {abs(diff):.0f} L/kg</p>", unsafe_allow_html=True)
                else:
                    st.markdown(f"<p style='text-align: center; color: #388e3c; margin-top: 10px;'>⬇️ Below average by {abs(diff):.0f} L/kg</p>", unsafe_allow_html=True)
            
            with col2:
                st.markdown("""
                    <div style='text-align: center; padding: 10px; background-color: #f3e5f5; border-radius: 8px;'>
                        <h4 style='color: #6a1b9a; margin: 5px 0;'>⭐ Sustainability Score</h4>
                    </div>
                """, unsafe_allow_html=True)
                
                # Color-coded score
                if sustainability_score > 80:
                    score_color = "#388e3c"
                    score_emoji = "🌟"
                    score_text = "Excellent"
                elif sustainability_score > 60:
                    score_color = "#f57c00"
                    score_emoji = "⚠️"
                    score_text = "Moderate"
                else:
                    score_color = "#d32f2f"
                    score_emoji = "❗"
                    score_text = "Needs Improvement"
                
                st.markdown(f"""
                    <div style='text-align: center; padding: 20px; background-color: white; border-radius: 8px; margin-top: 10px; box-shadow: 0 2px 4px rgba(0,0,0,0.1);'>
                        <h2 style='color: {score_color}; margin: 0;'>{sustainability_score:.0f}/100</h2>
                        <p style='color: {score_color}; margin: 10px 0 0 0;'>{score_emoji} {score_text}</p>
                    </div>
                """, unsafe_allow_html=True)
            
            with col3:
                st.markdown("""
                    <div style='text-align: center; padding: 10px; background-color: #e8f5e9; border-radius: 8px;'>
                        <h4 style='color: #2e7d32; margin: 5px 0;'>🚜 Water Per Hectare</h4>
                    </div>
                """, unsafe_allow_html=True)
                
                total_water_per_hectare = predicted_footprint * yield_val * 1000
                
                st.markdown(f"""
                    <div style='text-align: center; padding: 20px; background-color: white; border-radius: 8px; margin-top: 10px; box-shadow: 0 2px 4px rgba(0,0,0,0.1);'>
                        <h2 style='color: #2e7d32; margin: 0;'>{total_water_per_hectare/1000:.0f} m³</h2>
                        <p style='color: #4caf50; margin: 10px 0 0 0;'>({total_water_per_hectare:.0f} liters)</p>
                    </div>
                """, unsafe_allow_html=True)
            
            # Recommendations section
            st.markdown("## 🎯 Personalized Recommendations")
            
            recommendation, better_crops = recommend_crop(
                crop, state, district, season, sustainability_score, df, predicted_footprint
            )
            
            if sustainability_score < 70:
                st.warning(recommendation)
            else:
                st.success(recommendation)
            
            st.markdown("---")
            
            # Expandable sections for detailed analysis
            if len(better_crops) > 0:
                with st.expander("📊 Detailed Crop Comparison Chart"):
                    comparison_df = pd.DataFrame({
                        'Crop': list(better_crops.index) + [f"{crop} (Current)"],
                        'Water (L/kg)': list(better_crops.values) + [predicted_footprint],
                        'Type': ['Alternative'] * len(better_crops) + ['Current']
                    })
                    
                    fig = px.bar(
                        comparison_df,
                        x='Crop',
                        y='Water (L/kg)',
                        color='Type',
                        color_discrete_map={
                            'Alternative': '#66bb6a',
                            'Current': '#ef5350'
                        },
                        title="Water Usage Comparison - Your Region",
                        text='Water (L/kg)'
                    )
                    
                    fig.update_traces(
                        texttemplate='%{text:.0f}L',
                        textposition='outside',
                        marker_line_color='#2e7d32',
                        marker_line_width=2
                    )
                    
                    fig.update_layout(
                        showlegend=True,
                        height=450,
                        plot_bgcolor='rgba(232, 245, 233, 0.3)',
                        paper_bgcolor='white',
                        font=dict(family="Poppins", color="#1b5e20"),
                        title_font_size=20,
                        xaxis_title="Crop Type",
                        yaxis_title="Water Usage (Liters per kg)",
                        legend=dict(
                            bgcolor="rgba(255,255,255,0.9)",
                            bordercolor="#4caf50",
                            borderwidth=2
                        )
                    )
                    
                    st.plotly_chart(fig, use_container_width=True)
            
            # Water sources breakdown
            with st.expander("💧 Water Sources Breakdown"):
                st.markdown("""
                    <div style='background-color: #e3f2fd; padding: 15px; border-radius: 8px; margin-bottom: 20px;'>
                        <h4 style='color: #1565c0; margin: 0 0 10px 0;'>📖 Understanding the Chart Below</h4>
                        <p style='color: #1976d2; margin: 5px 0;'>This pie chart shows where the water comes from to grow your crop:</p>
                        <ul style='color: #1976d2; margin: 10px 0;'>
                            <li><strong>💧 Irrigation:</strong> Water you supply through pipes, drip systems, or sprinklers</li>
                            <li><strong>🌧️ Rainfall:</strong> Natural rain that falls on your field</li>
                            <li><strong>♻️ Other Sources:</strong> Groundwater absorbed by roots, soil moisture, and dew</li>
                        </ul>
                        <p style='color: #0d47a1; margin: 10px 0 0 0; font-size: 14px;'><em>💡 Note: These percentages are typical distributions. Your actual values may vary based on irrigation practices.</em></p>
                    </div>
                """, unsafe_allow_html=True)
                
                col_a, col_b = st.columns([1, 1])
                
                with col_a:
                    breakdown_df = pd.DataFrame({
                        'Source': [
                            '💧 Irrigation',
                            '🌧️ Rainfall',
                            '♻️ Other Sources'
                        ],
                        'Amount': [
                            predicted_footprint * 0.4,
                            predicted_footprint * 0.5,
                            predicted_footprint * 0.1
                        ]
                    })
                    
                    fig_pie = px.pie(
                        breakdown_df,
                        values='Amount',
                        names='Source',
                        color_discrete_sequence=['#42a5f5', '#66bb6a', '#9ccc65'],
                        hole=0.4,
                        title="Water Sources Distribution"
                    )
                    
                    fig_pie.update_traces(
                        textposition='inside',
                        textinfo='percent+label',
                        marker=dict(line=dict(color='white', width=3))
                    )
                    
                    fig_pie.update_layout(
                        font=dict(family="Poppins", size=12),
                        paper_bgcolor='white',
                        height=400
                    )
                    
                    st.plotly_chart(fig_pie, use_container_width=True)
                
                with col_b:
                    st.markdown("""
                        <div style='background-color: #f1f8e9; padding: 20px; border-radius: 8px; height: 350px;'>
                            <h4 style='color: #33691e; margin: 0 0 15px 0;'>💡 Understanding Water Sources</h4>
                            <p style='color: #558b2f; margin: 10px 0;'><strong>💧 Irrigation (40%):</strong> Water you actively provide through various methods</p>
                            <p style='color: #558b2f; margin: 10px 0;'><strong>🌧️ Rainfall (50%):</strong> Natural precipitation contributing to crop growth</p>
                            <p style='color: #558b2f; margin: 10px 0;'><strong>♻️ Other Sources (10%):</strong> Groundwater, moisture retention, and soil reserves</p>
                        </div>
                    """, unsafe_allow_html=True)
            
            # Simple explanation
            with st.expander("📖 Simple Explanation - What Does This Mean?"):
                buckets = total_water_per_hectare / 20
                
                col_x, col_y = st.columns(2)
                
                with col_x:
                    st.markdown(f"""
                        <div style='background-color: #fff3e0; padding: 20px; border-radius: 8px;'>
                            <h4 style='color: #e65100; margin: 0 0 15px 0;'>🪣 For One Hectare of {crop}:</h4>
                            <p style='color: #ef6c00; margin: 10px 0;'><strong>🪣 {buckets:.0f} buckets</strong> of water needed (1 bucket = 20 liters)</p>
                            <p style='color: #ef6c00; margin: 10px 0;'><strong>👨‍👩‍👧‍👦 Equals</strong> daily water use of <strong>{total_water_per_hectare/50:.0f} people</strong></p>
                            <p style='color: #ef6c00; margin: 10px 0;'><strong>🚰 Requires {total_water_per_hectare/1000:.0f} water tankers</strong> (1000 liter capacity each)</p>
                        </div>
                    """, unsafe_allow_html=True)
                
                with col_y:
                    if sustainability_score > 70:
                        st.markdown("""
                            <div style='background-color: #e8f5e9; padding: 20px; border-radius: 8px;'>
                                <h4 style='color: #2e7d32; margin: 0 0 15px 0;'>✅ Excellent Water Management!</h4>
                                <p style='color: #388e3c; margin: 8px 0;'>🌟 Your crop choice is water-efficient</p>
                                <p style='color: #388e3c; margin: 8px 0;'>♻️ You're contributing to sustainable farming</p>
                                <p style='color: #388e3c; margin: 8px 0;'>🌍 Helping conserve precious water resources</p>
                                <p style='color: #388e3c; margin: 8px 0;'>👍 Keep up the great work!</p>
                            </div>
                        """, unsafe_allow_html=True)
                    else:
                        st.markdown("""
                            <div style='background-color: #ffebee; padding: 20px; border-radius: 8px;'>
                                <h4 style='color: #c62828; margin: 0 0 15px 0;'>⚠️ Opportunity for Improvement</h4>
                                <p style='color: #d32f2f; margin: 8px 0;'>💡 Consider water-efficient alternatives</p>
                                <p style='color: #d32f2f; margin: 8px 0;'>💧 Improve irrigation methods (drip/sprinkler)</p>
                                <p style='color: #d32f2f; margin: 8px 0;'>🌧️ Implement rainwater harvesting</p>
                                <p style='color: #d32f2f; margin: 8px 0;'>📊 Review recommendations above for guidance</p>
                            </div>
                        """, unsafe_allow_html=True)
            
            # Regional insights
            with st.expander("🌍 Regional Water Usage Insights"):
                regional_stats = df[
                    (df['State'] == state) & 
                    (df['District'] == district)
                ]
                
                if len(regional_stats) > 0:
                    avg_regional_wf = regional_stats['Total_WF_L_kg'].mean()
                    min_regional_wf = regional_stats['Total_WF_L_kg'].min()
                    max_regional_wf = regional_stats['Total_WF_L_kg'].max()
                    
                    # Regional comparison chart
                    regional_comparison = pd.DataFrame({
                        'Category': ['Your Crop', 'Regional Average', 'Best in Region', 'Highest in Region'],
                        'Water Usage (L/kg)': [predicted_footprint, avg_regional_wf, min_regional_wf, max_regional_wf],
                        'Color': ['#42a5f5', '#66bb6a', '#4caf50', '#ef5350']
                    })
                    
                    fig_regional = go.Figure(data=[
                        go.Bar(
                            x=regional_comparison['Category'],
                            y=regional_comparison['Water Usage (L/kg)'],
                            marker_color=regional_comparison['Color'],
                            text=regional_comparison['Water Usage (L/kg)'].round(0),
                            textposition='outside',
                            marker_line_color='#2e7d32',
                            marker_line_width=2
                        )
                    ])
                    
                    fig_regional.update_layout(
                        title=f"Water Usage Comparison in {district}, {state}",
                        xaxis_title="Category",
                        yaxis_title="Water Usage (L/kg)",
                        plot_bgcolor='rgba(232, 245, 233, 0.3)',
                        paper_bgcolor='white',
                        font=dict(family="Poppins", color="#1b5e20", size=14),
                        height=400,
                        showlegend=False
                    )
                    
                    st.plotly_chart(fig_regional, use_container_width=True)
                    
                    st.markdown(f"""
                        <div style='background-color: #e8f5e9; padding: 15px; border-radius: 8px; margin-top: 15px;'>
                            <h4 style='color: #2e7d32; margin: 0 0 10px 0;'>📊 Regional Statistics</h4>
                            <p style='color: #388e3c; margin: 5px 0;'>• Average water usage in your district: <strong>{avg_regional_wf:.0f} L/kg</strong></p>
                            <p style='color: #388e3c; margin: 5px 0;'>• Most efficient crop in region: <strong>{min_regional_wf:.0f} L/kg</strong></p>
                            <p style='color: #388e3c; margin: 5px 0;'>• Your crop's efficiency rank: <strong>{'Better than average' if predicted_footprint < avg_regional_wf else 'Room for improvement'}</strong></p>
                        </div>
                    """, unsafe_allow_html=True)
        
        except Exception as e:
            st.error(f"❌ An error occurred: {str(e)}")
            st.info("💡 Please ensure all information is filled correctly and try again.")
    
    # Information panels at bottom
    st.markdown("---")
    
    info_col1, info_col2, info_col3 = st.columns(3)
    
    with info_col1:
        st.markdown("""
            <div style='background-color: #e3f2fd; padding: 20px; border-radius: 8px; height: 200px;'>
                <h4 style='color: #1565c0; margin: 0 0 10px 0;'>❓ How It Works</h4>
                <p style='color: #1976d2; font-size: 14px;'>Our AI system analyzes your region's climate, crop type, and season to predict water requirements. All climate data comes from historical records specific to your location.</p>
            </div>
        """, unsafe_allow_html=True)
    
    with info_col2:
        st.markdown("""
            <div style='background-color: #fff3e0; padding: 20px; border-radius: 8px; height: 200px;'>
                <h4 style='color: #e65100; margin: 0 0 10px 0;'>💡 Water Saving Tips</h4>
                <p style='color: #ef6c00; font-size: 14px;'>
                    1. Use drip irrigation (saves 30-50%)<br>
                    2. Apply mulching techniques<br>
                    3. Water during early morning<br>
                    4. Harvest rainwater
                </p>
            </div>
        """, unsafe_allow_html=True)
    
    with info_col3:
        st.markdown("""
            <div style='background-color: #f3e5f5; padding: 20px; border-radius: 8px; height: 200px;'>
                <h4 style='color: #6a1b9a; margin: 0 0 10px 0;'>🎯 Our Mission</h4>
                <p style='color: #7b1fa2; font-size: 14px;'>Empowering farmers with data-driven insights to make sustainable crop choices, conserve water resources, and contribute to environmental protection.</p>
            </div>
        """, unsafe_allow_html=True)

# =========================================
# MAIN EXECUTION
# =========================================
if __name__ == "__main__":
    try:
        df = pd.read_csv("crop_dataset.csv")
    except FileNotFoundError:
        st.error("❌ Dataset file 'crop_dataset.csv' not found!")
        st.stop()
    
    predictor = WaterFootprintPredictor()
    
    if not predictor.load_model():
        with st.spinner("🔄 Training AI model for the first time... This may take a moment."):
            results = predictor.train_and_save(df)
    else:
        st.sidebar.success("✅ AI Model Ready")
    
    create_dashboard(predictor, df)