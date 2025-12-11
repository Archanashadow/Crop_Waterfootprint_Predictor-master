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
    # Filter crops from the same region
    regional_data = df[
        (df['State'] == state) & 
        (df['District'] == district) & 
        (df['Season'] == season)
    ]
    
    if len(regional_data) < 3:
        regional_data = df[(df['State'] == state) & (df['Season'] == season)]
    
    # Get average water footprint for crops in this region
    crop_wf = regional_data.groupby('Crop')['Total_WF_L_kg'].mean().sort_values()
    
    # Find crops with lower footprint than current
    better_crops = crop_wf[crop_wf < predicted_wf]
    
    if len(better_crops) == 0:
        better_crops = crop_wf.head(3)
    else:
        better_crops = better_crops.head(3)
    
    crop_list = ', '.join(better_crops.index.tolist())
    
    # Farmer-friendly messages with irrigation recommendations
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
        page_title="Crop Water Advisor", 
        page_icon="💧", 
        layout="wide"
    )
    
    st.title(" Crop water footprint prediction and recommendation system")
    st.markdown("### Water Saving Advice for Farmers")
    st.markdown("---")

    # Sidebar inputs
    st.sidebar.header(" Select Your Region")
    
    states = sorted(df['State'].dropna().unique().tolist())
    state = st.sidebar.selectbox("State", states)
    
    districts_in_state = sorted(df[df['State'] == state]['District'].dropna().unique().tolist())
    district = st.sidebar.selectbox("District", districts_in_state)
    
    st.sidebar.markdown("---")
    st.sidebar.header(" Crop Details")
    
    # Only show crops grown in this region
    region_crops = get_regional_crops(df, state, district)
    if not region_crops:
        region_crops = sorted(df['Crop'].dropna().unique().tolist())
    
    crop = st.sidebar.selectbox("Crop", region_crops)
    
    # Filter seasons based on region and crop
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
    
    season = st.sidebar.selectbox("Season", available_seasons)
    
    st.sidebar.markdown("---")
    st.sidebar.markdown("###  Yield")
    yield_val = st.sidebar.number_input(
        "Yield (tonnes/hectare)", 
        min_value=0.1, 
        max_value=50.0, 
        value=2.5, 
        step=0.1,
        help="How much crop you get from your field"
    )
    
    # Get climate data from dataset automatically
    climate_data = get_regional_climate_data(df, state, district, season)
    
    # Show climate info (read-only)
    with st.sidebar.expander(" Your Region's Climate"):
        st.info(f"""
        **Average Rainfall:** {climate_data['Rainfall_mm']:.0f} mm  
        **Max Temp:** {climate_data['Temp_Max_C']:.1f}°C  
        **Min Temp:** {climate_data['Temp_Min_C']:.1f}°C
        
        *(This data is from historical records of your region)*
        """)
    
    # Calculate button
    if st.sidebar.button(" Check Water Usage", type="primary"):
        try:
            # Create input dataframe with climate data from dataset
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
            
            # Make prediction
            predicted_footprint = predictor.predict(input_data)[0]
            
            # Calculate sustainability score
            WFp = predicted_footprint
            WFmin = df['Total_WF_L_kg'].min()
            WFmax = df['Total_WF_L_kg'].max()
            sustainability_score = 100 * (1 - (WFp - WFmin) / (WFmax - WFmin))
            sustainability_score = max(0, min(100, sustainability_score))
            
            # Display results
            st.markdown(f"##  Water Requirement for {crop}")
            st.markdown(f"###  Location: {district}, {state} | Season: {season}")
            st.markdown("---")
            
            col1, col2, col3 = st.columns(3)
            
            with col1:
                st.markdown("###  Water Usage")
                st.markdown(f"# {predicted_footprint:.0f} L/kg")
                avg_wf = df['Total_WF_L_kg'].mean()
                diff = predicted_footprint - avg_wf
                if diff > 0:
                    st.markdown(f"<p style='color: red;'>Above average by {abs(diff):.0f} L/kg</p>", unsafe_allow_html=True)
                else:
                    st.markdown(f"<p style='color: green;'>Below average by {abs(diff):.0f} L/kg</p>", unsafe_allow_html=True)
            
            with col2:
                st.markdown("###  Water Saving Score")
                st.markdown(f"# {sustainability_score:.0f}/100")
                if sustainability_score > 80:
                    st.markdown("<p style='color: green;'>⭐ Excellent</p>", unsafe_allow_html=True)
                elif sustainability_score > 60:
                    st.markdown("<p style='color: orange;'>⚠️ Moderate</p>", unsafe_allow_html=True)
                else:
                    st.markdown("<p style='color: red;'>❗ Needs Improvement</p>", unsafe_allow_html=True)
            
            with col3:
                st.markdown("###  Per Hectare")
                total_water_per_hectare = predicted_footprint * yield_val * 1000
                st.markdown(f"# {total_water_per_hectare/1000:.0f} m³")
                st.markdown(f"<p style='color: blue;'>{total_water_per_hectare:.0f} liters</p>", unsafe_allow_html=True)
            
            st.markdown("---")
            
            # Recommendation
            st.markdown("##  Advice & Recommendations")
            recommendation, better_crops = recommend_crop(
                crop, state, district, season, sustainability_score, df, predicted_footprint
            )
            
            if sustainability_score < 70:
                st.warning(recommendation)
            else:
                st.success(recommendation)
            
            # Charts in expandable sections - HIDDEN by default
            st.markdown("---")
            
            if len(better_crops) > 0:
                with st.expander(" View Detailed Crop Comparison Chart (Click to expand)"):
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
                            'Alternative': '#2ecc71', 
                            'Current': '#e74c3c'
                        },
                        title="Water Usage Comparison",
                        text='Water (L/kg)'
                    )
                    fig.update_traces(texttemplate='%{text:.0f}L', textposition='outside')
                    fig.update_layout(showlegend=True, height=400)
                    st.plotly_chart(fig, use_container_width=True)
            
            # Water sources breakdown
            with st.expander("🌊 View Water Sources Breakdown (Click to expand)"):
                breakdown_df = pd.DataFrame({
                    'Source': [
                        '💧 Irrigation', 
                        '🌧️ Rainfall', 
                        '♻️ Other'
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
                    color_discrete_sequence=['#3498db', '#2ecc71', '#95a5a6'],
                    hole=0.4
                )
                fig_pie.update_traces(textposition='inside', textinfo='percent+label')
                st.plotly_chart(fig_pie, use_container_width=True)
            
            # Simple explanation
            with st.expander(" Simple Explanation - What does this mean? (Click to expand)"):
                buckets = total_water_per_hectare / 20
                
                st.info(f"""
                **For one hectare of {crop}:**
                
                🪣 **{buckets:.0f} buckets of water needed**  
                (one bucket = 20 liters)
                
                👨‍👩‍👧‍👦 **Equal to daily water use of {total_water_per_hectare/50:.0f} people**
                
                🚰 **{total_water_per_hectare/1000:.0f} water tankers** (1000 liter capacity)
                """)
                
                if sustainability_score > 70:
                    st.success(" This crop is good for your region!")
                else:
                    st.warning(" Consider improving irrigation methods to save water")
        
        except Exception as e:
            st.error(f"❌ Something went wrong: {str(e)}")
            st.info("Please fill all information correctly")

    # Help section
    st.markdown("---")
    with st.expander("❓ How Does This Work?"):
        st.markdown("""
        This system tells you based on your region's climate and crop:
        - How much water your crop needs
        - Whether you can save water
        - Which alternative crops use less water
        - Best irrigation methods for your situation
        
        **📍 Important:** All climate data comes from historical records of your region
        """)
    
    with st.expander("💡 Water Saving Tips"):
        st.markdown("""
        ### How to Save Water in Farming
        
        1. **Drip Irrigation**: Save 30-50% water
        2. **Mulching**: Retain soil moisture
        3. **Right Timing**: Water in morning or evening
        4. **Rainwater Harvesting**: Collect and store rainwater
        5. **Choose Water-Efficient Crops**: See recommendations above
        """)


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
        with st.spinner("🔄 Training model for the first time..."):
            results = predictor.train_and_save(df)
    else:
        st.sidebar.success("✅ Model Ready")

    create_dashboard(predictor, df)