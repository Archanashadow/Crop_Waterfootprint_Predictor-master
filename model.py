import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
import time
import warnings
warnings.filterwarnings('ignore')

# Import various regression models
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor, AdaBoostRegressor, ExtraTreesRegressor
from sklearn.linear_model import LinearRegression, Ridge, Lasso, ElasticNet
from sklearn.tree import DecisionTreeRegressor
from sklearn.neighbors import KNeighborsRegressor
from sklearn.svm import SVR
from xgboost import XGBRegressor
from lightgbm import LGBMRegressor

# Set style for better visualizations
sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (14, 8)


class ModelComparison:
    """
    Compare multiple regression models for crop water footprint prediction
    """
    
    def __init__(self, dataset_path='crop_dataset.csv'):
        """Initialize and load dataset"""
        print("=" * 80)
        print("CROP WATER FOOTPRINT - MODEL COMPARISON")
        print("=" * 80)
        print("\n📂 Loading dataset...")
        
        self.df = pd.read_csv(dataset_path)
        self.X_train = None
        self.X_test = None
        self.y_train = None
        self.y_test = None
        self.scaler = StandardScaler()
        self.encoders = {}
        self.results = []
        
        print(f"✅ Dataset loaded: {len(self.df)} records")
        print(f"   Columns: {list(self.df.columns)}")
        print(f"   Target variable: Total_WF_L_kg")
        
    def engineer_features(self):
        """Feature engineering"""
        print("\n🔧 Engineering features...")
        
        df = self.df.copy()
        
        # Drop rows with missing critical values
        required_cols = ['Yield', 'Rainfall_mm', 'Temp_Max_C', 'Temp_Min_C', 'Total_WF_L_kg']
        df = df.dropna(subset=required_cols)
        
        # Create derived features
        df['temperature_range'] = df['Temp_Max_C'] - df['Temp_Min_C']
        df['precipitation_factor'] = 1 / (1 + df['Rainfall_mm'] / 100)
        
        # Season factor
        df['season_factor'] = df['Season'].map({
            'Kharif': 0.8,
            'Rabi': 1.2,
            'Whole Year': 1.0
        }).fillna(1.0)
        
        print(f"✅ Features engineered. Dataset size: {len(df)} records")
        return df
    
    def prepare_data(self):
        """Prepare features and target for modeling"""
        print("\n📊 Preparing data for modeling...")
        
        df = self.engineer_features()
        
        # Categorical columns
        categorical_cols = ['Crop', 'Season', 'State', 'District']
        
        # Numerical columns
        numerical_cols = [
            'Yield', 'Rainfall_mm', 'Temp_Max_C', 'Temp_Min_C',
            'temperature_range', 'precipitation_factor', 'season_factor'
        ]
        
        # Optional columns
        optional_cols = ['Humidity_percent', 'Wind_Speed_ms', 'Solar_Radiation_MJ',
                        'ET0_mm_day', 'Crop_ET_mm', 'Effective_Rainfall_mm']
        
        for col in optional_cols:
            if col in df.columns:
                numerical_cols.append(col)
        
        # Encode categorical variables
        for col in categorical_cols:
            if col in df.columns:
                self.encoders[col] = LabelEncoder()
                df[f'{col}_encoded'] = self.encoders[col].fit_transform(df[col].astype(str))
        
        # Create feature list
        encoded_cols = [f'{col}_encoded' for col in categorical_cols if col in df.columns]
        available_numerical = [col for col in numerical_cols if col in df.columns]
        feature_cols = encoded_cols + available_numerical
        
        # Prepare X and y
        X = df[feature_cols].copy()
        y = df['Total_WF_L_kg'].copy()
        
        # Handle missing values
        X = X.fillna(X.mean())
        
        # Split data
        self.X_train, self.X_test, self.y_train, self.y_test = train_test_split(
            X, y, test_size=0.2, random_state=42
        )
        
        # Scale features
        self.X_train_scaled = self.scaler.fit_transform(self.X_train)
        self.X_test_scaled = self.scaler.transform(self.X_test)
        
        print(f"✅ Data prepared:")
        print(f"   Training samples: {len(self.X_train)}")
        print(f"   Testing samples: {len(self.X_test)}")
        print(f"   Features: {len(feature_cols)}")
        print(f"   Feature names: {feature_cols[:5]}... (showing first 5)")
    
    def get_models(self):
        """Define all models to compare"""
        models = {
            # Tree-based models
            'Random Forest': RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1),
            'Extra Trees': ExtraTreesRegressor(n_estimators=100, random_state=42, n_jobs=-1),
            'Decision Tree': DecisionTreeRegressor(random_state=42),
            
            # Boosting models
            'Gradient Boosting': GradientBoostingRegressor(n_estimators=100, random_state=42),
            'XGBoost': XGBRegressor(n_estimators=100, random_state=42, n_jobs=-1, verbosity=0),
            'LightGBM': LGBMRegressor(n_estimators=100, random_state=42, n_jobs=-1, verbose=-1),
            'AdaBoost': AdaBoostRegressor(n_estimators=100, random_state=42),
            
            # Linear models
            'Linear Regression': LinearRegression(),
            'Ridge Regression': Ridge(alpha=1.0),
            'Lasso Regression': Lasso(alpha=1.0),
            'ElasticNet': ElasticNet(alpha=1.0),
            
            # Other models
            'K-Nearest Neighbors': KNeighborsRegressor(n_neighbors=5),
            'Support Vector Regression': SVR(kernel='rbf')
        }
        
        return models
    
    def evaluate_model(self, name, model, use_scaled=False):
        """Train and evaluate a single model"""
        print(f"\n   Training {name}...", end=" ")
        
        # Select scaled or unscaled data
        X_train = self.X_train_scaled if use_scaled else self.X_train
        X_test = self.X_test_scaled if use_scaled else self.X_test
        
        # Train
        start_time = time.time()
        model.fit(X_train, self.y_train)
        training_time = time.time() - start_time
        
        # Predict
        y_pred_train = model.predict(X_train)
        y_pred_test = model.predict(X_test)
        
        # Calculate metrics
        train_r2 = r2_score(self.y_train, y_pred_train)
        test_r2 = r2_score(self.y_test, y_pred_test)
        train_rmse = np.sqrt(mean_squared_error(self.y_train, y_pred_train))
        test_rmse = np.sqrt(mean_squared_error(self.y_test, y_pred_test))
        train_mae = mean_absolute_error(self.y_train, y_pred_train)
        test_mae = mean_absolute_error(self.y_test, y_pred_test)
        
        # Cross-validation (5-fold)
        try:
            cv_scores = cross_val_score(model, X_train, self.y_train, 
                                       cv=5, scoring='r2', n_jobs=-1)
            cv_r2_mean = cv_scores.mean()
            cv_r2_std = cv_scores.std()
        except:
            cv_r2_mean = 0
            cv_r2_std = 0
        
        print(f"✓ (R² = {test_r2:.4f}, RMSE = {test_rmse:.2f})")
        
        return {
            'Model': name,
            'Train R²': train_r2,
            'Test R²': test_r2,
            'Train RMSE': train_rmse,
            'Test RMSE': test_rmse,
            'Train MAE': train_mae,
            'Test MAE': test_mae,
            'CV R² Mean': cv_r2_mean,
            'CV R² Std': cv_r2_std,
            'Training Time (s)': training_time,
            'Overfitting': train_r2 - test_r2
        }
    
    def compare_all_models(self):
        """Train and compare all models"""
        print("\n" + "=" * 80)
        print("🤖 TRAINING AND EVALUATING ALL MODELS")
        print("=" * 80)
        
        models = self.get_models()
        
        # Models that work better with scaled data
        scaled_models = ['K-Nearest Neighbors', 'Support Vector Regression', 
                        'Linear Regression', 'Ridge Regression', 'Lasso Regression', 'ElasticNet']
        
        for name, model in models.items():
            use_scaled = name in scaled_models
            result = self.evaluate_model(name, model, use_scaled)
            self.results.append(result)
        
        # Create results dataframe
        self.results_df = pd.DataFrame(self.results)
        self.results_df = self.results_df.sort_values('Test R²', ascending=False)
        
        print("\n✅ All models trained and evaluated!")
    
    def print_results_table(self):
        """Print detailed results table"""
        print("\n" + "=" * 80)
        print("📊 DETAILED RESULTS TABLE")
        print("=" * 80)
        
        # Round for better display
        display_df = self.results_df.copy()
        display_df['Train R²'] = display_df['Train R²'].round(4)
        display_df['Test R²'] = display_df['Test R²'].round(4)
        display_df['Train RMSE'] = display_df['Train RMSE'].round(2)
        display_df['Test RMSE'] = display_df['Test RMSE'].round(2)
        display_df['Train MAE'] = display_df['Train MAE'].round(2)
        display_df['Test MAE'] = display_df['Test MAE'].round(2)
        display_df['CV R² Mean'] = display_df['CV R² Mean'].round(4)
        display_df['CV R² Std'] = display_df['CV R² Std'].round(4)
        display_df['Training Time (s)'] = display_df['Training Time (s)'].round(3)
        display_df['Overfitting'] = display_df['Overfitting'].round(4)
        
        print(display_df.to_string(index=False))
    
    def print_summary(self):
        """Print summary with best model recommendation"""
        print("\n" + "=" * 80)
        print("🏆 SUMMARY & RECOMMENDATIONS")
        print("=" * 80)
        
        best_model = self.results_df.iloc[0]
        
        print(f"\n🥇 BEST MODEL: {best_model['Model']}")
        print(f"   ├─ Test R² Score: {best_model['Test R²']:.4f}")
        print(f"   ├─ Test RMSE: {best_model['Test RMSE']:.2f} L/kg")
        print(f"   ├─ Test MAE: {best_model['Test MAE']:.2f} L/kg")
        print(f"   ├─ Cross-Validation R²: {best_model['CV R² Mean']:.4f} (±{best_model['CV R² Std']:.4f})")
        print(f"   ├─ Training Time: {best_model['Training Time (s)']:.3f} seconds")
        print(f"   └─ Overfitting Gap: {best_model['Overfitting']:.4f}")
        
        # Top 3 models
        print(f"\n🥈 Top 3 Models by Test R²:")
        for idx, row in self.results_df.head(3).iterrows():
            print(f"   {idx+1}. {row['Model']}: R² = {row['Test R²']:.4f}, RMSE = {row['Test RMSE']:.2f}")
        
        # Best for different criteria
        print(f"\n📈 Best Models by Different Criteria:")
        print(f"   ├─ Lowest RMSE: {self.results_df.sort_values('Test RMSE').iloc[0]['Model']}")
        print(f"   ├─ Lowest MAE: {self.results_df.sort_values('Test MAE').iloc[0]['Model']}")
        print(f"   ├─ Fastest Training: {self.results_df.sort_values('Training Time (s)').iloc[0]['Model']}")
        print(f"   └─ Least Overfitting: {self.results_df.sort_values('Overfitting').iloc[0]['Model']}")
        
        # Recommendation
        print(f"\n💡 RECOMMENDATION:")
        
        if best_model['Test R²'] > 0.85:
            print(f"   ✅ {best_model['Model']} is EXCELLENT for this dataset!")
            print(f"   The model explains {best_model['Test R²']*100:.2f}% of variance in water footprint.")
        elif best_model['Test R²'] > 0.75:
            print(f"   ✓ {best_model['Model']} is GOOD for this dataset.")
            print(f"   Consider hyperparameter tuning for better performance.")
        else:
            print(f"   ⚠️ {best_model['Model']} is MODERATE for this dataset.")
            print(f"   Consider feature engineering or ensemble methods.")
        
        if best_model['Overfitting'] > 0.1:
            print(f"\n   ⚠️ WARNING: Model shows signs of overfitting (gap = {best_model['Overfitting']:.4f})")
            print(f"   Recommendations:")
            print(f"   - Reduce model complexity")
            print(f"   - Add regularization")
            print(f"   - Collect more training data")
        
    def plot_comparison(self):
        """Create visualization comparing all models"""
        print("\n📊 Generating comparison plots...")
        
        fig, axes = plt.subplots(2, 2, figsize=(16, 12))
        
        # 1. R² Score Comparison
        ax1 = axes[0, 0]
        models = self.results_df['Model']
        train_r2 = self.results_df['Train R²']
        test_r2 = self.results_df['Test R²']
        
        x = np.arange(len(models))
        width = 0.35
        
        ax1.barh(x - width/2, train_r2, width, label='Train R²', alpha=0.8, color='skyblue')
        ax1.barh(x + width/2, test_r2, width, label='Test R²', alpha=0.8, color='coral')
        ax1.set_xlabel('R² Score', fontsize=12, fontweight='bold')
        ax1.set_title('Model Comparison - R² Score', fontsize=14, fontweight='bold')
        ax1.set_yticks(x)
        ax1.set_yticklabels(models, fontsize=10)
        ax1.legend()
        ax1.grid(axis='x', alpha=0.3)
        ax1.axvline(x=0.8, color='green', linestyle='--', alpha=0.5, label='Good (0.8)')
        
        # 2. RMSE Comparison
        ax2 = axes[0, 1]
        rmse_data = self.results_df.sort_values('Test RMSE')
        colors = ['green' if x < 100 else 'orange' if x < 200 else 'red' 
                  for x in rmse_data['Test RMSE']]
        ax2.barh(range(len(rmse_data)), rmse_data['Test RMSE'], color=colors, alpha=0.7)
        ax2.set_xlabel('RMSE (L/kg)', fontsize=12, fontweight='bold')
        ax2.set_title('Model Comparison - Test RMSE (Lower is Better)', fontsize=14, fontweight='bold')
        ax2.set_yticks(range(len(rmse_data)))
        ax2.set_yticklabels(rmse_data['Model'], fontsize=10)
        ax2.grid(axis='x', alpha=0.3)
        
        # 3. Training Time vs Performance
        ax3 = axes[1, 0]
        scatter = ax3.scatter(self.results_df['Training Time (s)'], 
                             self.results_df['Test R²'],
                             s=200, alpha=0.6, c=self.results_df['Test R²'], 
                             cmap='RdYlGn', edgecolors='black', linewidth=1)
        
        for idx, row in self.results_df.iterrows():
            ax3.annotate(row['Model'], 
                        (row['Training Time (s)'], row['Test R²']),
                        fontsize=8, ha='center')
        
        ax3.set_xlabel('Training Time (seconds)', fontsize=12, fontweight='bold')
        ax3.set_ylabel('Test R² Score', fontsize=12, fontweight='bold')
        ax3.set_title('Training Time vs Performance', fontsize=14, fontweight='bold')
        ax3.grid(alpha=0.3)
        plt.colorbar(scatter, ax=ax3, label='Test R²')
        
        # 4. Overfitting Analysis
        ax4 = axes[1, 1]
        overfitting_data = self.results_df.sort_values('Overfitting')
        colors = ['green' if x < 0.05 else 'orange' if x < 0.1 else 'red' 
                  for x in overfitting_data['Overfitting']]
        ax4.barh(range(len(overfitting_data)), overfitting_data['Overfitting'], 
                color=colors, alpha=0.7)
        ax4.set_xlabel('Overfitting Gap (Train R² - Test R²)', fontsize=12, fontweight='bold')
        ax4.set_title('Overfitting Analysis (Lower is Better)', fontsize=14, fontweight='bold')
        ax4.set_yticks(range(len(overfitting_data)))
        ax4.set_yticklabels(overfitting_data['Model'], fontsize=10)
        ax4.axvline(x=0.05, color='green', linestyle='--', alpha=0.5, label='Good (<0.05)')
        ax4.axvline(x=0.1, color='orange', linestyle='--', alpha=0.5, label='Moderate (<0.1)')
        ax4.legend()
        ax4.grid(axis='x', alpha=0.3)
        
        plt.tight_layout()
        plt.savefig('model_comparison_results.png', dpi=300, bbox_inches='tight')
        print("✅ Plots saved as 'model_comparison_results.png'")
        plt.show()
    
    def save_results(self, filename='model_comparison_results.csv'):
        """Save results to CSV"""
        self.results_df.to_csv(filename, index=False)
        print(f"\n💾 Results saved to '{filename}'")
    
    def run_full_comparison(self):
        """Run complete model comparison pipeline"""
        self.prepare_data()
        self.compare_all_models()
        self.print_results_table()
        self.print_summary()
        self.plot_comparison()
        self.save_results()
        
        print("\n" + "=" * 80)
        print("✅ MODEL COMPARISON COMPLETE!")
        print("=" * 80)


# =========================================
# MAIN EXECUTION
# =========================================
if __name__ == "__main__":
    # Run the comparison
    comparison = ModelComparison(dataset_path='crop_dataset.csv')
    comparison.run_full_comparison()
    
    print("\n📌 Key Takeaways:")
    print("   1. Check the plots to visualize model performance")
    print("   2. Review the results CSV for detailed metrics")
    print("   3. Consider the best model for your production system")
    print("   4. Balance between accuracy, speed, and complexity")
    print("\n" + "=" * 80)