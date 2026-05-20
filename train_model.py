import pandas as pd
import numpy as np
from xgboost import XGBRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.preprocessing import StandardScaler
import joblib
import json
from pathlib import Path


class ErosionRiskModel:
    """Train and evaluate XGBoost model for erosion risk prediction."""
    
    def __init__(self, processed_data_path):
        self.data_path = processed_data_path
        self.data = None
        self.model = None
        self.scaler = StandardScaler()
        self.feature_cols = None
        self.metrics = {}
        
    def load_data(self):
        """Load preprocessed data."""
        self.data = pd.read_csv(self.data_path)
        print(f"Loaded processed data: {self.data.shape}")
        return self
    
    def prepare_features(self):
        """Prepare features for model training."""
        # Select relevant features
        self.feature_cols = [
            'WIND_KTS', 'PRESSURE', 'LAT', 'LONG',
            'intensity', 'wind_pressure_ratio', 'basin_encoded',
            'month', 'year', 'lat_abs', 'long_abs'
        ]
        
        # Handle missing values
        X = self.data[self.feature_cols].fillna(self.data[self.feature_cols].mean())
        
        # Target variable
        y = self.data['erosion_risk_score']
        
        print(f"Features shape: {X.shape}")
        print(f"Target shape: {y.shape}")
        
        return X, y
    
    def split_data(self, X, y, test_size=0.2, random_state=42):
        """Split data into train and test sets."""
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=random_state
        )
        
        print(f"Training set: {X_train.shape}")
        print(f"Test set: {X_test.shape}")
        
        return X_train, X_test, y_train, y_test
    
    def scale_features(self, X_train, X_test):
        """Scale features using StandardScaler."""
        X_train_scaled = self.scaler.fit_transform(X_train)
        X_test_scaled = self.scaler.transform(X_test)
        
        return X_train_scaled, X_test_scaled
    
    def train_model(self, X_train, y_train):
        """Train XGBoost model."""
        self.model = XGBRegressor(
            n_estimators=200,
            max_depth=6,
            learning_rate=0.1,
            subsample=0.8,
            colsample_bytree=0.8,
            random_state=42,
            objective='reg:squarederror',
            verbosity=1
        )
        
        self.model.fit(X_train, y_train, verbose=True)
        print("Model training completed")
        return self
    
    def evaluate_model(self, X_test, y_test):
        """Evaluate model on test set."""
        y_pred = self.model.predict(X_test)
        
        rmse = np.sqrt(mean_squared_error(y_test, y_pred))
        mae = mean_absolute_error(y_test, y_pred)
        r2 = r2_score(y_test, y_pred)
        
        self.metrics = {
            'RMSE': float(rmse),
            'MAE': float(mae),
            'R2_Score': float(r2)
        }
        
        print("\n" + "="*50)
        print("MODEL EVALUATION METRICS")
        print("="*50)
        print(f"RMSE: {rmse:.4f}")
        print(f"MAE:  {mae:.4f}")
        print(f"R²:   {r2:.4f}")
        print("="*50)
        
        return self.metrics
    
    def get_feature_importance(self):
        """Get feature importance from model."""
        importance = pd.DataFrame({
            'feature': self.feature_cols,
            'importance': self.model.feature_importances_
        }).sort_values('importance', ascending=False)
        
        return importance
    
    def save_model(self, model_path):
        """Save trained model."""
        joblib.dump(self.model, model_path)
        print(f"Model saved to {model_path}")
        
        # Save scaler
        scaler_path = model_path.replace('.pkl', '_scaler.pkl')
        joblib.dump(self.scaler, scaler_path)
        print(f"Scaler saved to {scaler_path}")
        
        return self
    
    def save_metrics(self, metrics_path):
        """Save evaluation metrics."""
        metrics_data = {
            'metrics': self.metrics,
            'feature_importance': self.get_feature_importance().to_dict(orient='records')
        }
        
        with open(metrics_path, 'w') as f:
            json.dump(metrics_data, f, indent=2)
        
        print(f"Metrics saved to {metrics_path}")
        return self


def train_pipeline():
    """Run complete model training pipeline."""
    processed_data_path = "outputs/processed_data.csv"
    model_path = "models/erosion_model.pkl"
    metrics_path = "outputs/model_metrics.json"
    
    # Initialize and train
    trainer = ErosionRiskModel(processed_data_path)
    
    trainer.load_data()
    X, y = trainer.prepare_features()
    X_train, X_test, y_train, y_test = trainer.split_data(X, y)
    X_train_scaled, X_test_scaled = trainer.scale_features(X_train, X_test)
    
    trainer.train_model(X_train_scaled, y_train)
    metrics = trainer.evaluate_model(X_test_scaled, y_test)
    
    trainer.save_model(model_path)
    trainer.save_metrics(metrics_path)
    
    # Print feature importance
    print("\nFeature Importance:")
    print(trainer.get_feature_importance().to_string())
    
    return trainer


if __name__ == "__main__":
    train_pipeline()
