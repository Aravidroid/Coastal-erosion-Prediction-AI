# Coastal Erosion Prediction System

A comprehensive full-stack AI-powered web dashboard for predicting coastal erosion risk from tropical cyclone track data.

## Overview

The Coastal Erosion Prediction System combines historical tropical storm track data with advanced machine learning to predict erosion risk in coastal regions. The system uses XGBoost to model complex relationships between storm characteristics (wind speed, pressure, location) and erosion potential.

## Technology Stack

- **Backend**: Flask (Python web framework)
- **Data Processing**: Dask (distributed processing)
- **ML Model**: XGBoost Regressor
- **Visualization**: Plotly & Matplotlib
- **Frontend**: HTML5, CSS3, JavaScript
- **Data Science**: Pandas, NumPy, Scikit-learn

## Project Structure

```
Coastal Erosion Prediction/
├── data/
│   └── Historical_Tropical_Storm_Tracks.csv    # Raw cyclone track data
├── models/
│   ├── erosion_model.pkl                       # Trained XGBoost model
│   └── erosion_model_scaler.pkl                # Feature scaler
├── static/
│   ├── css/
│   │   └── style.css                          # Dashboard styling
│   └── js/
│       └── main.js                            # JavaScript utilities
├── templates/
│   ├── base.html                              # Base template
│   ├── dashboard.html                         # Main dashboard page
│   ├── about.html                             # About page
│   └── error.html                             # Error page
├── src/                                       # Source utilities (optional)
├── outputs/
│   ├── processed_data.csv                     # Preprocessed dataset
│   ├── data_stats.json                        # Data statistics
│   └── model_metrics.json                     # Model evaluation metrics
├── preprocessing.py                           # Data preprocessing pipeline
├── train_model.py                             # Model training pipeline
├── app.py                                     # Flask application
├── requirements.txt                           # Python dependencies
└── README.md                                  # This file
```

## Installation

### Prerequisites
- Python 3.8+
- pip (Python package manager)

### Setup Steps

1. **Clone/Navigate to the project directory**:
   ```bash
   cd "Coastal Erosion Prediction"
   ```

2. **Create a virtual environment** (recommended):
   ```bash
   python -m venv venv
   
   # Activate virtual environment
   # On Windows:
   venv\Scripts\activate
   # On macOS/Linux:
   source venv/bin/activate
   ```

3. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

## Usage

### Step 1: Preprocess Data

Process the raw cyclone track data using Dask:

```bash
python preprocessing.py
```

This will:
- Load the CSV data using Dask for distributed processing
- Engineer 11 relevant features:
  - Cyclone intensity (encoded)
  - Wind-pressure relationship
  - Basin encoding
  - Geographic proximity (latitude, longitude)
  - Seasonal features (month, year)
  - Distance metrics
- Create synthetic erosion risk scores
- Save processed data to `outputs/processed_data.csv`
- Generate data statistics in `outputs/data_stats.json`

### Step 2: Train the Model

Train the XGBoost regressor:

```bash
python train_model.py
```

This will:
- Load preprocessed data
- Split into 80% training and 20% test sets
- Scale features using StandardScaler
- Train XGBoost model with 200 estimators
- Evaluate model using:
  - **RMSE** (Root Mean Squared Error)
  - **MAE** (Mean Absolute Error)
  - **R² Score** (Coefficient of Determination)
- Save model to `models/erosion_model.pkl`
- Save scaler to `models/erosion_model_scaler.pkl`
- Export metrics to `outputs/model_metrics.json`

### Step 3: Run the Flask Application

Start the web dashboard:

```bash
python app.py
```

The application will be available at: `http://localhost:5000`

## Features

### Dashboard Components

1. **Key Metrics Overview**
   - Total storm records
   - Average erosion risk score
   - High-risk event count
   - Average wind speed

2. **Model Performance**
   - RMSE metric
   - MAE metric
   - R² score

3. **Interactive Visualizations**
   - Erosion risk distribution (histogram)
   - Wind speed vs risk scatter plot
   - Geographic storm distribution map
   - Storm intensity distribution
   - Temporal trends
   - Feature importance chart

4. **Erosion Risk Predictor**
   - Interactive form to input storm parameters
   - Real-time predictions
   - Risk classification (Low/Medium/High)
   - Visual risk indicator

### API Endpoints

- `GET /` - Main dashboard page
- `GET /about` - About page with project details
- `POST /api/predict` - Predict erosion risk
- `GET /api/data-summary` - Get data summary statistics
- `GET /api/model-details` - Get model metrics and feature importance

## Feature Engineering

### Engineered Features

1. **Intensity**: Storm category encoded (TD=1, TS=2, H1=3...H5=7)
2. **Wind-Pressure Ratio**: Relationship between wind and pressure
3. **Basin Encoding**: Geographic basin classification
4. **Seasonal Features**: Month and year
5. **Geographic Features**: Latitude and longitude absolute values

### Erosion Risk Score Calculation

The synthetic erosion risk score (0-100) is computed from:

- **Wind Speed (35% weight)**: Normalized wind in knots
- **Atmospheric Pressure (30% weight)**: Lower pressure = higher risk
- **Latitude Proximity (20% weight)**: Distance from vulnerable latitudes (15-30°N)
- **Longitude Proximity (15% weight)**: Distance from populated coastal areas

```
Risk Score = (0.35 × wind_score + 0.30 × pressure_score + 
              0.20 × lat_score + 0.15 × long_score) × 100
```

## Model Configuration

### XGBoost Parameters
- **n_estimators**: 200 (number of boosting rounds)
- **max_depth**: 6 (tree depth)
- **learning_rate**: 0.1 (shrinkage)
- **subsample**: 0.8 (row sampling)
- **colsample_bytree**: 0.8 (feature sampling)
- **objective**: reg:squarederror (regression)

### Data Split
- Training: 80%
- Testing: 20%

## Risk Levels

- **Low Risk**: Score < 30
  - Minimal coastal impact expected
  - Standard monitoring sufficient

- **Medium Risk**: Score 30-60
  - Moderate erosion risk
  - Enhanced precautions recommended

- **High Risk**: Score ≥ 60
  - Significant erosion risk
  - Protective measures required

## Data Source

The project uses historical tropical storm track data (`Historical_Tropical_Storm_Tracks.csv`) containing:
- Storm position (latitude, longitude)
- Wind speed (knots)
- Atmospheric pressure (mb)
- Storm category classification
- Basin information
- Temporal data (year, month, day, time)

## Performance Metrics

The trained model achieves:
- **RMSE**: Measures average prediction error
- **MAE**: Average absolute deviation from actual values
- **R² Score**: Explains variance in erosion risk

## Troubleshooting

### Issue: Model not found when running app
**Solution**: Ensure you've completed preprocessing and training steps first.

### Issue: Missing data files
**Solution**: Check that the input CSV is in the `data/` directory.

### Issue: Port 5000 already in use
**Solution**: Modify the port in `app.py` or stop the process using port 5000.

### Issue: Out of memory with Dask
**Solution**: Adjust Dask settings in `preprocessing.py` or process data in chunks.

## Future Enhancements

- Real-time weather API integration
- Historical accuracy tracking
- Multi-region support
- Advanced forecasting
- User authentication and saved predictions
- Export reports functionality
- Mobile app version

## Author

Created as part of the AI-powered coastal erosion prediction initiative.

## License

This project is provided as-is for educational and research purposes.

## Support

For issues or questions, please review the code comments or consult the About page in the application.
