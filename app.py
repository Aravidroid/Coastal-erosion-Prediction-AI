from flask import Flask, render_template, request, jsonify
import pandas as pd
import numpy as np
import json
import joblib
from pathlib import Path
import plotly.graph_objects as go
import plotly.express as px
from sklearn.preprocessing import StandardScaler
import warnings

warnings.filterwarnings('ignore')

app = Flask(__name__)

# Global variables for model and data
model = None
scaler = None
processed_data = None
model_metrics = None

def load_resources():
    """Load model, scaler, and data."""
    global model, scaler, processed_data, model_metrics
    
    try:
        # Load model
        model = joblib.load("models/erosion_model.pkl")
        scaler = joblib.load("models/erosion_model_scaler.pkl")
        
        # Load processed data
        processed_data = pd.read_csv("outputs/processed_data.csv")
        
        # Load metrics
        with open("outputs/model_metrics.json", 'r') as f:
            model_metrics = json.load(f)
        
        print("✓ All resources loaded successfully")
    except Exception as e:
        print(f"✗ Error loading resources: {e}")
        print("Please run preprocessing and training first:")
        print("  python preprocessing.py")
        print("  python train_model.py")


def create_interactive_plots():
    """Create Plotly visualizations."""
    plots = {}
    
    try:
        # 1. Erosion Risk Distribution
        fig1 = go.Figure()
        fig1.add_trace(go.Histogram(
            x=processed_data['erosion_risk_score'],
            nbinsx=30,
            marker_color='rgba(255, 127, 14, 0.7)',
            name='Risk Score'
        ))
        fig1.update_layout(
            title='Distribution of Erosion Risk Scores',
            xaxis_title='Risk Score',
            yaxis_title='Frequency',
            hovermode='x unified',
            template='plotly_white',
            height=400
        )
        plots['risk_distribution'] = fig1.to_html(full_html=False, include_plotlyjs=False)
        
        # 2. Wind Speed vs Risk Score
        fig2 = px.scatter(processed_data, x='WIND_KTS', y='erosion_risk_score',
                         color='intensity', size='PRESSURE',
                         hover_data={'NAME': True, 'YEAR': True},
                         title='Wind Speed vs Erosion Risk Score',
                         labels={'WIND_KTS': 'Wind Speed (kts)', 'erosion_risk_score': 'Risk Score'},
                         template='plotly_white')
        fig2.update_layout(height=400, hovermode='closest')
        plots['wind_vs_risk'] = fig2.to_html(full_html=False, include_plotlyjs=False)
        
        # 3. Geographic Distribution (LAT/LONG scatter)
        fig3 = px.scatter(processed_data, x='LONG', y='LAT',
                         color='erosion_risk_score', size='WIND_KTS',
                         title='Geographic Distribution of Storms',
                         labels={'LAT': 'Latitude', 'LONG': 'Longitude'},
                         color_continuous_scale='YlOrRd',
                         template='plotly_white')
        fig3.update_layout(height=400)
        plots['geographic'] = fig3.to_html(full_html=False, include_plotlyjs=False)
        
        # 4. Storm Intensity Distribution
        intensity_map = {0: 'Low', 1: 'TD', 2: 'TS', 3: 'H1', 4: 'H2', 5: 'H3', 6: 'H4', 7: 'H5'}
        intensity_counts = processed_data['intensity'].value_counts().sort_index()
        
        fig4 = go.Figure()
        fig4.add_trace(go.Bar(
            x=[intensity_map.get(i, str(i)) for i in intensity_counts.index],
            y=intensity_counts.values,
            marker_color='rgba(31, 119, 180, 0.7)',
            name='Count'
        ))
        fig4.update_layout(
            title='Storm Intensity Distribution',
            xaxis_title='Storm Category',
            yaxis_title='Count',
            template='plotly_white',
            height=400
        )
        plots['intensity_distribution'] = fig4.to_html(full_html=False, include_plotlyjs=False)
        
        # 5. Temporal Trend
        yearly_avg_risk = processed_data.groupby('year')['erosion_risk_score'].mean()
        fig5 = go.Figure()
        fig5.add_trace(go.Scatter(
            x=yearly_avg_risk.index,
            y=yearly_avg_risk.values,
            mode='lines+markers',
            name='Avg Risk Score',
            line=dict(color='rgba(214, 39, 40, 0.8)', width=2)
        ))
        fig5.update_layout(
            title='Average Erosion Risk Score Over Time',
            xaxis_title='Year',
            yaxis_title='Average Risk Score',
            template='plotly_white',
            height=400,
            hovermode='x unified'
        )
        plots['temporal_trend'] = fig5.to_html(full_html=False, include_plotlyjs=False)
        
        # 6. Feature Importance
        feature_imp = model_metrics.get('feature_importance', [])
        if feature_imp:
            feat_df = pd.DataFrame(feature_imp[:10])  # Top 10
            fig6 = px.bar(feat_df, x='importance', y='feature', orientation='h',
                         title='Top 10 Feature Importance',
                         labels={'importance': 'Importance Score'},
                         template='plotly_white')
            fig6.update_layout(height=400)
            plots['feature_importance'] = fig6.to_html(full_html=False, include_plotlyjs=False)
        
    except Exception as e:
        print(f"Error creating plots: {e}")
    
    return plots


@app.route('/')
def index():
    """Home page with dashboard overview."""
    try:
        stats = {
            'total_records': len(processed_data),
            'avg_risk_score': float(processed_data['erosion_risk_score'].mean()),
            'max_risk_score': float(processed_data['erosion_risk_score'].max()),
            'avg_wind_speed': float(processed_data['WIND_KTS'].mean()),
            'high_risk_count': int((processed_data['erosion_risk_score'] > 50).sum())
        }
        
        metrics_data = {
            'RMSE': model_metrics['metrics'].get('RMSE', 0),
            'MAE': model_metrics['metrics'].get('MAE', 0),
            'R2_Score': model_metrics['metrics'].get('R2_Score', 0)
        }
        
        plots = create_interactive_plots()
        
        return render_template('dashboard.html', 
                             stats=stats, 
                             metrics=metrics_data,
                             plots=plots)
    
    except Exception as e:
        return render_template('error.html', error=str(e)), 500


@app.route('/api/predict', methods=['POST'])
def predict():
    """API endpoint for erosion risk prediction."""
    try:
        data = request.json
        
        # Prepare input features
        features = np.array([[
            float(data.get('wind_kts', 0)),
            float(data.get('pressure', 1013)),
            float(data.get('latitude', 20)),
            float(data.get('longitude', -120)),
            int(data.get('intensity', 1)),
            float(data.get('wind_pressure_ratio', 0)),
            int(data.get('basin', 1)),
            int(data.get('month', 8)),
            int(data.get('year', 2024)),
            abs(float(data.get('latitude', 20))),
            abs(float(data.get('longitude', -120)))
        ]])
        
        # Scale features
        features_scaled = scaler.transform(features)
        
        # Make prediction
        prediction = float(model.predict(features_scaled)[0])
        prediction = max(0, min(prediction, 100))  # Clamp to 0-100
        
        # Risk classification
        if prediction < 30:
            risk_level = 'Low'
            color = 'green'
        elif prediction < 60:
            risk_level = 'Medium'
            color = 'orange'
        else:
            risk_level = 'High'
            color = 'red'
        
        return jsonify({
            'success': True,
            'prediction': prediction,
            'risk_level': risk_level,
            'color': color
        })
    
    except Exception as e:
        return jsonify({
            'success': False,
            'error': str(e)
        }), 400


@app.route('/api/data-summary', methods=['GET'])
def data_summary():
    """API endpoint for data summary statistics."""
    try:
        summary = {
            'total_storms': int(len(processed_data)),
            'date_range': f"{int(processed_data['YEAR'].min())} - {int(processed_data['YEAR'].max())}",
            'avg_erosion_risk': float(processed_data['erosion_risk_score'].mean()),
            'high_risk_storms': int((processed_data['erosion_risk_score'] > 60).sum()),
            'avg_wind_kts': float(processed_data['WIND_KTS'].mean()),
            'basin_distribution': processed_data['BASIN'].value_counts().to_dict()
        }
        
        return jsonify({
            'success': True,
            'data': summary
        })
    
    except Exception as e:
        return jsonify({
            'success': False,
            'error': str(e)
        }), 400


@app.route('/api/model-details', methods=['GET'])
def model_details():
    """API endpoint for model details."""
    try:
        return jsonify({
            'success': True,
            'metrics': model_metrics.get('metrics', {}),
            'feature_importance': model_metrics.get('feature_importance', [])[:10]
        })
    
    except Exception as e:
        return jsonify({
            'success': False,
            'error': str(e)
        }), 400


@app.route('/about')
def about():
    """About page with project information."""
    return render_template('about.html')


@app.errorhandler(404)
def page_not_found(e):
    """Handle 404 errors."""
    return render_template('error.html', error='Page not found'), 404


@app.errorhandler(500)
def internal_error(e):
    """Handle 500 errors."""
    return render_template('error.html', error='Internal server error'), 500


if __name__ == '__main__':
    load_resources()
    app.run(debug=True, host='0.0.0.0', port=5000)
