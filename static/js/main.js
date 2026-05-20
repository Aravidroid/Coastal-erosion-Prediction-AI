// Utility Functions
console.log('Dashboard loaded successfully');

// Smooth scroll for navigation links
document.querySelectorAll('a[href^="#"]').forEach(anchor => {
    anchor.addEventListener('click', function (e) {
        e.preventDefault();
        const target = document.querySelector(this.getAttribute('href'));
        if (target) {
            target.scrollIntoView({
                behavior: 'smooth',
                block: 'start'
            });
        }
    });
});

// API Helper Functions
async function makeApiCall(endpoint, method = 'GET', data = null) {
    try {
        const options = {
            method: method,
            headers: {
                'Content-Type': 'application/json'
            }
        };

        if (data && method !== 'GET') {
            options.body = JSON.stringify(data);
        }

        const response = await fetch(endpoint, options);
        
        if (!response.ok) {
            throw new Error(`API Error: ${response.status}`);
        }

        return await response.json();
    } catch (error) {
        console.error('API call failed:', error);
        return null;
    }
}

// Load model details on page load
document.addEventListener('DOMContentLoaded', async () => {
    console.log('Initializing dashboard...');
    
    // Load data summary
    const summary = await makeApiCall('/api/data-summary');
    if (summary && summary.success) {
        console.log('Data summary loaded:', summary.data);
    }

    // Load model details
    const modelDetails = await makeApiCall('/api/model-details');
    if (modelDetails && modelDetails.success) {
        console.log('Model details loaded:', modelDetails);
    }
});

// Form validation
function validatePredictionForm(formData) {
    const errors = [];

    if (!formData.wind_kts || formData.wind_kts < 0 || formData.wind_kts > 200) {
        errors.push('Wind speed must be between 0 and 200 knots');
    }

    if (!formData.pressure || formData.pressure < 850 || formData.pressure > 1050) {
        errors.push('Pressure must be between 850 and 1050 mb');
    }

    if (!formData.latitude || formData.latitude < -60 || formData.latitude > 60) {
        errors.push('Latitude must be between -60 and 60');
    }

    if (!formData.longitude || formData.longitude < -180 || formData.longitude > 180) {
        errors.push('Longitude must be between -180 and 180');
    }

    return errors;
}

// Format numbers for display
function formatNumber(num, decimals = 2) {
    return Number(num).toFixed(decimals);
}

// Color utility based on risk level
function getRiskColor(riskScore) {
    if (riskScore < 30) return '#28a745'; // Green
    if (riskScore < 60) return '#ffc107'; // Orange
    return '#dc3545'; // Red
}

// Export functions for global use
window.dashboardUtils = {
    makeApiCall,
    validatePredictionForm,
    formatNumber,
    getRiskColor
};
