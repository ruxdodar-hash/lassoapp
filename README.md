# Lasso Path Explorer 📊

A professional Streamlit application for interactive visualization and exploration of Lasso Regression.

## Features

- **Interactive Lasso Path Visualization**: See how coefficients change as regularization strength (alpha) increases
- **Cross-Validation Optimizer**: Automatically find the optimal alpha using LassoCV
- **Real-time Predictions**: Interactive interface to make predictions with your trained model
- **Model Comparison**: Compare Lasso, Ridge, and OLS regression side-by-side
- **Multiple Datasets**: Built-in datasets (California Housing, Diabetes) or upload your own CSV

## Installation

1. Clone this repository:
```bash
git clone https://github.com/ruxdodar-hash/lassoapp.git
cd lassoapp
```

2. Install dependencies:
```bash
pip install -r requirements.txt
```

## Usage

Run the Streamlit app:
```bash
streamlit run app.py
```

The app will open in your browser at `http://localhost:8501`

## Requirements

- Python 3.8+
- streamlit >= 1.28.0
- pandas >= 2.0.0
- numpy >= 1.24.0
- plotly >= 5.17.0
- scikit-learn >= 1.3.0

## Features in Detail

### 1. Data Section
- Upload your own CSV files
- Use built-in sample datasets
- Preview data and select features/target variables

### 2. Lasso Regularization Path
- Interactive plot showing coefficient paths
- Real-time alpha slider
- Visual indication of feature elimination

### 3. Cross-Validation
- Automatic optimal alpha selection
- CV score visualization with error bands
- Performance metrics display

### 4. Prediction Interface
- Interactive sliders for each feature
- Real-time predictions
- Confidence intervals

### 5. Model Comparison
- Side-by-side comparison of Lasso, Ridge, and OLS
- Metrics: R², RMSE, MAE, Sparsity

## About Lasso Regression

Lasso (Least Absolute Shrinkage and Selection Operator) is a linear regression technique that performs both variable selection and regularization. It's particularly useful when you have many features and want automatic feature selection.

## License

This project is open source and available for educational purposes.

## Author

Created as a portfolio project for demonstrating machine learning visualization skills.

