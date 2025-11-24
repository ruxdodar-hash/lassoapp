"""
Lasso Path Explorer - Interactive Lasso Regression Visualization Tool
A professional Streamlit app for understanding and visualizing Lasso Regression
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from sklearn.linear_model import Lasso, LassoCV, Ridge, LinearRegression
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
from sklearn.datasets import fetch_california_housing, load_diabetes
import warnings
warnings.filterwarnings('ignore')

# Page configuration
st.set_page_config(
    page_title="Lasso Path Explorer",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for professional styling
st.markdown("""
    <style>
    .main-header {
        font-size: 2.5rem;
        font-weight: 700;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 0.5rem;
    }
    .sub-header {
        font-size: 1.2rem;
        color: #666;
        text-align: center;
        margin-bottom: 2rem;
    }
    .metric-card {
        background-color: #f0f2f6;
        padding: 1rem;
        border-radius: 0.5rem;
        border-left: 4px solid #1f77b4;
    }
    .info-box {
        background-color: #e3f2fd;
        padding: 1rem;
        border-radius: 0.5rem;
        border-left: 4px solid #2196f3;
        margin: 1rem 0;
    }
    </style>
""", unsafe_allow_html=True)

# Title and description
st.markdown('<h1 class="main-header">📊 Lasso Path Explorer</h1>', unsafe_allow_html=True)
st.markdown('<p class="sub-header">Interactive visualization tool for understanding Lasso Regression and regularization paths</p>', unsafe_allow_html=True)

# Sidebar for main controls
with st.sidebar:
    st.header("⚙️ Controls")
    
    # Dataset selection
    st.subheader("📁 Dataset")
    dataset_option = st.radio(
        "Choose dataset:",
        ["Upload CSV", "California Housing", "Diabetes"],
        index=1
    )
    
    # Alpha range controls
    st.subheader("🔧 Alpha Range")
    alpha_min = st.slider("Min Alpha (log scale)", -4.0, 2.0, -2.0, 0.1)
    alpha_max = st.slider("Max Alpha (log scale)", -2.0, 4.0, 2.0, 0.1)
    n_alphas = st.slider("Number of Alpha Values", 50, 200, 100, 10)
    
    # CV folds
    cv_folds = st.slider("Cross-Validation Folds", 3, 10, 5)
    
    # Test size
    test_size = st.slider("Test Set Size (%)", 10, 40, 20, 5) / 100

# Initialize session state
if 'data' not in st.session_state:
    st.session_state.data = None
if 'target' not in st.session_state:
    st.session_state.target = None
if 'features' not in st.session_state:
    st.session_state.features = None
if 'X_train' not in st.session_state:
    st.session_state.X_train = None
if 'X_test' not in st.session_state:
    st.session_state.X_test = None
if 'y_train' not in st.session_state:
    st.session_state.y_train = None
if 'y_test' not in st.session_state:
    st.session_state.y_test = None
if 'scaler' not in st.session_state:
    st.session_state.scaler = None
if 'optimal_alpha' not in st.session_state:
    st.session_state.optimal_alpha = None

@st.cache_data
def load_builtin_dataset(dataset_name):
    """Load built-in datasets"""
    if dataset_name == "California Housing":
        data = fetch_california_housing()
        df = pd.DataFrame(data.data, columns=data.feature_names)
        df['target'] = data.target
        return df, "target"
    elif dataset_name == "Diabetes":
        data = load_diabetes()
        df = pd.DataFrame(data.data, columns=data.feature_names)
        df['target'] = data.target
        return df, "target"
    return None, None

def load_data():
    """Load data based on user selection"""
    if dataset_option == "Upload CSV":
        uploaded_file = st.file_uploader("Upload CSV file", type=['csv'])
        if uploaded_file is not None:
            try:
                df = pd.read_csv(uploaded_file)
                return df, None
            except Exception as e:
                st.error(f"Error loading file: {str(e)}")
                return None, None
        return None, None
    else:
        df, default_target = load_builtin_dataset(dataset_option)
        return df, default_target

# Load data
df, default_target = load_data()

if df is not None:
    st.session_state.data = df
    
    # DATA SECTION
    st.header("📊 Data Overview")
    
    col1, col2 = st.columns([2, 1])
    
    with col1:
        st.subheader("Data Preview")
        st.dataframe(df.head(10), use_container_width=True)
    
    with col2:
        st.subheader("Data Statistics")
        st.write(f"**Shape:** {df.shape[0]} rows × {df.shape[1]} columns")
        st.write(f"**Missing Values:** {df.isnull().sum().sum()}")
        
        if df.isnull().sum().sum() > 0:
            st.warning("⚠️ Dataset contains missing values. Please handle them before proceeding.")
    
    # Feature and target selection
    st.subheader("🎯 Select Target and Features")
    
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    
    if len(numeric_cols) > 0:
        col1, col2 = st.columns(2)
        
        with col1:
            target_col = st.selectbox(
                "Select Target Variable:",
                numeric_cols,
                index=numeric_cols.index(default_target) if default_target and default_target in numeric_cols else 0
            )
        
        with col2:
            feature_cols = st.multiselect(
                "Select Features (leave empty to use all numeric columns):",
                [col for col in numeric_cols if col != target_col],
                default=[col for col in numeric_cols if col != target_col][:min(10, len(numeric_cols)-1)]
            )
        
        if target_col and len(feature_cols) > 0:
            # Prepare data
            X = df[feature_cols].copy()
            y = df[target_col].copy()
            
            # Handle missing values
            if X.isnull().sum().sum() > 0 or y.isnull().sum() > 0:
                X = X.fillna(X.mean())
                y = y.fillna(y.mean())
                st.info("ℹ️ Missing values filled with column means")
            
            # Split data
            X_train, X_test, y_train, y_test = train_test_split(
                X, y, test_size=test_size, random_state=42
            )
            
            # Scale features
            scaler = StandardScaler()
            X_train_scaled = scaler.fit_transform(X_train)
            X_test_scaled = scaler.transform(X_test)
            
            st.session_state.X_train = X_train_scaled
            st.session_state.X_test = X_test_scaled
            st.session_state.y_train = y_train.values
            st.session_state.y_test = y_test.values
            st.session_state.scaler = scaler
            st.session_state.features = feature_cols
            st.session_state.target = target_col
            
            st.success(f"✅ Data prepared: {len(feature_cols)} features, {len(X_train)} training samples, {len(X_test)} test samples")
            
            # LASSO PATH VISUALIZATION
            st.header("📈 Lasso Regularization Path")
            
            st.markdown("""
            <div class="info-box">
            <strong>What is a Regularization Path?</strong><br>
            The regularization path shows how each coefficient changes as the regularization strength (alpha) increases. 
            As alpha increases, coefficients shrink toward zero, and some become exactly zero (feature elimination).
            This is the key advantage of Lasso over Ridge regression - automatic feature selection!
            </div>
            """, unsafe_allow_html=True)
            
            # Generate alpha values
            alphas = np.logspace(alpha_min, alpha_max, n_alphas)
            
            # Compute regularization path
            @st.cache_data
            def compute_lasso_path(X_train, y_train, alphas):
                """Compute Lasso path for all alphas"""
                coefs = []
                for alpha in alphas:
                    lasso = Lasso(alpha=alpha, max_iter=2000)
                    lasso.fit(X_train, y_train)
                    coefs.append(lasso.coef_)
                return np.array(coefs)
            
            coefs_path = compute_lasso_path(st.session_state.X_train, st.session_state.y_train, alphas)
            
            # Create interactive plot
            fig = go.Figure()
            
            colors = px.colors.qualitative.Set3
            for i, feature in enumerate(st.session_state.features):
                fig.add_trace(go.Scatter(
                    x=np.log10(alphas),
                    y=coefs_path[:, i],
                    mode='lines',
                    name=feature,
                    line=dict(color=colors[i % len(colors)], width=2),
                    hovertemplate=f'<b>{feature}</b><br>' +
                                  'Log(Alpha): %{x:.2f}<br>' +
                                  'Coefficient: %{y:.4f}<extra></extra>'
                ))
            
            # Add vertical line for current alpha
            current_alpha_idx = len(alphas) // 2
            current_alpha = alphas[current_alpha_idx]
            
            # Alpha slider
            alpha_slider = st.slider(
                "Select Alpha (Regularization Strength):",
                min_value=float(np.log10(alphas[0])),
                max_value=float(np.log10(alphas[-1])),
                value=float(np.log10(current_alpha)),
                step=(np.log10(alphas[-1]) - np.log10(alphas[0])) / 100,
                format="%.3f"
            )
            
            selected_alpha = 10 ** alpha_slider
            selected_alpha_idx = np.argmin(np.abs(alphas - selected_alpha))
            
            # Add vertical line for selected alpha
            fig.add_vline(
                x=alpha_slider,
                line_dash="dash",
                line_color="red",
                line_width=2,
                annotation_text=f"α = {selected_alpha:.4f}",
                annotation_position="top"
            )
            
            fig.update_layout(
                title="Lasso Regularization Path: Coefficient Values vs Log(Alpha)",
                xaxis_title="Log₁₀(Alpha)",
                yaxis_title="Coefficient Value",
                hovermode='closest',
                height=600,
                template="plotly_white",
                legend=dict(orientation="v", yanchor="top", y=1, xanchor="left", x=1.02)
            )
            
            st.plotly_chart(fig, use_container_width=True)
            
            # Show coefficients at selected alpha
            st.subheader(f"📋 Coefficients at Alpha = {selected_alpha:.4f}")
            
            lasso_selected = Lasso(alpha=selected_alpha, max_iter=2000)
            lasso_selected.fit(st.session_state.X_train, st.session_state.y_train)
            
            coef_df = pd.DataFrame({
                'Feature': st.session_state.features,
                'Coefficient': lasso_selected.coef_,
                'Status': ['Eliminated' if abs(c) < 1e-6 else 'Active' for c in lasso_selected.coef_]
            })
            coef_df = coef_df.sort_values('Coefficient', key=abs, ascending=False)
            
            col1, col2 = st.columns([2, 1])
            
            with col1:
                st.dataframe(coef_df, use_container_width=True, hide_index=True)
            
            with col2:
                n_active = (np.abs(lasso_selected.coef_) > 1e-6).sum()
                n_eliminated = len(st.session_state.features) - n_active
                st.metric("Active Features", n_active)
                st.metric("Eliminated Features", n_eliminated)
                st.metric("Sparsity", f"{(n_eliminated/len(st.session_state.features)*100):.1f}%")
            
            # CROSS-VALIDATION OPTIMIZER
            st.header("🎯 Cross-Validation Optimizer")
            
            st.markdown("""
            <div class="info-box">
            <strong>Understanding Cross-Validation:</strong><br>
            LassoCV performs cross-validation to find the optimal alpha value. The plot shows the mean squared error 
            (MSE) across different alpha values. The optimal alpha minimizes the CV error, balancing model complexity 
            and predictive performance.
            </div>
            """, unsafe_allow_html=True)
            
            # Run LassoCV
            with st.spinner("Running cross-validation..."):
                lassocv = LassoCV(
                    alphas=alphas,
                    cv=cv_folds,
                    max_iter=2000,
                    random_state=42
                )
                lassocv.fit(st.session_state.X_train, st.session_state.y_train)
                
                st.session_state.optimal_alpha = lassocv.alpha_
            
            # Plot CV scores
            fig_cv = go.Figure()
            
            fig_cv.add_trace(go.Scatter(
                x=np.log10(lassocv.alphas_),
                y=lassocv.mse_path_.mean(axis=1),
                mode='lines',
                name='Mean CV MSE',
                line=dict(color='blue', width=2),
                fill='tonexty',
                fillcolor='rgba(0,100,200,0.1)'
            ))
            
            # Add standard deviation
            std_mse = lassocv.mse_path_.std(axis=1)
            fig_cv.add_trace(go.Scatter(
                x=np.log10(lassocv.alphas_),
                y=lassocv.mse_path_.mean(axis=1) + std_mse,
                mode='lines',
                name='Mean + 1 Std',
                line=dict(color='blue', width=1, dash='dash'),
                showlegend=False
            ))
            fig_cv.add_trace(go.Scatter(
                x=np.log10(lassocv.alphas_),
                y=lassocv.mse_path_.mean(axis=1) - std_mse,
                mode='lines',
                name='Mean - 1 Std',
                line=dict(color='blue', width=1, dash='dash'),
                fill='tonexty',
                fillcolor='rgba(0,100,200,0.1)',
                showlegend=False
            ))
            
            # Mark optimal alpha
            fig_cv.add_vline(
                x=np.log10(lassocv.alpha_),
                line_dash="dash",
                line_color="red",
                line_width=3,
                annotation_text=f"Optimal α = {lassocv.alpha_:.4f}",
                annotation_position="top"
            )
            
            fig_cv.update_layout(
                title="Cross-Validation Score vs Alpha",
                xaxis_title="Log₁₀(Alpha)",
                yaxis_title="Mean Squared Error (MSE)",
                hovermode='closest',
                height=500,
                template="plotly_white"
            )
            
            st.plotly_chart(fig_cv, use_container_width=True)
            
            # Train model with optimal alpha
            lasso_optimal = Lasso(alpha=st.session_state.optimal_alpha, max_iter=2000)
            lasso_optimal.fit(st.session_state.X_train, st.session_state.y_train)
            
            # Performance metrics
            y_train_pred = lasso_optimal.predict(st.session_state.X_train)
            y_test_pred = lasso_optimal.predict(st.session_state.X_test)
            
            train_r2 = r2_score(st.session_state.y_train, y_train_pred)
            test_r2 = r2_score(st.session_state.y_test, y_test_pred)
            train_rmse = np.sqrt(mean_squared_error(st.session_state.y_train, y_train_pred))
            test_rmse = np.sqrt(mean_squared_error(st.session_state.y_test, y_test_pred))
            train_mae = mean_absolute_error(st.session_state.y_train, y_train_pred)
            test_mae = mean_absolute_error(st.session_state.y_test, y_test_pred)
            
            col1, col2, col3, col4 = st.columns(4)
            
            with col1:
                st.metric("Train R²", f"{train_r2:.4f}")
            with col2:
                st.metric("Test R²", f"{test_r2:.4f}")
            with col3:
                st.metric("Train RMSE", f"{train_rmse:.4f}")
            with col4:
                st.metric("Test RMSE", f"{test_rmse:.4f}")
            
            # PREDICTION INTERFACE
            st.header("🔮 Prediction Interface")
            
            st.markdown("""
            <div class="info-box">
            <strong>Interactive Predictions:</strong><br>
            Adjust the feature values below to see real-time predictions from the optimal Lasso model. 
            The model uses the features that weren't eliminated by regularization.
            </div>
            """, unsafe_allow_html=True)
            
            # Create input sliders for each feature
            feature_inputs = {}
            
            # Get feature ranges for sliders
            feature_ranges = {}
            for i, feature in enumerate(st.session_state.features):
                if np.abs(lasso_optimal.coef_[i]) > 1e-6:  # Only show active features
                    col_min = st.session_state.data[feature].min()
                    col_max = st.session_state.data[feature].max()
                    col_mean = st.session_state.data[feature].mean()
                    feature_ranges[feature] = (col_min, col_max, col_mean)
            
            if len(feature_ranges) > 0:
                cols = st.columns(min(3, len(feature_ranges)))
                
                for idx, (feature, (f_min, f_max, f_mean)) in enumerate(feature_ranges.items()):
                    with cols[idx % len(cols)]:
                        feature_inputs[feature] = st.slider(
                            feature,
                            float(f_min),
                            float(f_max),
                            float(f_mean),
                            step=(f_max - f_min) / 100
                        )
                
                # Make prediction
                input_array = np.array([[feature_inputs.get(f, st.session_state.data[f].mean()) 
                                        for f in st.session_state.features]])
                input_scaled = st.session_state.scaler.transform(input_array)
                prediction = lasso_optimal.predict(input_scaled)[0]
                
                # Calculate prediction interval (simplified)
                residuals = st.session_state.y_test - y_test_pred
                std_residual = np.std(residuals)
                
                col1, col2, col3 = st.columns([1, 2, 1])
                with col2:
                    st.markdown(f"""
                    <div style="text-align: center; padding: 2rem; background-color: #e3f2fd; 
                                border-radius: 0.5rem; border: 2px solid #2196f3;">
                        <h2 style="color: #1976d2; margin-bottom: 0.5rem;">Predicted Value</h2>
                        <h1 style="color: #0d47a1; font-size: 3rem; margin: 0;">{prediction:.4f}</h1>
                        <p style="color: #666; margin-top: 0.5rem;">
                            95% Confidence Interval: [{prediction - 1.96*std_residual:.4f}, 
                            {prediction + 1.96*std_residual:.4f}]
                        </p>
                    </div>
                    """, unsafe_allow_html=True)
            else:
                st.warning("⚠️ All features were eliminated by Lasso. Try reducing alpha.")
            
            # MODEL COMPARISON
            st.header("⚖️ Model Comparison")
            
            st.markdown("""
            <div class="info-box">
            <strong>Comparing Regularization Methods:</strong><br>
            This table compares Lasso, Ridge, and Ordinary Least Squares (OLS) regression. 
            Notice how Lasso achieves similar or better performance with fewer features (sparsity), 
            making it ideal for feature selection and interpretability.
            </div>
            """, unsafe_allow_html=True)
            
            # Train all models
            with st.spinner("Training models for comparison..."):
                # Lasso (optimal)
                lasso_comp = Lasso(alpha=st.session_state.optimal_alpha, max_iter=2000)
                lasso_comp.fit(st.session_state.X_train, st.session_state.y_train)
                lasso_pred = lasso_comp.predict(st.session_state.X_test)
                
                # Ridge (find optimal alpha)
                from sklearn.linear_model import RidgeCV
                ridgecv = RidgeCV(alphas=alphas, cv=cv_folds)
                ridgecv.fit(st.session_state.X_train, st.session_state.y_train)
                ridge_comp = Ridge(alpha=ridgecv.alpha_, max_iter=2000)
                ridge_comp.fit(st.session_state.X_train, st.session_state.y_train)
                ridge_pred = ridge_comp.predict(st.session_state.X_test)
                
                # OLS
                ols_comp = LinearRegression()
                ols_comp.fit(st.session_state.X_train, st.session_state.y_train)
                ols_pred = ols_comp.predict(st.session_state.X_test)
            
            # Calculate metrics
            models = {
                'Lasso': (lasso_comp, lasso_pred),
                'Ridge': (ridge_comp, ridge_pred),
                'OLS': (ols_comp, ols_pred)
            }
            
            comparison_data = []
            for name, (model, pred) in models.items():
                r2 = r2_score(st.session_state.y_test, pred)
                rmse = np.sqrt(mean_squared_error(st.session_state.y_test, pred))
                mae = mean_absolute_error(st.session_state.y_test, pred)
                
                if hasattr(model, 'coef_'):
                    n_nonzero = (np.abs(model.coef_) > 1e-6).sum()
                else:
                    n_nonzero = len(st.session_state.features)
                
                comparison_data.append({
                    'Model': name,
                    'R² Score': f"{r2:.4f}",
                    'RMSE': f"{rmse:.4f}",
                    'MAE': f"{mae:.4f}",
                    'Non-Zero Coefficients': n_nonzero,
                    'Sparsity': f"{(1 - n_nonzero/len(st.session_state.features))*100:.1f}%"
                })
            
            comparison_df = pd.DataFrame(comparison_data)
            st.dataframe(comparison_df, use_container_width=True, hide_index=True)
            
            # KEY INSIGHTS
            st.header("💡 Key Insights")
            
            n_active_lasso = (np.abs(lasso_comp.coef_) > 1e-6).sum()
            n_active_ridge = (np.abs(ridge_comp.coef_) > 1e-6).sum()
            
            insights = []
            insights.append(f"✅ **Lasso eliminated {len(st.session_state.features) - n_active_lasso} out of {len(st.session_state.features)} features**")
            insights.append(f"📊 **Optimal alpha: {st.session_state.optimal_alpha:.4f}**")
            insights.append(f"🎯 **Test R² Score: {test_r2:.4f}**")
            
            if n_active_lasso < len(st.session_state.features) * 0.5:
                insights.append("💪 **Lasso achieved high sparsity (>50%), indicating strong feature selection**")
            
            if test_r2 > 0.7:
                insights.append("🌟 **Excellent model performance (R² > 0.7)**")
            elif test_r2 > 0.5:
                insights.append("👍 **Good model performance (R² > 0.5)**")
            else:
                insights.append("⚠️ **Consider feature engineering or trying different models**")
            
            if n_active_lasso < n_active_ridge:
                insights.append(f"🔍 **Lasso is more sparse than Ridge ({n_active_lasso} vs {n_active_ridge} features)**")
            
            for insight in insights:
                st.markdown(f"- {insight}")
            
            # ABOUT SECTION
            with st.expander("ℹ️ About Lasso Regression"):
                st.markdown("""
                ### What is Lasso Regression?
                
                **Lasso (Least Absolute Shrinkage and Selection Operator)** is a linear regression technique that 
                performs both variable selection and regularization to improve prediction accuracy and interpretability.
                
                ### Key Features:
                
                1. **L1 Regularization**: Adds a penalty equal to the absolute value of coefficients
                2. **Automatic Feature Selection**: Can set coefficients to exactly zero, eliminating features
                3. **Sparsity**: Produces sparse models with fewer parameters
                4. **Interpretability**: Easier to interpret than models with many features
                
                ### When to Use Lasso:
                
                - When you have many features and suspect many are irrelevant
                - When you want automatic feature selection
                - When interpretability is important
                - When dealing with high-dimensional data
                
                ### Mathematical Formulation:
                
                Lasso minimizes: **RSS + α × Σ|βⱼ|**
                
                Where:
                - RSS = Residual Sum of Squares
                - α = Regularization parameter (alpha)
                - βⱼ = Coefficients
                
                ### Regularization Path:
                
                The regularization path shows how coefficients change as α increases. As α increases:
                - Coefficients shrink toward zero
                - Some coefficients become exactly zero (feature elimination)
                - Model becomes simpler and more interpretable
                
                ### Cross-Validation:
                
                Cross-validation helps find the optimal α that balances:
                - Model complexity (bias)
                - Prediction error (variance)
                
                The optimal α minimizes the cross-validation error.
                """)
            
else:
    st.info("👈 Please upload a CSV file or select a built-in dataset to get started!")

