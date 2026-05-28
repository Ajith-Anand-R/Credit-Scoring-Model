import os
import json
import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go
import joblib

# Set Page Config
st.set_page_config(
    page_title="CreditScout AI | Premium Credit Intelligence",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom Premium Styling (Dark Mode, Sleek Glassmorphism and Neon Accents)
st.markdown("""
<style>
    /* Google Fonts */
    @import url('https://fonts.googleapis.com/css2?family=Outfit:wght@300;400;600;700&display=swap');
    
    html, body, [class*="css"] {
        font-family: 'Outfit', sans-serif;
    }
    
    /* Global dark bg adjustments */
    .stApp {
        background: linear-gradient(135deg, #0e121e 0%, #151928 100%);
        color: #e2e8f0;
    }
    
    /* Glassmorphism Cards */
    .metric-card {
        background: rgba(255, 255, 255, 0.03);
        border: 1px solid rgba(255, 255, 255, 0.05);
        border-radius: 16px;
        padding: 24px;
        box-shadow: 0 8px 32px 0 rgba(0, 0, 0, 0.37);
        backdrop-filter: blur(8px);
        -webkit-backdrop-filter: blur(8px);
        margin-bottom: 20px;
        transition: all 0.3s ease;
    }
    
    .metric-card:hover {
        transform: translateY(-4px);
        border-color: rgba(0, 230, 118, 0.3);
        box-shadow: 0 12px 40px 0 rgba(0, 230, 118, 0.1);
    }
    
    /* Headers styling */
    h1, h2, h3 {
        color: #ffffff !important;
        font-weight: 700 !important;
    }
    
    .glow-text {
        text-shadow: 0 0 15px rgba(0, 230, 118, 0.5);
        color: #00e676;
    }
    
    .glow-text-blue {
        text-shadow: 0 0 15px rgba(0, 176, 255, 0.5);
        color: #00b0ff;
    }
    
    /* Customized Buttons */
    .stButton>button {
        background: linear-gradient(90deg, #00b0ff 0%, #00e676 100%) !important;
        color: #080c16 !important;
        font-weight: 700 !important;
        border: none !important;
        padding: 12px 28px !important;
        border-radius: 30px !important;
        font-size: 16px !important;
        box-shadow: 0 4px 15px rgba(0, 230, 118, 0.3) !important;
        transition: all 0.25s ease !important;
        width: 100%;
    }
    
    .stButton>button:hover {
        transform: scale(1.02) !important;
        box-shadow: 0 6px 20px rgba(0, 230, 118, 0.5) !important;
    }
    
    /* Metrics design overrides */
    div[data-testid="stMetricValue"] {
        font-size: 32px !important;
        font-weight: 700 !important;
        color: #ffffff !important;
    }
    
    /* Tabs customization */
    .stTabs [data-baseweb="tab-list"] {
        gap: 10px;
        background-color: rgba(255, 255, 255, 0.02);
        padding: 6px;
        border-radius: 12px;
    }
    
    .stTabs [data-baseweb="tab"] {
        border-radius: 8px;
        padding: 10px 20px;
        font-weight: 600;
        color: #a0aec0;
        transition: all 0.2s ease;
    }
    
    .stTabs [aria-selected="true"] {
        background-color: rgba(255, 255, 255, 0.08) !important;
        color: #ffffff !important;
        border-bottom: 2px solid #00e676 !important;
    }
</style>
""", unsafe_allow_html=True)

# Helper function to load resources
@st.cache_resource
def load_ml_resources():
    models = {}
    pipeline = None
    summary = {}
    
    # Path settings
    models_dir = 'models'
    
    try:
        pipeline = joblib.load(os.path.join(models_dir, 'feature_pipeline.joblib'))
        models['Random Forest'] = joblib.load(os.path.join(models_dir, 'random_forest.joblib'))
        models['Decision Tree'] = joblib.load(os.path.join(models_dir, 'decision_tree.joblib'))
        models['Logistic Regression'] = joblib.load(os.path.join(models_dir, 'logistic_regression.joblib'))
        
        with open(os.path.join(models_dir, 'model_performance_summary.json'), 'r') as f:
            summary = json.load(f)
    except Exception as e:
        st.error(f"Error loading models or pipeline: {e}. Make sure to run `src/model_training.py` first.")
        
    return models, pipeline, summary

# Helper to load data
@st.cache_data
def load_credit_data():
    try:
        return pd.read_csv('data/credit_data.csv')
    except Exception as e:
        st.error(f"Error loading dataset: {e}. Make sure to run `data/generate_data.py` first.")
        return None

# Load resources
models, pipeline, performance_summary = load_ml_resources()
df_raw = load_credit_data()

# --- HEADER SECTION ---
st.write(f"""
<div style="display: flex; align-items: center; justify-content: space-between; margin-bottom: 30px;">
    <div>
        <h1 style="margin: 0; font-size: 2.5rem; font-weight: 800;">🛡️ <span class="glow-text">CreditScout</span> AI</h1>
        <p style="margin: 5px 0 0 0; color: #a0aec0; font-size: 1.1rem;">Premium Predictive Credit Intelligence Engine</p>
    </div>
    <div style="text-align: right;">
        <span style="background: rgba(0, 230, 118, 0.1); border: 1px solid #00e676; color: #00e676; padding: 6px 14px; border-radius: 20px; font-weight: 600; font-size: 0.85rem;">
            ● ENGINE RUNNING
        </span>
    </div>
</div>
""", unsafe_allow_html=True)

# Layout with Tabs
tab1, tab2, tab3 = st.tabs([
    "🎯 Credit Risk Calculator",
    "📊 Business Data Explorer",
    "⚙️ Machine Learning Diagnostics"
])

# ==========================================
# TAB 1: CREDIT RISK CALCULATOR
# ==========================================
with tab1:
    st.write("### 🎯 Assess Individual Creditworthiness")
    st.write("Input the client's financial details below to calculate their predictive credit score, risk grade, and eligibility.")
    
    if not models or not pipeline:
        st.warning("⚠️ Machine Learning assets are not fully loaded. Please make sure the model training is complete.")
    else:
        # Create input form columns
        col_left, col_right = st.columns(2)
        
        with col_left:
            st.markdown('<div class="metric-card">', unsafe_allow_html=True)
            st.write("#### 👤 Personal & Employment Profile")
            
            c1, c2 = st.columns(2)
            with c1:
                age = st.slider("Age of Applicant", min_value=18, max_value=85, value=35)
                employment_status = st.selectbox(
                    "Employment Status", 
                    ['Salaried', 'Self-Employed', 'Unemployed', 'Retired']
                )
            with c2:
                home_ownership = st.selectbox(
                    "Home Ownership Status", 
                    ['Rent', 'Mortgage', 'Own']
                )
                credit_history = st.slider(
                    "Length of Credit History (Years)", 
                    min_value=0.5, max_value=45.0, value=12.0, step=0.5
                )
            
            st.write("#### 💰 Financial Liabilities & Assets")
            c3, c4 = st.columns(2)
            with c3:
                annual_income = st.number_input("Annual Income ($)", min_value=5000, max_value=1000000, value=65000, step=5000)
                savings_balance = st.number_input("Savings / Liquid Cash Balance ($)", min_value=0, max_value=2000000, value=12000, step=1000)
            with c4:
                total_debt = st.number_input("Total Outstanding Debt (Loans, etc.) ($)", min_value=0, max_value=3000000, value=45000, step=2500)
                
            st.markdown('</div>', unsafe_allow_html=True)
            
        with col_right:
            st.markdown('<div class="metric-card">', unsafe_allow_html=True)
            st.write("#### 💳 Credit Card Specifics")
            
            c5, c6 = st.columns(2)
            with c5:
                cc_limit = st.number_input("Aggregate Credit Card Limit ($)", min_value=500, max_value=250000, value=15000, step=1000)
            with c6:
                cc_balance = st.number_input("Current Credit Card Balance ($)", min_value=0, max_value=250000, value=3000, step=500)
                if cc_balance > cc_limit:
                    st.warning("⚠️ CC balance exceeds limit! This is a severe risk indicator.")
                    
            st.write("#### ⚠️ Delinquency & Credit History Records")
            c7, c8 = st.columns(2)
            with c7:
                missed_payments = st.selectbox(
                    "Missed Payments (Last 2 Years)", 
                    options=[0, 1, 2, 3, 4, 5, 6, 7, 8],
                    format_func=lambda x: "None" if x == 0 else f"{x} Payment(s)"
                )
            with c8:
                prev_defaults = st.selectbox(
                    "Has Previous Major Defaults / Bankruptcies?", 
                    options=[0, 1],
                    format_func=lambda x: "No Previous Defaults" if x == 0 else "Yes, Has Default History"
                )
                
            selected_model_name = st.selectbox(
                "Classification Algorithm", 
                ['Random Forest', 'Decision Tree', 'Logistic Regression']
            )
            st.markdown('</div>', unsafe_allow_html=True)
            
        # Trigger Prediction Button
        if st.button("🚀 Evaluate Creditworthiness & Calculate Score"):
            # Construct raw input DataFrame
            raw_input = pd.DataFrame([{
                'Age': age,
                'Annual_Income': annual_income,
                'Employment_Status': employment_status,
                'Home_Ownership': home_ownership,
                'Credit_History_Length_Yrs': credit_history,
                'Credit_Card_Limit': cc_limit,
                'Credit_Card_Balance': cc_balance,
                'Total_Outstanding_Debt': total_debt,
                'Savings_Balance': savings_balance,
                'Missed_Payments_2Yr': missed_payments,
                'Previous_Defaults': prev_defaults
            }])
            
            # Predict using pipeline and model
            model = models[selected_model_name]
            
            # Run transformation pipeline
            processed_input = pipeline.transform(raw_input)
            
            # Predict probability and class label
            # Target labels: 1 = Creditworthy, 0 = Non-Creditworthy (High Risk)
            prob_creditworthy = model.predict_proba(processed_input)[0, 1]
            prob_default = 1.0 - prob_creditworthy
            
            # Score scaling: 300 to 850
            credit_score = int(300 + 550 * prob_creditworthy)
            
            # Determine Risk Grade & Alert Styles
            if credit_score >= 800:
                grade, rating, color, bg_alpha = "Excellent", "VERY LOW RISK", "#00e676", "rgba(0, 230, 118, 0.1)"
            elif credit_score >= 740:
                grade, rating, color, bg_alpha = "Very Good", "LOW RISK", "#69f0ae", "rgba(105, 240, 174, 0.1)"
            elif credit_score >= 670:
                grade, rating, color, bg_alpha = "Good", "MODERATE RISK", "#ffd700", "rgba(255, 215, 0, 0.1)"
            elif credit_score >= 580:
                grade, rating, color, bg_alpha = "Fair", "ELEVATED RISK", "#ff9100", "rgba(255, 145, 0, 0.1)"
            else:
                grade, rating, color, bg_alpha = "Poor", "HIGH RISK / INELIGIBLE", "#ff1744", "rgba(255, 23, 68, 0.1)"
                
            # Score Gauge Chart using Plotly
            fig_gauge = go.Figure(go.Indicator(
                mode="gauge+number",
                value=credit_score,
                domain={'x': [0, 1], 'y': [0, 1]},
                title={'text': "<b>Engineered Credit Score</b>", 'font': {'size': 20, 'color': '#ffffff'}},
                gauge={
                    'axis': {'range': [300, 850], 'tickwidth': 1, 'tickcolor': "#ffffff"},
                    'bar': {'color': color},
                    'bgcolor': "rgba(255,255,255,0.05)",
                    'borderwidth': 1,
                    'bordercolor': "rgba(255,255,255,0.1)",
                    'steps': [
                        {'range': [300, 580], 'color': 'rgba(255, 23, 68, 0.2)'},
                        {'range': [580, 670], 'color': 'rgba(255, 145, 0, 0.2)'},
                        {'range': [670, 740], 'color': 'rgba(255, 215, 0, 0.2)'},
                        {'range': [740, 800], 'color': 'rgba(105, 240, 174, 0.2)'},
                        {'range': [800, 850], 'color': 'rgba(0, 230, 118, 0.2)'}
                    ]
                }
            ))
            
            fig_gauge.update_layout(
                paper_bgcolor='rgba(0,0,0,0)',
                plot_bgcolor='rgba(0,0,0,0)',
                font=dict(color="#ffffff"),
                height=300,
                margin=dict(l=30, r=30, t=50, b=20)
            )
            
            # --- DISPLAY RESULTS ---
            st.write("---")
            st.write("## 📝 Evaluation Decision Report")
            
            col_res_left, col_res_right = st.columns([1, 1.2])
            
            with col_res_left:
                st.plotly_chart(fig_gauge, use_container_width=True)
                
            with col_res_right:
                # Big Credit Decision Panel
                st.markdown(f"""
                <div style="background: {bg_alpha}; border: 2px solid {color}; border-radius: 16px; padding: 24px; text-align: center; margin-bottom: 20px;">
                    <h3 style="margin: 0; text-transform: uppercase; font-size: 1rem; color: #a0aec0 !important; letter-spacing: 2px;">Predictive Rating</h3>
                    <h1 style="margin: 5px 0; font-size: 3rem; color: {color} !important;">{rating}</h1>
                    <div style="display: flex; justify-content: space-around; margin-top: 15px; border-top: 1px solid rgba(255,255,255,0.08); padding-top: 15px;">
                        <div>
                            <span style="color: #a0aec0; font-size: 0.85rem;">Credit Score</span><br>
                            <span style="font-size: 1.6rem; font-weight: 700; color: #ffffff;">{credit_score}</span>
                        </div>
                        <div>
                            <span style="color: #a0aec0; font-size: 0.85rem;">Risk Grade</span><br>
                            <span style="font-size: 1.6rem; font-weight: 700; color: #ffffff;">{grade}</span>
                        </div>
                        <div>
                            <span style="color: #a0aec0; font-size: 0.85rem;">Default Prob.</span><br>
                            <span style="font-size: 1.6rem; font-weight: 700; color: #ffffff;">{prob_default * 100:.1f}%</span>
                        </div>
                    </div>
                </div>
                """, unsafe_allow_html=True)
                
                # Financial Key Ratios Cards
                dti_val = total_debt / annual_income
                cc_util_val = cc_balance / cc_limit if cc_limit > 0 else 0.0
                
                c_ratio1, c_ratio2 = st.columns(2)
                with c_ratio1:
                    dti_status = "🔴 HIGH" if dti_val > 0.45 else ("🟡 MODERATE" if dti_val > 0.25 else "🟢 HEALTHY")
                    st.metric("Debt-to-Income (DTI)", f"{dti_val * 100:.1f}%", help="Total Debt divided by Annual Income. Ideally below 35%.", delta=dti_status, delta_color="off")
                with c_ratio2:
                    util_status = "🔴 CRITICAL" if cc_util_val > 0.80 else ("🟡 WARNING" if cc_util_val > 0.30 else "🟢 EXCELLENT")
                    st.metric("Credit Utilization", f"{cc_util_val * 100:.1f}%", help="Percentage of Credit Limit actively used. Keep under 30% for high credit score.", delta=util_status, delta_color="off")
            
            # --- ACTIONABLE RECOMMENDATIONS ---
            st.write("#### 🛡️ Custom Financial Action Plan")
            recommendations = []
            
            # Debt-to-income checks
            if dti_val > 0.40:
                recommendations.append("📉 **Reduce Debt-to-Income (DTI)**: Your DTI is currently at a high level. Aggressively pay down non-mortgage loans to bring this below 35% to increase lending capacity.")
            elif dti_val < 0.15:
                recommendations.append("✅ **Healthy Debt Ratios**: DTI ratio is exceptional, indicating substantial headroom for credit extensions.")
                
            # Credit utilization checks
            if cc_util_val > 0.30:
                recommendations.append(f"💳 **Optimize Credit Card Utilization**: Current utilization is **{cc_util_val*100:.1f}%**. Keeping credit card balances below **30%** (preferably under **10%**) of limit is the fastest way to increase credit score.")
            else:
                recommendations.append("✅ **Ideal Credit Utilization**: Credit card utilization is perfectly optimized, validating strong month-over-month financial self-discipline.")
                
            # Delinquency records
            if missed_payments > 0:
                recommendations.append(f"⚠️ **Address Delinquencies**: You have logged **{missed_payments} missed payment(s)** in the past 2 years. Setting up automatic minimum payments will protect your credit report from negative marks.")
                
            if prev_defaults > 0:
                recommendations.append("❌ **Previous Defaults Flagged**: A recorded default/bankruptcy severely impacts risk profile. Restoring credit requires maintaining clean, active credit lines (like secured cards) with zero delinquencies for 24+ months.")
                
            # Liquid Assets check
            savings_ratio = savings_balance / annual_income
            if savings_ratio < 0.10:
                recommendations.append("🏦 **Emergency Reserve Deficit**: Current liquid savings are low relative to income. Building a reserves runway of at least 3 to 6 months of living expenses acts as a vital risk-mitigation anchor.")
                
            for rec in recommendations:
                st.info(rec)

# ==========================================
# TAB 2: BUSINESS DATA EXPLORER
# ==========================================
with tab2:
    st.write("### 📊 Dataset Exploration & Relationship Analysis")
    st.write("Investigate raw distributions, key variables, and statistical correlations driving credit risk models.")
    
    if df_raw is None:
        st.info("Please load or generate the dataset first.")
    else:
        # Mini overview
        col_st1, col_st2, col_st3, col_st4 = st.columns(4)
        col_st1.metric("Total Client Profiles", f"{len(df_raw):,}")
        col_st2.metric("Median Income", f"${df_raw['Annual_Income'].median():,.0f}")
        col_st3.metric("Overall Default Rate", f"{(1.0 - df_raw['Creditworthy'].mean()) * 100:.1f}%")
        col_st4.metric("Avg Credit History Length", f"{df_raw['Credit_History_Length_Yrs'].mean():.1f} Yrs")
        
        st.write("---")
        
        c_plots1, c_plots2 = st.columns(2)
        
        with c_plots1:
            st.write("#### Income Distribution by Creditworthiness")
            fig_income_dist = px.histogram(
                df_raw, 
                x="Annual_Income", 
                color="Creditworthy",
                color_discrete_map={1: '#00e676', 0: '#ff1744'},
                barmode="overlay",
                nbins=50,
                log_y=False,
                labels={'Creditworthy': 'Creditworthy (1=Yes, 0=No)'}
            )
            fig_income_dist.update_layout(
                paper_bgcolor='rgba(0,0,0,0)',
                plot_bgcolor='rgba(0,0,0,0)',
                font=dict(color="#ffffff"),
                xaxis_title="Annual Income ($)",
                yaxis_title="Count",
                legend=dict(x=0.7, y=0.9, bgcolor='rgba(0,0,0,0.5)')
            )
            st.plotly_chart(fig_income_dist, use_container_width=True)
            
        with c_plots2:
            st.write("#### Missed Payments vs. Savings Balance")
            # Sample data for clear scatter visualization
            df_sample = df_raw.sample(n=min(len(df_raw), 1500), random_state=42)
            fig_scatter = px.scatter(
                df_sample, 
                x="Savings_Balance", 
                y="Missed_Payments_2Yr",
                color="Creditworthy",
                color_discrete_map={1: '#00e676', 0: '#ff1744'},
                opacity=0.6,
                labels={'Creditworthy': 'Creditworthy'},
                size="Age",
                size_max=10
            )
            fig_scatter.update_layout(
                paper_bgcolor='rgba(0,0,0,0)',
                plot_bgcolor='rgba(0,0,0,0)',
                font=dict(color="#ffffff"),
                xaxis_title="Savings Account Balance ($)",
                yaxis_title="Missed Payments (Last 2 Yrs)",
                legend=dict(x=0.8, y=0.9, bgcolor='rgba(0,0,0,0.5)')
            )
            st.plotly_chart(fig_scatter, use_container_width=True)
            
        st.write("---")
        
        c_plots3, c_plots4 = st.columns([1, 1.3])
        
        with c_plots3:
            st.write("#### Categorical Risk Ratios")
            cat_feat = st.selectbox("Explore Categorical Profiles", ['Employment_Status', 'Home_Ownership'])
            
            df_cat = df_raw.groupby(cat_feat)['Creditworthy'].mean().reset_index()
            df_cat['Creditworthiness Ratio'] = df_cat['Creditworthy'] * 100
            
            fig_bar = px.bar(
                df_cat, 
                x=cat_feat, 
                y='Creditworthiness Ratio', 
                color='Creditworthiness Ratio',
                color_continuous_scale='Mint',
                text_auto='.1f'
            )
            fig_bar.update_layout(
                paper_bgcolor='rgba(0,0,0,0)',
                plot_bgcolor='rgba(0,0,0,0)',
                font=dict(color="#ffffff"),
                coloraxis_showscale=False,
                yaxis_title="Creditworthy Ratio (%)",
                xaxis_title=""
            )
            st.plotly_chart(fig_bar, use_container_width=True)
            
        with c_plots4:
            st.write("#### Numerical Features Correlation Heatmap")
            corr_cols = [
                'Age', 'Annual_Income', 'Credit_History_Length_Yrs',
                'Credit_Card_Limit', 'Credit_Card_Balance', 
                'Total_Outstanding_Debt', 'Savings_Balance', 
                'Missed_Payments_2Yr', 'Previous_Defaults', 'Creditworthy'
            ]
            corr = df_raw[corr_cols].corr()
            
            fig_heat = px.imshow(
                corr, 
                text_auto='.2f', 
                aspect="auto",
                color_continuous_scale='Viridis',
                labels=dict(x="Feature", y="Feature", color="Correlation")
            )
            fig_heat.update_layout(
                paper_bgcolor='rgba(0,0,0,0)',
                plot_bgcolor='rgba(0,0,0,0)',
                font=dict(color="#ffffff"),
                coloraxis_showscale=False
            )
            st.plotly_chart(fig_heat, use_container_width=True)

# ==========================================
# TAB 3: MACHINE LEARNING DIAGNOSTICS
# ==========================================
with tab3:
    st.write("### ⚙️ Engine Diagnostics & Comparative Analysis")
    st.write("Examine quantitative performance benchmarks, prediction diagnostics, and feature importance across all three ML classifiers.")
    
    if not performance_summary:
        st.warning("⚠️ Model training diagnostics summary is missing. Please run training pipeline successfully.")
    else:
        # 1. Performance Table
        st.write("#### Classifier Benchmark Comparison")
        
        comparison_data = []
        for model_name, info in performance_summary.items():
            metrics = info['test_metrics']
            comparison_data.append({
                'Algorithm': model_name.replace('_', ' '),
                'Accuracy': metrics['Accuracy'],
                'Precision': metrics['Precision'],
                'Recall': metrics['Recall'],
                'F1-Score': metrics['F1-Score'],
                'ROC-AUC': metrics['ROC-AUC']
            })
            
        df_comparison = pd.DataFrame(comparison_data).set_index('Algorithm')
        st.table(df_comparison.style.format("{:.4f}").background_gradient(cmap='viridis', axis=0))
        
        st.write("---")
        
        # 2. Charts comparison
        c_diag1, c_diag2 = st.columns(2)
        
        # Load test set evaluations by running inference on a sample test split to show ROC curve live
        # Let's read pipeline and models
        if models and pipeline and df_raw is not None:
            # Recreate test split exactly
            X = df_raw.drop(columns=['Creditworthy'])
            y = df_raw['Creditworthy']
            
            from sklearn.model_selection import train_test_split
            _, X_test_raw, _, y_test = train_test_split(
                X, y, test_size=0.20, random_state=42, stratify=y
            )
            
            X_test_proc = pipeline.transform(X_test_raw)
            
            with c_diag1:
                st.write("#### Interactive ROC Curve Comparison")
                fig_roc_comp = go.Figure()
                
                # Baseline
                fig_roc_comp.add_trace(go.Scatter(
                    x=[0, 1], y=[0, 1],
                    mode='lines',
                    line=dict(color='rgba(255,255,255,0.2)', width=2, dash='dash'),
                    name='Random Guess'
                ))
                
                # Colors mapping
                col_map = {'Random Forest': '#00e676', 'Decision Tree': '#00b0ff', 'Logistic Regression': '#ffd700'}
                
                for name, model in models.items():
                    y_prob = model.predict_proba(X_test_proc)[:, 1]
                    from sklearn.metrics import roc_curve, roc_auc_score
                    fpr, tpr, _ = roc_curve(y_test, y_prob)
                    auc = roc_auc_score(y_test, y_prob)
                    
                    fig_roc_comp.add_trace(go.Scatter(
                        x=fpr, y=tpr,
                        mode='lines',
                        line=dict(color=col_map[name], width=2.5),
                        name=f"{name} (AUC={auc:.4f})"
                    ))
                    
                fig_roc_comp.update_layout(
                    paper_bgcolor='rgba(0,0,0,0)',
                    plot_bgcolor='rgba(0,0,0,0)',
                    font=dict(color="#ffffff"),
                    xaxis=dict(title='False Positive Rate', gridcolor='rgba(255,255,255,0.1)'),
                    yaxis=dict(title='True Positive Rate', gridcolor='rgba(255,255,255,0.1)'),
                    legend=dict(x=0.55, y=0.1, bgcolor='rgba(0,0,0,0.5)', bordercolor='rgba(255,255,255,0.1)')
                )
                st.plotly_chart(fig_roc_comp, use_container_width=True)
                
            with c_diag2:
                st.write("#### Feature Importance Analysis")
                selected_imp_model = st.selectbox("Inspect Classifier Features", ['Random Forest', 'Decision Tree'])
                
                model = models[selected_imp_model]
                importances = model.feature_importances_
                feature_names = pipeline.all_encoded_cols
                
                indices = np.argsort(importances)[::-1][:12]
                sorted_imp = importances[indices]
                sorted_feats = [feature_names[i].replace('_', ' ') for i in indices]
                
                df_imp = pd.DataFrame({
                    'Feature': sorted_feats,
                    'Importance': sorted_imp
                }).sort_values(by='Importance', ascending=True)
                
                fig_imp_bar = px.bar(
                    df_imp,
                    y='Feature',
                    x='Importance',
                    orientation='h',
                    color='Importance',
                    color_continuous_scale='Mint'
                )
                fig_imp_bar.update_layout(
                    paper_bgcolor='rgba(0,0,0,0)',
                    plot_bgcolor='rgba(0,0,0,0)',
                    font=dict(color="#ffffff"),
                    coloraxis_showscale=False,
                    xaxis_title="Importance Score",
                    yaxis_title=""
                )
                st.plotly_chart(fig_imp_bar, use_container_width=True)
