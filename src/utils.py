import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix, roc_curve, precision_recall_curve
import plotly.graph_objects as go
import plotly.express as px

def calculate_metrics(y_true, y_pred, y_prob=None):
    """
    Calculates key classification metrics.
    """
    metrics = {
        'Accuracy': accuracy_score(y_true, y_pred),
        'Precision': precision_score(y_true, y_pred, zero_division=0),
        'Recall': recall_score(y_true, y_pred, zero_division=0),
        'F1-Score': f1_score(y_true, y_pred, zero_division=0)
    }
    
    if y_prob is not None:
        metrics['ROC-AUC'] = roc_auc_score(y_true, y_prob)
    else:
        metrics['ROC-AUC'] = 0.5
        
    return metrics

def plot_confusion_matrix(y_true, y_pred, labels=['High Risk', 'Creditworthy']):
    """
    Generates a premium, styled Plotly heatmap for the confusion matrix.
    """
    cm = confusion_matrix(y_true, y_pred)
    
    # Format annotations
    z_text = [[str(val) for val in row] for row in cm]
    
    fig = ff_create_annotated_heatmap(
        z=cm, 
        x=labels, 
        y=labels, 
        annotation_text=z_text, 
        colorscale='Viridis',
        showscale=True
    )
    
    fig.update_layout(
        title={
            'text': "<b>Confusion Matrix</b>",
            'y':0.95,
            'x':0.5,
            'xanchor': 'center',
            'yanchor': 'top',
            'font': {'size': 18, 'color': '#ffffff'}
        },
        xaxis_title="<b>Predicted Label</b>",
        yaxis_title="<b>Actual Label</b>",
        paper_bgcolor='rgba(0,0,0,0)',
        plot_bgcolor='rgba(0,0,0,0)',
        font=dict(color="#ffffff"),
        width=400,
        height=400,
        margin=dict(l=60, r=40, t=80, b=60)
    )
    return fig

def plot_roc_curve(y_true, y_prob, model_name="Classifier"):
    """
    Generates a styled Plotly ROC Curve.
    """
    fpr, tpr, thresholds = roc_curve(y_true, y_prob)
    auc_score = roc_auc_score(y_true, y_prob)
    
    fig = go.Figure()
    
    # Diagonal baseline
    fig.add_trace(go.Scatter(
        x=[0, 1], y=[0, 1],
        mode='lines',
        line=dict(color='rgba(255, 255, 255, 0.3)', width=2, dash='dash'),
        name='Random Choice'
    ))
    
    # Model ROC
    fig.add_trace(go.Scatter(
        x=fpr, y=tpr,
        mode='lines',
        line=dict(color='#00e676', width=3),
        name=f'{model_name} (AUC = {auc_score:.4f})'
    ))
    
    fig.update_layout(
        title={
            'text': f"<b>ROC Curve - {model_name}</b>",
            'y':0.95,
            'x':0.5,
            'xanchor': 'center',
            'yanchor': 'top',
            'font': {'size': 18, 'color': '#ffffff'}
        },
        xaxis=dict(title='<b>False Positive Rate (1 - Specificity)</b>', gridcolor='rgba(255,255,255,0.1)', range=[0, 1]),
        yaxis=dict(title='<b>True Positive Rate (Sensitivity)</b>', gridcolor='rgba(255,255,255,0.1)', range=[0, 1.05]),
        paper_bgcolor='rgba(0,0,0,0)',
        plot_bgcolor='rgba(0,0,0,0)',
        font=dict(color="#ffffff"),
        legend=dict(x=0.55, y=0.1, bgcolor='rgba(0,0,0,0.5)', bordercolor='rgba(255,255,255,0.1)'),
        width=500,
        height=450,
        margin=dict(l=60, r=40, t=80, b=60)
    )
    return fig

def plot_pr_curve(y_true, y_prob, model_name="Classifier"):
    """
    Generates a styled Plotly Precision-Recall Curve.
    """
    precision, recall, thresholds = precision_recall_curve(y_true, y_prob)
    
    fig = go.Figure()
    
    # Diagonal baseline
    baseline = sum(y_true) / len(y_true)
    fig.add_trace(go.Scatter(
        x=[0, 1], y=[baseline, baseline],
        mode='lines',
        line=dict(color='rgba(255, 255, 255, 0.3)', width=2, dash='dash'),
        name='Baseline'
    ))
    
    # Model PR
    fig.add_trace(go.Scatter(
        x=recall, y=precision,
        mode='lines',
        line=dict(color='#00b0ff', width=3),
        name=model_name
    ))
    
    fig.update_layout(
        title={
            'text': f"<b>Precision-Recall Curve - {model_name}</b>",
            'y':0.95,
            'x':0.5,
            'xanchor': 'center',
            'yanchor': 'top',
            'font': {'size': 18, 'color': '#ffffff'}
        },
        xaxis=dict(title='<b>Recall</b>', gridcolor='rgba(255,255,255,0.1)', range=[0, 1]),
        yaxis=dict(title='<b>Precision</b>', gridcolor='rgba(255,255,255,0.1)', range=[0, 1.05]),
        paper_bgcolor='rgba(0,0,0,0)',
        plot_bgcolor='rgba(0,0,0,0)',
        font=dict(color="#ffffff"),
        legend=dict(x=0.1, y=0.1, bgcolor='rgba(0,0,0,0.5)', bordercolor='rgba(255,255,255,0.1)'),
        width=500,
        height=450,
        margin=dict(l=60, r=40, t=80, b=60)
    )
    return fig

def plot_feature_importance(importances, feature_names, model_name="Model", max_features=12):
    """
    Generates a premium, styled Plotly horizontal bar chart of feature importances.
    """
    # Sort the importances and feature names
    indices = np.argsort(importances)[::-1][:max_features]
    sorted_importances = importances[indices]
    sorted_features = [feature_names[i] for i in indices]
    
    # Create beautiful custom feature labels
    clean_features = []
    for f in sorted_features:
        f_clean = f.replace('_', ' ')
        clean_features.append(f_clean)
        
    df_imp = pd.DataFrame({
        'Feature': clean_features,
        'Importance': sorted_importances
    }).sort_values(by='Importance', ascending=True)
    
    fig = px.bar(
        df_imp,
        y='Feature',
        x='Importance',
        orientation='h',
        color='Importance',
        color_continuous_scale='Mint'
    )
    
    fig.update_layout(
        title={
            'text': f"<b>Top Feature Importances - {model_name}</b>",
            'y':0.95,
            'x':0.5,
            'xanchor': 'center',
            'yanchor': 'top',
            'font': {'size': 18, 'color': '#ffffff'}
        },
        xaxis=dict(title='<b>Importance Score</b>', gridcolor='rgba(255,255,255,0.1)'),
        yaxis=dict(title=''),
        paper_bgcolor='rgba(0,0,0,0)',
        plot_bgcolor='rgba(0,0,0,0)',
        font=dict(color="#ffffff"),
        coloraxis_showscale=False,
        height=450,
        margin=dict(l=140, r=40, t=80, b=60)
    )
    return fig

def ff_create_annotated_heatmap(z, x, y, annotation_text, colorscale='Viridis', showscale=True):
    """
    Helper function to mimic plotly.figure_factory.create_annotated_heatmap
    without requiring the scipy/plotly_figure_factory dependency if it is not present.
    """
    # Create simple custom annotated heatmap
    fig = go.Figure(data=go.Heatmap(
        z=z,
        x=x,
        y=y,
        colorscale=colorscale,
        showscale=showscale,
        xgap=3,
        ygap=3
    ))
    
    for i, row in enumerate(annotation_text):
        for j, val in enumerate(row):
            fig.add_annotation(
                x=x[j],
                y=y[i],
                text=val,
                showarrow=False,
                font=dict(size=16, color="white" if z[i][j] < (np.max(z) / 2) else "black", weight="bold")
            )
            
    return fig
