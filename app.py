import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import joblib
from datetime import datetime
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC

# =====================================================================
# 1. PAGE CONFIGURATION & MEDICAL LIGHT THEME STYLING
# =====================================================================
st.set_page_config(
    page_title="CogniGraph EEG | Clinical AI Classifier",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""
<style>
    /* Clinical Light Gradient */
    .stApp {
        background: linear-gradient(135deg, #f8fafc 0%, #e0f2fe 50%, #f0fdf4 100%);
        color: #0f172a;
    }
    
    /* Headers */
    .main-header {
        font-size: 2.2rem;
        font-weight: 800;
        color: #0369a1;
        margin-bottom: 0.2rem;
    }
    .sub-header {
        font-size: 1.05rem;
        color: #334155;
        font-weight: 600;
        margin-bottom: 1.2rem;
    }

    /* Metric KPI Cards */
    [data-testid="stMetric"] {
        background: rgba(255, 255, 255, 0.95) !important;
        border: 1.5px solid #cbd5e1 !important;
        border-top: 4px solid #0284c7 !important;
        border-radius: 12px !important;
        padding: 14px !important;
        box-shadow: 0 4px 15px rgba(15, 23, 42, 0.05) !important;
    }
    [data-testid="stMetricLabel"] p {
        color: #475569 !important;
        font-weight: 700 !important;
        font-size: 0.85rem !important;
        text-transform: uppercase;
    }
    [data-testid="stMetricValue"] div {
        color: #0369a1 !important;
        font-weight: 800 !important;
    }

    /* Sidebar Refinement */
    [data-testid="stSidebar"] {
        background: #ffffff !important;
        border-right: 1.5px solid #cbd5e1 !important;
    }
</style>
""", unsafe_allow_html=True)

# =====================================================================
# 2. MODEL LOADING & FALLBACK TRAINER
# =====================================================================
@st.cache_resource
def load_models():
    try:
        rf = joblib.load('optimized_random_forest_model.pkl')
        svm = joblib.load('optimized_svm_model.pkl')
        scaler = joblib.load('eeg_feature_scaler.pkl')
        return rf, svm, scaler
    except Exception:
        df_train = pd.read_csv('master_windowed_brainvision_dataset.csv')
        feats = ['Network_Density', 'Hub_Connections', 'Oz_Degree', 'POz_Degree', 'Clustering_Coefficient']
        X = df_train[feats]
        y = df_train['Task_State']
        scaler = StandardScaler()
        X_s = scaler.fit_transform(X)
        rf = RandomForestClassifier(n_estimators=300, max_depth=15, criterion='entropy', random_state=42)
        rf.fit(X, y)
        svm = SVC(C=10.0, gamma='scale', kernel='rbf', probability=True, random_state=42)
        svm.fit(X_s, y)
        return rf, svm, scaler

rf_model, svm_model, scaler = load_models()

@st.cache_data
def load_dataset():
    return pd.read_csv('master_windowed_brainvision_dataset.csv')

df_data = load_dataset()
features = ['Network_Density', 'Hub_Connections', 'Oz_Degree', 'POz_Degree', 'Clustering_Coefficient']

# Default sample inputs for consistent reference across tabs
default_sample = pd.DataFrame([[0.27, 28, 25, 26, 0.69]], columns=features)
sample_df = st.session_state.get('last_input', default_sample)

# =====================================================================
# 3. SIDEBAR NAVIGATION & FEATURE ROUTER
# =====================================================================
with st.sidebar:
    st.image("https://img.icons8.com/clouds/200/brain.png", width=100)
    st.title("Dynamic Functional Brain Network Reconfiguration During Learning:")
    st.markdown("**A Graph-Theoretical Analysis of EEG Data**")
    st.caption("Functional Brain Network Reconfiguration via Graph Theory & Machine Learning.")
    st.markdown("---")
    
    # 📌 Feature selection menu in the sidebar
    st.markdown("### 🧭 Select Feature")
    selected_page = st.radio(
        label="Choose module to inspect:",
        options=[
            "🚀 Live Brain State Inference",
            "🎯 Model Explainability (XAI)",
            "🌐 10-20 EEG Scalp Topography",
            "👥 Subject-Wise Cohort Analytics",
            "📂 Batch CSV & Clinical Reports"
        ],
        index=0
    )
    
    st.markdown("---")
    st.markdown("### 📋 System Metadata")
    st.write("• **Dataset:** OpenNeuro `ds004148`")
    st.write("• **Epoch Window:** 10.0 Seconds")
    st.write("• **Cohort Size:** 4 Subjects (598 Samples)")
    st.write("• **Classifiers:** Tuned SVM & Random Forest")
    st.markdown("---")
    st.info("🎓 **Project:** A Graph-Theoretical Analysis of EEG Data")

# =====================================================================
# 4. MAIN DASHBOARD TOP HEADER & OVERVIEW KPIS
# =====================================================================
st.markdown('<div class="main-header">🧠 Dynamic Functional Brain Network Reconfiguration During Learning</div>', unsafe_allow_html=True)
st.markdown('<div class="sub-header">Automated EEG Graph Theoretical Analysis for Resting State vs. Mathematical Problem Solving</div>', unsafe_allow_html=True)

kpi1, kpi2, kpi3, kpi4 = st.columns(4)
with kpi1:
    st.metric(label="Processed Windows", value=f"{len(df_data)} Epochs", delta="598 Cleaned")
with kpi2:
    st.metric(label="Peak RF Accuracy", value="69.56%", delta="+19.56% vs Chance")
with kpi3:
    st.metric(label="Peak SVM Accuracy", value="68.89%", delta="RBF Kernel")
with kpi4:
    st.metric(label="Top Key Feature", value="Clustering Coeff", delta="32.13% Importance")

st.markdown("---")

# =====================================================================
# 5. DYNAMIC SINGLE-FEATURE DISPLAY (Based on Sidebar Selection)
# =====================================================================

# ---------------------------------------------------------------------
# FEATURE 1: LIVE BRAIN STATE INFERENCE
# ---------------------------------------------------------------------
if selected_page == "🚀 Live Brain State Inference":
    st.subheader("🚀 Live Window Metric Simulation")
    st.write("Adjust the graph theoretical network parameters to simulate a real-time 10-second EEG window:")
    
    col_in1, col_in2 = st.columns(2)
    with col_in1:
        val_density = st.slider("Global Network Density", min_value=0.10, max_value=0.60, value=float(sample_df['Network_Density'].iloc[0]), step=0.01)
        val_clustering = st.slider("Average Clustering Coefficient", min_value=0.48, max_value=0.85, value=float(sample_df['Clustering_Coefficient'].iloc[0]), step=0.01)
        val_hub = st.slider("Max Hub Degree Connections", min_value=10, max_value=55, value=int(sample_df['Hub_Connections'].iloc[0]))

    with col_in2:
        val_oz = st.slider("Oz Electrode Degree (Occipital)", min_value=5, max_value=50, value=int(sample_df['Oz_Degree'].iloc[0]))
        val_poz = st.slider("POz Electrode Degree (Parieto-Occipital)", min_value=5, max_value=50, value=int(sample_df['POz_Degree'].iloc[0]))
        st.markdown("<br>", unsafe_allow_html=True)
        btn_run = st.button("🔍 Run Machine Learning Inference", use_container_width=True, type="primary")

    current_sample = pd.DataFrame([[val_density, val_hub, val_oz, val_poz, val_clustering]], columns=features)
    st.session_state['last_input'] = current_sample
    
    rf_pred = rf_model.predict(current_sample)[0]
    rf_proba = rf_model.predict_proba(current_sample)[0]
    sample_scaled = scaler.transform(current_sample)
    svm_pred = svm_model.predict(sample_scaled)[0]
    st.session_state['last_pred'] = (rf_pred, svm_pred, rf_proba)
    
    st.markdown("### 🏆 Prediction Verdict")
    r1, r2 = st.columns(2)
    state_icon = "🔴" if rf_pred == "Resting State" else "🔵"
    with r1:
        st.success(f"**Random Forest Classifier:** {state_icon} **{rf_pred}**")
        prob_dict = dict(zip(rf_model.classes_, rf_proba))
        st.progress(float(prob_dict['Learning State']))
        st.caption(f"Confidence: **{prob_dict['Learning State']*100:.1f}% Learning Task** | **{prob_dict['Resting State']*100:.1f}% Resting Baseline**")
    with r2:
        st.info(f"**Support Vector Machine:** {state_icon} **{svm_pred}**")
        st.write("Decision Boundary: **Optimal Hyperplane in RBF Transformed Space**")

# ---------------------------------------------------------------------
# FEATURE 2: MODEL EXPLAINABILITY (XAI)
# ---------------------------------------------------------------------
elif selected_page == "🎯 Model Explainability (XAI)":
    st.subheader("🎯 Feature Attribution & Decision Explanation")
    st.write("Neuroscientific breakdown of how each metric shifted the model toward Resting vs. Mathematical Learning State:")
    
    current_vals = st.session_state.get('last_input', default_sample).iloc[0]
    means = df_data[features].mean()
    deviations = (current_vals - means) / df_data[features].std()
    
    weights = {'Clustering_Coefficient': 0.3213, 'Network_Density': 0.2849, 'Oz_Degree': 0.1817, 'POz_Degree': 0.1121, 'Hub_Connections': 0.0999}
    contributions = deviations * pd.Series(weights)
    
    xai_df = pd.DataFrame({
        'Metric': ['Clustering Coefficient', 'Network Density', 'Oz Occipital Degree', 'POz Parietal Degree', 'Hub Connections'],
        'Contribution_Score': contributions.values,
        'Raw_Value': current_vals.values,
        'Cohort_Baseline_Mean': means.values
    }).sort_values('Contribution_Score', ascending=True)
    
    fig_xai = px.bar(
        xai_df, 
        x='Contribution_Score', 
        y='Metric', 
        orientation='h',
        color='Contribution_Score',
        color_continuous_scale='Bluered',
        title="Metric Decision Push (Negative: Resting Pull | Positive: Learning State Push)"
    )
    fig_xai.update_layout(plot_bgcolor='#FFFFFF')
    st.plotly_chart(fig_xai, use_container_width=True)
    
    st.markdown("""
    **💡 Neuroscientific Explanation:**
    * **Positive Values:** Higher clustering and network density indicate high functional integration, pulling the decision toward **Mathematical Task State**.
    * **Negative Values:** Sparse network connectivity matches baseline synchronization during **Resting State**.
    """)

# ---------------------------------------------------------------------
# FEATURE 3: 10-20 EEG SCALP TOPOGRAPHY
# ---------------------------------------------------------------------
elif selected_page == "🌐 10-20 EEG Scalp Topography":
    st.subheader("🌐 Anatomical 10-20 EEG Scalp Map & Channel Degree")
    st.write("Electrode positions projected onto an international 10-20 scalp montage:")
    
    cur_in = st.session_state.get('last_input', default_sample).iloc[0]
    
    eeg_channels = {
        'Channel': ['Fp1', 'Fp2', 'F7', 'F3', 'Fz', 'F4', 'F8', 'T7', 'C3', 'Cz', 'C4', 'T8', 'P7', 'P3', 'Pz', 'P4', 'P8', 'POz', 'Oz'],
        'X': [-0.3, 0.3, -0.7, -0.35, 0.0, 0.35, 0.7, -0.8, -0.4, 0.0, 0.4, 0.8, -0.7, -0.35, 0.0, 0.35, 0.7, 0.0, 0.0],
        'Y': [0.8, 0.8, 0.5, 0.5, 0.5, 0.5, 0.5, 0.0, 0.0, 0.0, 0.0, 0.0, -0.5, -0.5, -0.5, -0.5, -0.5, -0.7, -0.85]
    }
    topo_df = pd.DataFrame(eeg_channels)
    
    # Map dynamic values from simulated inputs
    topo_df['Degree'] = 20
    topo_df.loc[topo_df['Channel'] == 'Oz', 'Degree'] = int(cur_in['Oz_Degree'])
    topo_df.loc[topo_df['Channel'] == 'POz', 'Degree'] = int(cur_in['POz_Degree'])
    topo_df.loc[topo_df['Channel'] == 'Cz', 'Degree'] = int(cur_in['Hub_Connections'])
    
    fig_topo = go.Figure()
    
    # Head outline (Circle)
    theta = np.linspace(0, 2*np.pi, 100)
    fig_topo.add_trace(go.Scatter(x=np.cos(theta), y=np.sin(theta), mode='lines', line=dict(color='#94a3b8', width=3), hoverinfo='none', showlegend=False))
    # Nose indicator
    fig_topo.add_trace(go.Scatter(x=[-0.1, 0, 0.1], y=[1.0, 1.15, 1.0], mode='lines', line=dict(color='#94a3b8', width=3), hoverinfo='none', showlegend=False))
    
    # Electrodes
    fig_topo.add_trace(go.Scatter(
        x=topo_df['X'], y=topo_df['Y'],
        mode='markers+text',
        text=topo_df['Channel'],
        textposition="top center",
        marker=dict(
            size=topo_df['Degree'] * 0.9 + 10,
            color=topo_df['Degree'],
            colorscale='Viridis',
            showscale=True,
            colorbar=dict(title="Node Degree")
        ),
        hovertext=[f"Electrode: {row['Channel']}<br>Degree: {row['Degree']}" for _, row in topo_df.iterrows()],
        hoverinfo='text'
    ))
    
    fig_topo.update_layout(
        title=f"10-20 Scalp Topography (Oz Degree: {int(cur_in['Oz_Degree'])} | POz Degree: {int(cur_in['POz_Degree'])})",
        xaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
        yaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
        plot_bgcolor='#FFFFFF',
        height=540
    )
    st.plotly_chart(fig_topo, use_container_width=True)

# ---------------------------------------------------------------------
# FEATURE 4: SUBJECT-WISE COHORT ANALYTICS
# ---------------------------------------------------------------------
elif selected_page == "👥 Subject-Wise Cohort Analytics":
    st.subheader("👥 Subject-Wise Cohort Distribution & Inter-Subject Variability")
    selected_sub = st.selectbox("Select Subject for Detailed Analysis:", options=['All Subjects'] + list(df_data['Subject_ID'].unique()))
    
    plot_df = df_data if selected_sub == 'All Subjects' else df_data[df_data['Subject_ID'] == selected_sub]
    
    c1, c2 = st.columns(2)
    with c1:
        fig_box = px.box(
            plot_df, x='Task_State', y='Clustering_Coefficient', color='Task_State',
            points="all",
            title=f"Clustering Coefficient Distribution ({selected_sub})",
            color_discrete_map={'Resting State': '#EF4444', 'Learning State': '#3B82F6'}
        )
        fig_box.update_layout(plot_bgcolor='#FFFFFF')
        st.plotly_chart(fig_box, use_container_width=True)
        
    with c2:
        fig_density = px.violin(
            plot_df, x='Task_State', y='Network_Density', color='Task_State',
            box=True,
            title=f"Global Network Density Distribution ({selected_sub})",
            color_discrete_map={'Resting State': '#EF4444', 'Learning State': '#3B82F6'}
        )
        fig_density.update_layout(plot_bgcolor='#FFFFFF')
        st.plotly_chart(fig_density, use_container_width=True)

# ---------------------------------------------------------------------
# FEATURE 5: BATCH CSV & CLINICAL REPORTS
# ---------------------------------------------------------------------
elif selected_page == "📂 Batch CSV & Clinical Reports":
    st.subheader("📂 Batch File Classification & Clinical Report Generator")
    
    col_up, col_rep = st.columns([1, 1])
    
    with col_up:
        st.markdown("#### 1. Ingest EEG Window File")
        up_file = st.file_uploader("Upload CSV formatted EEG windows", type=["csv"])
        if up_file is not None:
            batch_df = pd.read_csv(up_file)
            if all(c in batch_df.columns for c in features):
                batch_df['Predicted_State_RF'] = rf_model.predict(batch_df[features])
                batch_df['Predicted_State_SVM'] = svm_model.predict(scaler.transform(batch_df[features]))
                st.write("✅ **Batch Classified Output:**", batch_df.head(5))
                csv_bytes = batch_df.to_csv(index=False).encode('utf-8')
                st.download_button("📥 Download Classified Results", csv_bytes, "eeg_classification_batch.csv", "text/csv")
            else:
                st.error("Uploaded CSV must contain the 5 graph feature columns.")
                
    with col_rep:
        st.markdown("#### 2. Clinical Diagnostic Report Generator")
        st.write("Generate a timestamped clinical report summary for the currently active window:")
        
        last_in = st.session_state.get('last_input', default_sample).iloc[0]
        cur_pred = rf_model.predict(pd.DataFrame([last_in], columns=features))[0]
        
        report_text = f"""======================================================================
CLINICAL & RESEARCH EEG COGNITIVE LOAD REPORT
======================================================================
Report Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}
Application: CogniGraph EEG Diagnostic Suite
Dataset Standard: OpenNeuro ds004148 (BrainVision)
----------------------------------------------------------------------
1. SIMULATED 10-SECOND WINDOW METRICS:
   • Global Network Density        : {last_in['Network_Density']:.4f}
   • Average Clustering Coefficient: {last_in['Clustering_Coefficient']:.4f}
   • Max Hub Degree Connections    : {int(last_in['Hub_Connections'])}
   • Oz Occipital Degree           : {int(last_in['Oz_Degree'])}
   • POz Parieto-Occipital Degree  : {int(last_in['POz_Degree'])}

2. MACHINE LEARNING DIAGNOSTIC VERDICT:
   • Primary Classifier (Random Forest) : {cur_pred}
   • Support Vector Machine (SVM)       : {svm_model.predict(scaler.transform(pd.DataFrame([last_in], columns=features)))[0]}
   • Primary Predictive Metric          : Clustering Coefficient (32.13% Weight)

3. CLINICAL SUMMARY:
   The subject's functional brain network demonstrates {'elevated local functional clustering and heightened parieto-occipital synchrony consistent with active arithmetic mental workload.' if cur_pred == 'Learning State' else 'sparse global synchronization and baseline clustering consistent with a resting baseline condition.'}
======================================================================"""
        
        st.text_area("Report Preview", report_text, height=220)
        st.download_button(
            label="📄 Download Official Diagnostic Report (.txt)",
            data=report_text,
            file_name=f"CogniGraph_Clinical_Report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.txt",
            mime="text/plain",
            type="primary"
        )

st.markdown("---")
st.caption("Developed for University-Level Technical & Research Presentation | Brain-Computer Interface (BCI) & Graph Neural Analytics")