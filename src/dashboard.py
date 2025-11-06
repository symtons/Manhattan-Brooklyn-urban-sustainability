"""
Interactive Dashboard for NYC Urban Sustainability Analysis
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from pathlib import Path
import sys
import rasterio
from PIL import Image

PROJECT_ROOT = Path(__file__).parent.parent
sys.path.append(str(PROJECT_ROOT))

from config.settings import OUTPUTS_DIR, LANDCOVER_CLASSES

# Page configuration
st.set_page_config(
    page_title="NYC Urban Sustainability Dashboard",
    page_icon="🌳",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
    .main-header {
        font-size: 3rem;
        font-weight: bold;
        color: #2E7D32;
        text-align: center;
        margin-bottom: 2rem;
    }
    .sub-header {
        font-size: 2rem;
        font-weight: bold;
        color: #1976D2;
        margin-top: 2rem;
        margin-bottom: 1rem;
    }
    .metric-container {
        background-color: #f0f2f6;
        padding: 1rem;
        border-radius: 0.5rem;
        margin: 0.5rem 0;
    }
    .stMetric {
        background-color: white;
        padding: 1rem;
        border-radius: 0.5rem;
        box-shadow: 0 2px 4px rgba(0,0,0,0.1);
    }
    
    /* Fix for metric values not showing */
    [data-testid="stMetricValue"] {
        font-size: 2rem !important;
        font-weight: bold !important;
        color: #0e1117 !important;
    }
    
    [data-testid="stMetricLabel"] {
        font-size: 0.9rem !important;
        color: #31333F !important;
    }
    
    [data-testid="stMetricDelta"] {
        font-size: 0.875rem !important;
    }
</style>
""", unsafe_allow_html=True)

# Title
st.markdown('<p class="main-header">🌳 NYC Urban Sustainability Dashboard</p>', unsafe_allow_html=True)
st.markdown("### Machine Learning Analysis of Manhattan & Brooklyn")

# Sidebar
st.sidebar.title("📊 Navigation")
page = st.sidebar.radio(
    "Select Page",
    ["🏠 Overview", "📈 Model Performance", "🌳 Carbon Analysis", "🎯 Priority Zones", "🗺️ Spatial Maps"]
)

st.sidebar.markdown("---")
st.sidebar.markdown("### 🎯 Project Info")
st.sidebar.info("""
**Model**: U-Net with ResNet18 encoder  
**Training**: 238 tiles (256×256 pixels)  
**Validation Accuracy**: 87.81%  
**Study Area**: Manhattan & Brooklyn  
""")

# ==============================================================================
# PAGE 1: OVERVIEW
# ==============================================================================

if page == "🏠 Overview":
    st.markdown('<p class="sub-header">Project Overview</p>', unsafe_allow_html=True)
    
    # Key Metrics Row
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.metric(
            label="🎯 Model Accuracy",
            value="87.81%",
            delta="Validation"
        )
    
    with col2:
        st.metric(
            label="🌍 WorldCover Agreement",
            value="66.56%",
            delta="-10% urban bias"
        )
    
    with col3:
        st.metric(
            label="🌳 Total Carbon",
            value="76,611 tCO₂/yr",
            delta="Conservative estimate"
        )
    
    with col4:
        st.metric(
            label="📊 Training Tiles",
            value="238",
            delta="75% overlap"
        )
    
    st.markdown("---")
    
    # Land Cover Distribution
    st.markdown("### 🗺️ Land Cover Distribution")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("#### Your Model Predictions")
        
        model_data = {
            'Class': ['Built-up', 'Water', 'Vegetation', 'Bare/Open'],
            'Percentage': [62.40, 20.13, 17.46, 0.00],
            'Pixels': [923322, 297872, 258409, 27]
        }
        model_df = pd.DataFrame(model_data)
        
        fig = px.pie(
            model_df, 
            values='Percentage', 
            names='Class',
            color='Class',
            color_discrete_map={
                'Vegetation': '#2E7D32',
                'Water': '#1976D2',
                'Built-up': '#757575',
                'Bare/Open': '#D4A373'
            }
        )
        fig.update_traces(textposition='inside', textinfo='percent+label')
        st.plotly_chart(fig, use_container_width=True)
    
    with col2:
        st.markdown("#### ESA WorldCover (Reference)")
        
        wc_data = {
            'Class': ['Built-up', 'Water', 'Vegetation', 'Bare/Open'],
            'Percentage': [52.25, 25.95, 20.92, 0.89]
        }
        wc_df = pd.DataFrame(wc_data)
        
        fig = px.pie(
            wc_df, 
            values='Percentage', 
            names='Class',
            color='Class',
            color_discrete_map={
                'Vegetation': '#2E7D32',
                'Water': '#1976D2',
                'Built-up': '#757575',
                'Bare/Open': '#D4A373'
            }
        )
        fig.update_traces(textposition='inside', textinfo='percent+label')
        st.plotly_chart(fig, use_container_width=True)
    
    # Comparison Table
    st.markdown("### 📊 Model vs WorldCover Comparison")
    
    comparison_data = {
        'Class': ['Vegetation', 'Water', 'Built-up', 'Bare/Open'],
        'Your Model (%)': [17.46, 20.13, 62.40, 0.00],
        'WorldCover (%)': [20.92, 25.95, 52.25, 0.89],
        'Difference (%)': [-3.45, -5.82, 10.15, -0.88],
        'Assessment': ['✅ Good', '⚠️ Moderate', '❌ Urban Bias', '✅ Good']
    }
    comparison_df = pd.DataFrame(comparison_data)
    
    st.dataframe(comparison_df, use_container_width=True, hide_index=True)
    
    # Key Findings
    st.markdown("### 🔍 Key Findings")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.success("""
        **✅ Model Strengths:**
        - Excellent at identifying built-up areas (87% recall)
        - Strong water detection (71% precision)
        - 66.56% overall agreement with WorldCover
        """)
    
    with col2:
        st.warning("""
        **⚠️ Model Limitations:**
        - Urban bias: Over-predicts built-up by ~10%
        - Under-predicts vegetation by ~3.5%
        - Struggles with rare "Bare/Open" class
        """)

# ==============================================================================
# PAGE 2: MODEL PERFORMANCE
# ==============================================================================

elif page == "📈 Model Performance":
    st.markdown('<p class="sub-header">Model Performance Analysis</p>', unsafe_allow_html=True)
    
    # Training History
    st.markdown("### 📉 Training History")
    
    # Load training history if available
    history_path = PROJECT_ROOT / 'models' / 'training_history.json'
    
    if history_path.exists():
        import json
        with open(history_path, 'r') as f:
            history = json.load(f)
        
        # Create training curves
        epochs = list(range(1, len(history['train_loss']) + 1))
        
        col1, col2 = st.columns(2)
        
        with col1:
            # Loss curves
            fig = go.Figure()
            fig.add_trace(go.Scatter(
                x=epochs, y=history['train_loss'],
                mode='lines', name='Train Loss',
                line=dict(color='#1976D2', width=2)
            ))
            fig.add_trace(go.Scatter(
                x=epochs, y=history['val_loss'],
                mode='lines', name='Validation Loss',
                line=dict(color='#D32F2F', width=2)
            ))
            fig.update_layout(
                title='Training & Validation Loss',
                xaxis_title='Epoch',
                yaxis_title='Loss',
                hovermode='x unified'
            )
            st.plotly_chart(fig, use_container_width=True)
        
        with col2:
            # Accuracy curves
            fig = go.Figure()
            fig.add_trace(go.Scatter(
                x=epochs, y=history['train_acc'],
                mode='lines', name='Train Accuracy',
                line=dict(color='#1976D2', width=2)
            ))
            fig.add_trace(go.Scatter(
                x=epochs, y=history['val_acc'],
                mode='lines', name='Validation Accuracy',
                line=dict(color='#D32F2F', width=2)
            ))
            fig.update_layout(
                title='Training & Validation Accuracy',
                xaxis_title='Epoch',
                yaxis_title='Accuracy (%)',
                hovermode='x unified'
            )
            st.plotly_chart(fig, use_container_width=True)
        
        # Training summary
        st.markdown("### 📊 Training Summary")
        
        col1, col2, col3 = st.columns(3)
        
        with col1:
            st.metric(
                "Best Validation Loss",
                f"{min(history['val_loss']):.4f}",
                delta=f"Epoch {history['val_loss'].index(min(history['val_loss'])) + 1}"
            )
        
        with col2:
            st.metric(
                "Best Validation Accuracy",
                f"{max(history['val_acc']):.2f}%",
                delta=f"Epoch {history['val_acc'].index(max(history['val_acc'])) + 1}"
            )
        
        with col3:
            st.metric(
                "Final Train Accuracy",
                f"{history['train_acc'][-1]:.2f}%",
                delta=f"{history['train_acc'][-1] - history['train_acc'][0]:.2f}%"
            )
    
    else:
        st.warning("Training history not found. Please ensure training was completed.")
    
    # Confusion Matrix
    st.markdown("### 🎯 Confusion Matrix (vs WorldCover)")
    
    cm_data = {
        'WorldCover →': ['Vegetation', 'Water', 'Built-up', 'Bare/Open'],
        'Vegetation': [31.6, 25.2, 7.5, 43.2],
        'Water': [14.4, 55.2, 5.2, 7.6],
        'Built-up': [54.0, 19.5, 87.3, 49.3],
        'Bare/Open': [0.0, 0.0, 0.0, 0.0]
    }
    cm_df = pd.DataFrame(cm_data)
    
    st.dataframe(cm_df, use_container_width=True, hide_index=True)
    
    st.info("""
    **Reading the Confusion Matrix:**
    - Rows represent WorldCover (ground truth)
    - Columns represent Your Model (predictions)
    - Values show percentage of pixels classified
    - Diagonal values (bold) show correct classifications
    """)
    
    

# ==============================================================================
# PAGE 3: CARBON ANALYSIS
# ==============================================================================

elif page == "🌳 Carbon Analysis":
    st.markdown('<p class="sub-header">Carbon Sequestration Analysis</p>', unsafe_allow_html=True)
    
    # Load carbon summary
    carbon_csv = OUTPUTS_DIR / 'analysis' / 'carbon_summary.csv'
    
    if carbon_csv.exists():
        carbon_df = pd.read_csv(carbon_csv)
        
        # Total Carbon - Big Number
        total_carbon = carbon_df[carbon_df['Category'] == 'TOTAL']['Carbon (tCO₂/year)'].values[0]
        total_area = carbon_df[carbon_df['Category'] == 'TOTAL']['Area (ha)'].values[0]
        
        st.markdown(f"""
        <div style='text-align: center; padding: 2rem; background: linear-gradient(135deg, #667eea 0%, #764ba2 100%); border-radius: 1rem; color: white; margin-bottom: 2rem;'>
            <h1 style='font-size: 4rem; margin: 0;'>🌳 {total_carbon:,.0f}</h1>
            <h2 style='margin: 0.5rem 0;'>tons CO₂/year</h2>
            <p style='font-size: 1.2rem; margin: 0;'>Total Carbon Sequestration</p>
            <p style='font-size: 1rem; margin-top: 0.5rem;'>Across {total_area:,.0f} hectares of vegetation</p>
        </div>
        """, unsafe_allow_html=True)
        
        # Context metrics
        st.markdown("### 🌍 Real-World Context")
        
        col1, col2, col3, col4 = st.columns(4)
        
        cars_equivalent = total_carbon / 4.6
        gas_gallons = total_carbon * 113.6
        trees_equivalent = total_carbon * 16.5
        homes_equivalent = total_carbon / 7.5
        
        with col1:
            st.metric(
                "🚗 Cars/Year",
                f"{cars_equivalent:,.0f}",
                delta="Carbon equivalent"
            )
        
        with col2:
            st.metric(
                "⛽ Gallons of Gas",
                f"{gas_gallons/1e6:.1f}M",
                delta="Carbon equivalent"
            )
        
        with col3:
            st.metric(
                "🌲 Tree Seedlings",
                f"{trees_equivalent/1e6:.2f}M",
                delta="10-year growth"
            )
        
        with col4:
            st.metric(
                "🏠 Homes/Year",
                f"{homes_equivalent:,.0f}",
                delta="Energy equivalent"
            )
        
        st.markdown("---")
        
        # Carbon by vegetation density
        st.markdown("### 🌳 Carbon by Vegetation Density")
        
        col1, col2 = st.columns(2)
        
        # Filter out TOTAL row
        carbon_detail = carbon_df[carbon_df['Category'] != 'TOTAL'].copy()
        
        with col1:
            fig = px.bar(
                carbon_detail,
                x='Category',
                y='Carbon (tCO₂/year)',
                color='Category',
                color_discrete_map={
                    'Dense Vegetation': '#1B5E20',
                    'Moderate Vegetation': '#388E3C',
                    'Sparse Vegetation': '#81C784'
                },
                text='Carbon (tCO₂/year)'
            )
            fig.update_traces(texttemplate='%{text:,.0f}', textposition='outside')
            fig.update_layout(
                title='Carbon Sequestration by Density',
                showlegend=False,
                yaxis_title='Carbon (tCO₂/year)'
            )
            st.plotly_chart(fig, use_container_width=True)
        
        with col2:
            fig = px.pie(
                carbon_detail,
                values='Carbon (tCO₂/year)',
                names='Category',
                color='Category',
                color_discrete_map={
                    'Dense Vegetation': '#1B5E20',
                    'Moderate Vegetation': '#388E3C',
                    'Sparse Vegetation': '#81C784'
                }
            )
            fig.update_traces(textposition='inside', textinfo='percent+label')
            fig.update_layout(title='Carbon Distribution')
            st.plotly_chart(fig, use_container_width=True)
        
        # Detailed breakdown
        st.markdown("### 📊 Detailed Breakdown")
        
        st.dataframe(carbon_df, use_container_width=True, hide_index=True)
        
        # Area comparison
        st.markdown("### 📏 Vegetation Area by Density")
        
        fig = go.Figure()
        
        fig.add_trace(go.Bar(
            x=carbon_detail['Category'],
            y=carbon_detail['Area (ha)'],
            marker_color=['#1B5E20', '#388E3C', '#81C784'],
            text=carbon_detail['Area (ha)'].round(2),
            textposition='auto'
        ))
        
        fig.update_layout(
            title='Vegetation Area Distribution',
            xaxis_title='Vegetation Density',
            yaxis_title='Area (hectares)',
            showlegend=False
        )
        
        st.plotly_chart(fig, use_container_width=True)
        
    else:
        st.error("Carbon analysis data not found. Please run carbon_analysis.py first.")

# ==============================================================================
# PAGE 4: PRIORITY ZONES
# ==============================================================================

elif page == "🎯 Priority Zones":
    st.markdown('<p class="sub-header">Priority Zones for Green Infrastructure</p>', unsafe_allow_html=True)
    
    st.info("🎯 Areas identified for targeted green infrastructure investment based on high heat, low vegetation, and urban density")
    
    # Load priority zones data
    priority_csv = OUTPUTS_DIR / 'analysis' / 'priority_zones_summary_masked.csv'
    recommendations_csv = OUTPUTS_DIR / 'analysis' / 'intervention_recommendations.csv'
    
    if priority_csv.exists() and recommendations_csv.exists():
        priority_df = pd.read_csv(priority_csv)
        rec_df = pd.read_csv(recommendations_csv)
        
        # Priority Zones Overview
        st.markdown("### 📊 Priority Zones Distribution")
        
        # Filter out "Not Priority"
        priority_data = priority_df[priority_df['Level'] > 0].copy()
        
        col1, col2 = st.columns(2)
        
        with col1:
            # Bar chart
            colors_map = {
                'Low Priority': '#FFF59D',
                'Moderate Priority': '#FFB74D',
                'High Priority': '#EF5350',
                'Critical Priority': '#B71C1C'
            }
            
            fig = px.bar(
                priority_data,
                x='Priority Level',
                y='Area (ha)',
                color='Priority Level',
                color_discrete_map=colors_map,
                text='Area (ha)'
            )
            fig.update_traces(texttemplate='%{text:.0f} ha', textposition='outside')
            fig.update_layout(
                title='Area by Priority Level',
                showlegend=False,
                yaxis_title='Area (hectares)'
            )
            st.plotly_chart(fig, use_container_width=True)
        
        with col2:
            # Pie chart
            fig = px.pie(
                priority_data,
                values='Percentage',
                names='Priority Level',
                color='Priority Level',
                color_discrete_map=colors_map
            )
            fig.update_traces(textposition='inside', textinfo='percent+label')
            fig.update_layout(title='Priority Distribution')
            st.plotly_chart(fig, use_container_width=True)
        
        # Detailed statistics
        st.markdown("### 📋 Detailed Statistics")
        st.dataframe(priority_df, use_container_width=True, hide_index=True)
        
        st.markdown("---")
        
        # Interactive Map
        st.markdown("### 🗺️ Interactive Priority Zones Map")
        
        interactive_map_path = OUTPUTS_DIR / 'maps' / 'priority_zones_interactive.html'
        
        if interactive_map_path.exists():
            st.info("📍 The interactive map is best viewed in a full browser window for optimal performance.")
            
            # Read the map file for download
            with open(interactive_map_path, 'r', encoding='utf-8') as f:
                map_html = f.read()
            
            col1, col2 = st.columns([2, 1])
            
            with col1:
                st.download_button(
                    label="📥 Download Interactive Map (HTML)",
                    data=map_html,
                    file_name="nyc_priority_zones_interactive_map.html",
                    mime="text/html",
                    help="Download and open in your browser for full interactivity"
                )
            
            with col2:
                st.markdown("""
                **How to view:**
                1. Click download button
                2. Open the HTML file in your browser
                3. Interact with layers, markers, and zoom
                """)
            
            # Show preview using iframe (may not work in all cases)
            st.markdown("#### Map Preview")
            st.info("⚠️ If the map doesn't load below, please download and open the HTML file in your browser.")
            
            # Try to embed with iframe
            try:
                with st.expander("📍 View Map Preview (Click to expand)", expanded=False):
                    # Create a simpler iframe that might work better
                    iframe_html = f'''
                    <iframe src="data:text/html;charset=utf-8,{map_html}" 
                            width="100%" 
                            height="600" 
                            style="border:2px solid #ddd; border-radius:5px;">
                    </iframe>
                    '''
                    st.components.v1.html(iframe_html, height=620, scrolling=False)
            except Exception as e:
                st.warning(f"Map preview unavailable. Please download the map to view it. Error: {e}")
            
        else:
            st.error("Interactive map not found. Run create_priority_map.py to generate it.")
            st.code("python src/create_priority_map.py", language="bash")
        
        st.markdown("---")
        
        # Intervention Recommendations
        st.markdown("### 💡 Recommended Interventions")
        
        st.info("""
        **Intervention Strategy:**
        Based on priority zones analysis, we recommend a combination of street trees, 
        green roofs, and pocket parks to maximize carbon sequestration and reduce urban heat.
        """)
        
        # Total investment summary
        total_row = rec_df[rec_df['Intervention'] == 'TOTAL']
        if not total_row.empty:
            total_cost = total_row['Cost (USD)'].values[0]
            total_carbon = total_row['Carbon (tCO₂/year)'].values[0]
            cost_per_ton = total_row['Cost per tCO₂'].values[0]
            
            col1, col2, col3 = st.columns(3)
            
            with col1:
                st.metric(
                    "💰 Total Investment",
                    f"${total_cost/1e6:.1f}M",
                    "Complete implementation"
                )
            
            with col2:
                st.metric(
                    "🌳 Carbon Benefit",
                    f"{total_carbon:,.0f} tCO₂/yr",
                    "Annual sequestration"
                )
            
            with col3:
                st.metric(
                    "💵 Cost Efficiency",
                    f"${cost_per_ton:,.0f}/tCO₂",
                    "Per ton carbon"
                )
        
        st.markdown("---")
        
        # Intervention breakdown
        st.markdown("### 🛠️ Intervention Breakdown")
        
        # Filter out TOTAL row for detailed view
        interventions = rec_df[rec_df['Intervention'] != 'TOTAL'].copy()
        
        # Create columns for each intervention
        cols = st.columns(3)
        
        for idx, (_, row) in enumerate(interventions.iterrows()):
            with cols[idx]:
                st.markdown(f"#### {row['Intervention']}")
                st.markdown(f"**Quantity:** {row['Quantity']}")
                st.markdown(f"**Cost:** ${row['Cost (USD)']:,.0f}")
                st.markdown(f"**Carbon:** {row['Carbon (tCO₂/year)']:,.0f} tCO₂/yr")
                st.markdown(f"**Efficiency:** ${row['Cost per tCO₂']:,.0f}/tCO₂")
        
        # Cost-benefit comparison
        st.markdown("### 📊 Cost-Benefit Analysis")
        
        col1, col2 = st.columns(2)
        
        with col1:
            fig = px.bar(
                interventions,
                x='Intervention',
                y='Cost (USD)',
                title='Investment Required',
                color='Intervention',
                text='Cost (USD)'
            )
            fig.update_traces(texttemplate='$%{text:.2s}', textposition='outside')
            fig.update_layout(
                showlegend=False,
                yaxis_title='Cost (USD)',
                xaxis_title=''
            )
            st.plotly_chart(fig, use_container_width=True)
        
        with col2:
            fig = px.bar(
                interventions,
                x='Intervention',
                y='Carbon (tCO₂/year)',
                title='Carbon Benefit',
                color='Intervention',
                text='Carbon (tCO₂/year)'
            )
            fig.update_traces(texttemplate='%{text:,.0f} tCO₂', textposition='outside')
            fig.update_layout(
                showlegend=False,
                yaxis_title='Carbon (tCO₂/year)',
                xaxis_title=''
            )
            st.plotly_chart(fig, use_container_width=True)
        
       
        
        # Expected Impacts
        st.markdown("### 📈 Expected Impacts")
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.markdown("""
            **Environmental Benefits:**
            - 🌡️ Reduce urban heat island by 2-4°C
            - 🌳 Increase carbon sequestration by 20%
            - 💧 Improve stormwater management
            - 🦋 Enhance urban biodiversity
            """)
        
        with col2:
            st.markdown("""
            **Social Benefits:**
            - 🏃 Improved public health and air quality
            - 🏘️ Enhanced property values (3-7% increase)
            - 🤝 Increased community engagement
            - 😊 Better quality of life for residents
            """)
    
    else:
        st.error("Priority zones data not found. Please run priority_zones.py first.")
        st.code("python src/priority_zones.py", language="bash")

# ==============================================================================
# PAGE 5: SPATIAL MAPS
# ==============================================================================

elif page == "🗺️ Spatial Maps":
    st.markdown('<p class="sub-header">Spatial Analysis Maps</p>', unsafe_allow_html=True)
    
    st.info("📍 Interactive maps showing land cover predictions and carbon sequestration across Manhattan & Brooklyn")
    
    # Check for visualizations
    viz_path = OUTPUTS_DIR / 'analysis'
    
    if viz_path.exists():
        # Model comparison
        comparison_img = viz_path / 'model_vs_worldcover.png'
        if comparison_img.exists():
            st.markdown("### 🔍 Model vs WorldCover Comparison")
            st.image(str(comparison_img), use_container_width=True)
        
        # Carbon analysis
        carbon_img = viz_path / 'carbon_analysis.png'
        if carbon_img.exists():
            st.markdown("### 🌳 Carbon Sequestration Analysis")
            st.image(str(carbon_img), use_container_width=True)
    
    else:
        st.warning("Visualization images not found. Please run the analysis scripts first.")
    
    # Technical details
    with st.expander("🔧 Technical Details"):
        st.markdown("""
        **Spatial Resolution:**
        - Pixel size: ~682 m² (0.068 ha)
        - Study area: ~1,480,000 pixels
        - Total area: ~100,000 hectares
        
        **Coordinate System:**
        - CRS: EPSG:4326 (WGS84)
        - Latitude range: 40.57° to 40.92° N
        - Longitude range: -74.05° to -73.70° W
        """)

# ==============================================================================
# PAGE 6: METHODOLOGY
# ==============================================================================

elif page == "📚 Methodology":
    st.markdown('<p class="sub-header">Methodology & Technical Details</p>', unsafe_allow_html=True)
    
    # Model Architecture
    st.markdown("### 🏗️ Model Architecture")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("""
        **U-Net with ResNet18 Encoder**
        
        - **Input**: 5 channels (256×256 pixels)
          - Blue, Green, Red, NIR, NDVI
        - **Encoder**: ResNet18 (pretrained=None)
        - **Decoder**: Symmetric upsampling
        - **Output**: 4 classes
          - Vegetation, Water, Built-up, Bare/Open
        - **Parameters**: 14.3M
        """)
    
    with col2:
        st.markdown("""
        **Training Configuration**
        
        - **Loss Function**: Focal Loss
          - Alpha: [0.5, 1.5, 1.5, 2.0]
          - Gamma: 2
        - **Optimizer**: Adam (lr=1e-4)
        - **Batch Size**: 8
        - **Epochs**: 40
        - **Data Augmentation**: 
          - HorizontalFlip, VerticalFlip
          - RandomRotate90, ShiftScaleRotate
        """)
    
    # Dataset
    st.markdown("### 📊 Dataset")
    
    dataset_data = {
        'Split': ['Training', 'Validation', 'Test', 'Total'],
        'Tiles': [166, 35, 37, 238],
        'Percentage': ['70%', '15%', '15%', '100%']
    }
    dataset_df = pd.DataFrame(dataset_data)
    
    col1, col2 = st.columns([1, 2])
    
    with col1:
        st.dataframe(dataset_df, hide_index=True, use_container_width=True)
    
    with col2:
        st.markdown("""
        **Tile Generation:**
        - Size: 256×256 pixels
        - Overlap: 192 pixels (75%)
        - Source: Landsat 9 (30m resolution)
        - Labels: ESA WorldCover reclassified to 4 classes
        
        **Class Distribution (Training):**
        - Built-up: 55.55%
        - Vegetation: 24.29%
        - Water: 19.63%
        - Bare/Open: 0.52%
        """)
    
    # Carbon Calculation
    st.markdown("### 🌳 Carbon Sequestration Methodology")
    
    st.markdown("""
    Carbon sequestration is calculated based on vegetation density derived from NDVI:
    
    **Formula:**
```
    Carbon (tCO₂/year) = Area (ha) × Sequestration Rate (tCO₂/ha/year)
```
    
    **Sequestration Rates:**
    - Dense Vegetation (NDVI ≥ 0.6): 10 tCO₂/ha/year
    - Moderate Vegetation (0.3 ≤ NDVI < 0.6): 5 tCO₂/ha/year
    - Sparse Vegetation (0.1 ≤ NDVI < 0.3): 2 tCO₂/ha/year
    
    **Pixel Area Calculation:**
    - Pixel size in degrees converted to meters using NYC latitude (~40.7°N)
    - 1° latitude ≈ 111,320 meters
    - 1° longitude ≈ 111,320 × cos(40.7°) ≈ 85,000 meters
    - Pixel area ≈ 682 m² ≈ 0.068 hectares
    """)
    
    # Priority Zones Methodology
    st.markdown("### 🎯 Priority Zones Methodology")
    
    st.markdown("""
    Priority zones are identified using a weighted scoring system based on three factors:
    
    **Scoring Components:**
    - **Heat Intensity (30%)**: From Land Surface Temperature (LST)
      - Extreme heat (>45°C): 100 points
      - High heat (35-45°C): 75 points
      - Moderate (25-35°C): 50 points
      - Comfortable (<25°C): 25 points
    
    - **Vegetation Coverage (40%)**: From NDVI
      - No vegetation (NDVI < 0.1): 100 points
      - Sparse (0.1-0.3): 75 points
      - Moderate (0.3-0.6): 40 points
      - Dense (>0.6): 10 points
    
    - **Built-up Density (30%)**: From land cover classification
      - Built-up areas: 100 points
      - Bare/Open: 80 points
      - Vegetation: 20 points
      - Water: 0 points (not applicable)
    
    **Priority Levels:**
    - Critical (80-100): Immediate action required
    - High (60-80): Year 1-2 implementation
    - Moderate (40-60): Year 2-4 implementation
    - Low (20-40): Year 4+ implementation
    """)
    
    # Data Sources
    st.markdown("### 📡 Data Sources")
    
    sources_data = {
        'Dataset': ['Landsat 9', 'ESA WorldCover', 'Study Area Bounds'],
        'Source': ['USGS/NASA', 'European Space Agency', 'Manual definition'],
        'Resolution': ['30m', '10m (resampled to 30m)', 'N/A'],
        'Purpose': ['Multispectral imagery + NDVI + LST', 'Training labels & validation', 'Geographic extent']
    }
    sources_df = pd.DataFrame(sources_data)
    
    st.dataframe(sources_df, hide_index=True, use_container_width=True)
    
    # Limitations
    st.markdown("### ⚠️ Limitations & Future Work")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("""
        **Current Limitations:**
        - Urban bias in predictions (+10% built-up)
        - Limited training data (238 tiles)
        - Struggles with rare classes (bare/open)
        - Conservative vegetation estimates (-3.5%)
        - Single season imagery (summer 2024)
        """)
    
    with col2:
        st.markdown("""
        **Future Improvements:**
        - Expand to all 5 NYC boroughs
        - Increase training data (500+ tiles)
        - Multi-temporal analysis (seasonal)
        - Fine-tune with local ground truth
        - Integration with urban heat island data
        - Real-time monitoring dashboard
        """)

# Footer
st.markdown("---")
st.markdown("""
<div style='text-align: center; color: #666; padding: 1rem;'>
    <p>🌳 NYC Urban Sustainability Dashboard | Machine Learning for Environmental Analysis</p>
    <p>Built with Streamlit • Data from Landsat 9 & ESA WorldCover</p>
    <p><a href="https://github.com/symtons/Manhattan-Brooklyn-urban-sustainability" target="_blank">View on GitHub</a></p>
</div>
""", unsafe_allow_html=True)