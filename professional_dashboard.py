import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import numpy as np
from datetime import datetime, timedelta
import warnings
warnings.filterwarnings('ignore')

# Page configuration
st.set_page_config(
    page_title="Financial Analytics Dashboard",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# Professional CSS styling
st.markdown("""
<style>
    /* Hide sidebar */
    .css-1d391kg {display: none;}
    .css-1rs6os {display: none;}
    
    /* Main styling */
    .main-header {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: white;
        padding: 2rem 0;
        text-align: center;
        border-radius: 15px;
        margin-bottom: 2rem;
        box-shadow: 0 10px 30px rgba(102, 126, 234, 0.3);
    }
    
    .main-header h1 {
        color: white;
        font-size: 2.5rem;
        font-weight: 700;
        margin: 0;
    }
    

    
    /* Card styling */
    .metric-card {
        background: white;
        padding: 1.5rem;
        border-radius: 15px;
        box-shadow: 0 8px 25px rgba(0, 0, 0, 0.1);
        border-left: 5px solid #667eea;
        margin: 1rem 0;
        transition: all 0.3s ease;
        height: 160px;
        display: flex;
        flex-direction: column;
        justify-content: flex-start;
    }
    
    .metric-card:hover {
        transform: translateY(-5px);
        box-shadow: 0 15px 35px rgba(0, 0, 0, 0.15);
    }
    
    .metric-card.primary {
        border-left-color: #667eea;
        background: linear-gradient(135deg, #f8f9ff 0%, #ffffff 100%);
    }
    
    .metric-card.success {
        border-left-color: #4CAF50;
        background: linear-gradient(135deg, #f8fff8 0%, #ffffff 100%);
    }
    
    .metric-card.info {
        border-left-color: #2196F3;
        background: linear-gradient(135deg, #f8fcff 0%, #ffffff 100%);
    }
    
    .metric-card.warning {
        border-left-color: #FF9800;
        background: linear-gradient(135deg, #fffbf8 0%, #ffffff 100%);
    }
    
    .metric-title {
        font-size: 0.9rem;
        color: #64748b;
        font-weight: 600;
        margin: 0;
        text-transform: uppercase;
        letter-spacing: 0.5px;
    }
    
    .metric-value {
        font-size: 2rem;
        font-weight: 700;
        color: #1e293b;
        margin: 0.5rem 0;
        line-height: 1;
    }
    
    .metric-subtitle {
        font-size: 0.8rem;
        color: #64748b;
        margin: 0;
    }
    
    .breakdown-item {
        font-size: 1.1rem;
        font-weight: 700;
        color: #1e293b;
        margin: 0.3rem 0;
        line-height: 1.3;
    }
    
    .breakdown-count {
        font-size: 0.8rem;
        color: #64748b;
        margin-top: 0.5rem;
        font-weight: 500;
    }
    
    .section-header {
        background: linear-gradient(135deg, #f1f5f9 0%, #e2e8f0 100%);
        padding: 1rem 1.5rem;
        border-radius: 10px;
        border-left: 4px solid #667eea;
        margin: 2rem 0 0.5rem 0;
    }
    
    .section-header h3 {
        margin: 0;
        color: #1e293b;
        font-weight: 600;
        font-size: 1.2rem;
    }
    
    .chart-container {
        background: white;
        padding: 1.5rem;
        border-radius: 15px;
        box-shadow: 0 8px 25px rgba(0, 0, 0, 0.1);
        margin: 0.5rem 0;
    }
    
    /* Growth indicators */
    .growth-positive {
        color: #16a34a;
        font-weight: 600;
    }
    
    .growth-negative {
        color: #dc2626;
        font-weight: 600;
    }
    
    .growth-neutral {
        color: #64748b;
        font-weight: 600;
    }
    
    /* Responsive design */
    @media (max-width: 768px) {
        .metric-card {
            height: auto;
            min-height: 120px;
        }
        
        .metric-value {
            font-size: 1.5rem;
        }
        
        .main-header h1 {
            font-size: 2rem;
        }
    }
</style>
""", unsafe_allow_html=True)

@st.cache_data
def load_data():
    """Load all data files - Sample_data_N now contains both Actual and Plan"""
    data = {}
    
    try:
        data['sample_data'] = pd.read_csv('Sample_data_N.csv')
        data['sample_data']['DATE'] = pd.to_datetime(data['sample_data']['DATE'], format='%d-%m-%Y')
        data['sample_data'] = data['sample_data'].dropna()
        
        # Add year and month columns for analysis
        data['sample_data']['Year'] = data['sample_data']['DATE'].dt.year
        data['sample_data']['Month'] = data['sample_data']['DATE'].dt.month
        data['sample_data']['YearMonth'] = data['sample_data']['DATE'].dt.to_period('M')
    except Exception as e:
        st.error(f"Error loading Sample_data_N.csv: {e}")
        data['sample_data'] = pd.DataFrame()
    
    try:
        # Future plan data for forecasting
        data['future_plan_data'] = pd.read_csv('Plan Number.csv')
        data['future_plan_data']['DATE'] = pd.to_datetime(data['future_plan_data']['DATE'], format='%d-%m-%Y')
        data['future_plan_data'] = data['future_plan_data'].dropna()
        
        # Add year and month columns for analysis
        data['future_plan_data']['Year'] = data['future_plan_data']['DATE'].dt.year
        data['future_plan_data']['Month'] = data['future_plan_data']['DATE'].dt.month
        data['future_plan_data']['YearMonth'] = data['future_plan_data']['DATE'].dt.to_period('M')
    except Exception as e:
        st.error(f"Error loading Plan Number.csv: {e}")
        data['future_plan_data'] = pd.DataFrame()
    
    return data

def calculate_growth_rate(data, value_col, period_col):
    """Calculate growth rate for given period"""
    if data.empty:
        return 0
    
    period_totals = data.groupby(period_col)[value_col].sum().sort_index()
    if len(period_totals) < 2:
        return 0
    
    growth_rates = period_totals.pct_change().dropna()
    return growth_rates.mean() * 100 if not growth_rates.empty else 0

def format_growth_rate(rate):
    """Format growth rate with appropriate styling"""
    if rate > 0:
        return f'<span class="growth-positive">+{rate:.1f}%</span>'
    elif rate < 0:
        return f'<span class="growth-negative">{rate:.1f}%</span>'
    else:
        return f'<span class="growth-neutral">{rate:.1f}%</span>'

def create_metric_card(title, value, subtitle="", card_type="primary"):
    """Create a professional metric card"""
    return f"""
    <div class="metric-card {card_type}">
        <div class="metric-title">{title}</div>
        <div class="metric-value">{value}</div>
        <div class="metric-subtitle" style="line-height: 1.4;">{subtitle}</div>
    </div>
    """

def data_overview_page(data):
    """Create the Data Overview page - Only Actual and Plan information"""
    
    if data['sample_data'].empty:
        st.error("❌ Sample data not available")
        return
    
    # Section 1: All 6 Actual Performance Metrics in one single row
    st.markdown('<div class="section-header"><h3>📊 Actual Performance Metrics</h3></div>', unsafe_allow_html=True)
    
    # Single row - 6 cards
    col1, col2, col3, col4, col5, col6 = st.columns(6)
    
    with col1:
        total_actual = data['sample_data']['Actual'].sum()
        st.markdown(create_metric_card(
            "Total Actual", 
            f"${total_actual:,.0f}", 
            "Across All Profiles",
            "primary"
        ), unsafe_allow_html=True)
    
    with col2:
        profile_totals = data['sample_data'].groupby('Profile')['Actual'].sum().sort_values(ascending=False)
        profile_count = len(profile_totals)
        
        # Create profile breakdown text with names first
        profile_breakdown = ""
        for profile, total in profile_totals.items():
            profile_breakdown += f'<div class="breakdown-item">{profile}: ${total:,.0f}</div>'
        profile_breakdown += f'<div class="breakdown-count">Count: {profile_count} Profiles</div>'
        
        st.markdown(create_metric_card(
            "Total Actual at Profile Level", 
            "", 
            profile_breakdown,
            "success"
        ), unsafe_allow_html=True)
    
    with col3:
        line_item_totals = data['sample_data'].groupby('Line_Item')['Actual'].sum().sort_values(ascending=False)
        line_item_count = len(line_item_totals)
        
        # Create line item breakdown text with names first
        line_item_breakdown = ""
        for line_item, total in line_item_totals.items():
            line_item_breakdown += f'<div class="breakdown-item">{line_item}: ${total:,.0f}</div>'
        line_item_breakdown += f'<div class="breakdown-count">Count: {line_item_count} Line Items</div>'
        
        st.markdown(create_metric_card(
            "Total Actual at Line Item", 
            "", 
            line_item_breakdown,
            "info"
        ), unsafe_allow_html=True)
    
    with col4:
        # Calculate year-over-year growth
        yearly_growth = calculate_growth_rate(data['sample_data'], 'Actual', 'Year')
        st.markdown(create_metric_card(
            "Average YOY Growth", 
            format_growth_rate(yearly_growth), 
            "Year Level Growth",
            "warning"
        ), unsafe_allow_html=True)
    
    with col5:
        monthly_growth = calculate_growth_rate(data['sample_data'], 'Actual', 'YearMonth')
        st.markdown(create_metric_card(
            "Average MOM Growth", 
            format_growth_rate(monthly_growth), 
            "Month Level Growth",
            "primary"
        ), unsafe_allow_html=True)
    
    with col6:
        # Performance consistency (coefficient of variation)
        monthly_totals = data['sample_data'].groupby('YearMonth')['Actual'].sum()
        cv = (monthly_totals.std() / monthly_totals.mean() * 100) if not monthly_totals.empty else 0
        consistency_label = "High" if cv < 15 else "Medium" if cv < 30 else "Low"
        st.markdown(create_metric_card(
            "Performance Consistency", 
            f"{consistency_label}", 
            f"Coefficient of Variation: {cv:.1f}%",
            "info"
        ), unsafe_allow_html=True)
    
    # Section 2: Plan Performance Metrics (using Plan column from Sample_data_N)
    st.markdown('<div class="section-header"><h3>🎯 Plan Performance Metrics</h3></div>', unsafe_allow_html=True)
    
    # Single row - 6 cards (same structure as Actual Performance Metrics)
    col1, col2, col3, col4, col5, col6 = st.columns(6)
    
    with col1:
        total_plan = data['sample_data']['Plan'].sum()
        st.markdown(create_metric_card(
            "Total Plan", 
            f"${total_plan:,.0f}", 
            "Historical Plan Total",
            "primary"
        ), unsafe_allow_html=True)
    
    with col2:
        # Total level variance
        total_actual = data['sample_data']['Actual'].sum()
        total_variance = ((total_actual - total_plan) / total_plan * 100) if total_plan > 0 else 0
        variance_label = "Above Plan" if total_variance > 0 else "Below Plan" if total_variance < 0 else "On Target"
        st.markdown(create_metric_card(
            "Total Level Variance", 
            format_growth_rate(total_variance), 
            f"Actual vs Plan: {variance_label}",
            "success" if total_variance >= 0 else "warning"
        ), unsafe_allow_html=True)
    
    with col3:
        # Profile level variance breakdown
        profile_variances = []
        profile_variance_text = ""
        for profile in data['sample_data']['Profile'].unique():
            profile_data = data['sample_data'][data['sample_data']['Profile'] == profile]
            profile_actual = profile_data['Actual'].sum()
            profile_plan = profile_data['Plan'].sum()
            
            if profile_plan > 0:
                variance_pct = ((profile_actual - profile_plan) / profile_plan * 100)
                profile_variances.append((profile, variance_pct))
                profile_variance_text += f'<div class="breakdown-item">{profile}: {variance_pct:+.1f}%</div>'
        
        profile_variance_text += f'<div class="breakdown-count">Profile Level Variance</div>'
        
        st.markdown(create_metric_card(
            "Profile Level Variance", 
            "", 
            profile_variance_text,
            "info"
        ), unsafe_allow_html=True)
    
    with col4:
        # Line Item level variance breakdown
        line_item_variances = []
        line_item_variance_text = ""
        for line_item in data['sample_data']['Line_Item'].unique():
            line_item_data = data['sample_data'][data['sample_data']['Line_Item'] == line_item]
            line_item_actual = line_item_data['Actual'].sum()
            line_item_plan = line_item_data['Plan'].sum()
            
            if line_item_plan > 0:
                variance_pct = ((line_item_actual - line_item_plan) / line_item_plan * 100)
                line_item_variances.append((line_item, variance_pct))
                line_item_variance_text += f'<div class="breakdown-item">{line_item}: {variance_pct:+.1f}%</div>'
        
        line_item_variance_text += f'<div class="breakdown-count">Line Item Level Variance</div>'
        
        st.markdown(create_metric_card(
            "Line Item Level Variance", 
            "", 
            line_item_variance_text,
            "warning"
        ), unsafe_allow_html=True)
    
    with col5:
        # Average variance for latest year at total level
        latest_year = data['sample_data']['Year'].max()
        latest_year_data = data['sample_data'][data['sample_data']['Year'] == latest_year]
        
        if not latest_year_data.empty:
            # Calculate monthly variances for the latest year
            monthly_variances = []
            for month in latest_year_data['YearMonth'].unique():
                month_data = latest_year_data[latest_year_data['YearMonth'] == month]
                month_actual = month_data['Actual'].sum()
                month_plan = month_data['Plan'].sum()
                
                if month_plan > 0:
                    variance = ((month_actual - month_plan) / month_plan * 100)
                    monthly_variances.append(variance)
            
            avg_yearly_variance = np.mean(monthly_variances) if monthly_variances else 0
        else:
            avg_yearly_variance = 0
        
        st.markdown(create_metric_card(
            "Average Variance (Latest Year)", 
            format_growth_rate(avg_yearly_variance), 
            f"Total Level - {latest_year}",
            "primary"
        ), unsafe_allow_html=True)
    
    with col6:
        # Average monthly variance at total level (across all periods)
        monthly_variances_all = []
        for month in data['sample_data']['YearMonth'].unique():
            month_data = data['sample_data'][data['sample_data']['YearMonth'] == month]
            month_actual = month_data['Actual'].sum()
            month_plan = month_data['Plan'].sum()
            
            if month_plan > 0:
                variance = ((month_actual - month_plan) / month_plan * 100)
                monthly_variances_all.append(variance)
        
        avg_monthly_variance = np.mean(monthly_variances_all) if monthly_variances_all else 0
        
        st.markdown(create_metric_card(
            "Average Monthly Variance", 
            format_growth_rate(avg_monthly_variance), 
            "Total Level - All Periods",
            "success"
        ), unsafe_allow_html=True)
    
    
    # Section 3: Detailed Analysis Charts - 4 Line Charts in Single Row
    st.markdown('<div class="section-header"><h3>📊 Detailed Performance Analysis</h3></div>', unsafe_allow_html=True)
    
    # Create four columns for charts
    chart_col1, chart_col2, chart_col3, chart_col4 = st.columns(4)
    
    with chart_col1:
        st.markdown('<div class="chart-container">', unsafe_allow_html=True)
        
        # Total level line chart
        monthly_actual = data['sample_data'].groupby('YearMonth')['Actual'].sum().reset_index()
        monthly_plan = data['sample_data'].groupby('YearMonth')['Plan'].sum().reset_index()
        monthly_actual['YearMonth'] = monthly_actual['YearMonth'].astype(str)
        monthly_plan['YearMonth'] = monthly_plan['YearMonth'].astype(str)
        
        fig1 = go.Figure()
        fig1.add_trace(go.Scatter(x=monthly_actual['YearMonth'], y=monthly_actual['Actual'],
                                 mode='lines+markers', name='Actual', 
                                 line=dict(color='#667eea', width=3)))
        fig1.add_trace(go.Scatter(x=monthly_plan['YearMonth'], y=monthly_plan['Plan'],
                                 mode='lines+markers', name='Plan', 
                                 line=dict(color='#4CAF50', width=3, dash='dash')))
        
        fig1.update_layout(
            title='📊 Total Level Performance',
            template='plotly_white',
            height=350,
            title_font_size=14,
            title_font_color='#1e293b',
            xaxis_title="Month",
            yaxis_title="Amount ($)",
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="center", x=0.5)
        )
        st.plotly_chart(fig1, use_container_width=True)
        st.markdown('</div>', unsafe_allow_html=True)
    
    with chart_col2:
        st.markdown('<div class="chart-container">', unsafe_allow_html=True)
        
        # Profile level line chart
        profile_monthly_data = []
        for profile in data['sample_data']['Profile'].unique():
            profile_data = data['sample_data'][data['sample_data']['Profile'] == profile]
            profile_monthly = profile_data.groupby('YearMonth')['Actual'].sum().reset_index()
            profile_monthly['Profile'] = profile
            profile_monthly['YearMonth'] = profile_monthly['YearMonth'].astype(str)
            profile_monthly_data.append(profile_monthly)
        
        if profile_monthly_data:
            combined_profile_data = pd.concat(profile_monthly_data, ignore_index=True)
            
            fig2 = px.line(combined_profile_data, x='YearMonth', y='Actual', color='Profile',
                          title='🏢 All Profiles Performance',
                          template='plotly_white')
            fig2.update_traces(line=dict(width=3))
            fig2.update_layout(
                height=350,
                title_font_size=14,
                title_font_color='#1e293b',
                xaxis_title="Month",
                yaxis_title="Actual ($)",
                legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="center", x=0.5)
            )
            st.plotly_chart(fig2, use_container_width=True)
        
        st.markdown('</div>', unsafe_allow_html=True)
    
    with chart_col3:
        st.markdown('<div class="chart-container">', unsafe_allow_html=True)
        
        # Line Item level line chart
        line_item_monthly_data = []
        for line_item in data['sample_data']['Line_Item'].unique():
            line_item_data = data['sample_data'][data['sample_data']['Line_Item'] == line_item]
            line_item_monthly = line_item_data.groupby('YearMonth')['Actual'].sum().reset_index()
            line_item_monthly['Line_Item'] = line_item
            line_item_monthly['YearMonth'] = line_item_monthly['YearMonth'].astype(str)
            line_item_monthly_data.append(line_item_monthly)
        
        if line_item_monthly_data:
            combined_line_item_data = pd.concat(line_item_monthly_data, ignore_index=True)
            
            fig3 = px.line(combined_line_item_data, x='YearMonth', y='Actual', color='Line_Item',
                          title='📋 All Line Items Performance',
                          template='plotly_white')
            fig3.update_traces(line=dict(width=3))
            fig3.update_layout(
                height=350,
                title_font_size=14,
                title_font_color='#1e293b',
                xaxis_title="Month",
                yaxis_title="Actual ($)",
                legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="center", x=0.5)
            )
            st.plotly_chart(fig3, use_container_width=True)
        
        st.markdown('</div>', unsafe_allow_html=True)
    
    with chart_col4:
        st.markdown('<div class="chart-container">', unsafe_allow_html=True)
        
        # Lineup level line chart
        lineup_monthly_data = []
        for lineup in data['sample_data']['Lineup'].unique():
            lineup_data = data['sample_data'][data['sample_data']['Lineup'] == lineup]
            lineup_monthly = lineup_data.groupby('YearMonth')['Actual'].sum().reset_index()
            lineup_monthly['Lineup'] = lineup
            lineup_monthly['YearMonth'] = lineup_monthly['YearMonth'].astype(str)
            lineup_monthly_data.append(lineup_monthly)
        
        if lineup_monthly_data:
            combined_lineup_data = pd.concat(lineup_monthly_data, ignore_index=True)
            
            fig4 = px.line(combined_lineup_data, x='YearMonth', y='Actual', color='Lineup',
                          title='🎯 All Lineups Performance',
                          template='plotly_white')
            fig4.update_traces(line=dict(width=3))
            fig4.update_layout(
                height=350,
                title_font_size=14,
                title_font_color='#1e293b',
                xaxis_title="Month",
                yaxis_title="Actual ($)",
                legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="center", x=0.5)
            )
            st.plotly_chart(fig4, use_container_width=True)
        
        st.markdown('</div>', unsafe_allow_html=True)
    
    # Section 4: Performance Summary Table
    st.markdown('<div class="section-header"><h3>📋 Performance Summary by Profile</h3></div>', unsafe_allow_html=True)
    
    # Create summary table with both Actual and Plan data from Sample_data_N
    summary_data = []
    for profile in data['sample_data']['Profile'].unique():
        profile_data = data['sample_data'][data['sample_data']['Profile'] == profile]
        
        total_actual = profile_data['Actual'].sum()
        total_plan = profile_data['Plan'].sum()
        line_items = profile_data['Line_Item'].nunique()
        avg_monthly_actual = profile_data.groupby('YearMonth')['Actual'].sum().mean()
        avg_monthly_plan = profile_data.groupby('YearMonth')['Plan'].sum().mean()
        actual_growth_rate = calculate_growth_rate(profile_data, 'Actual', 'YearMonth')
        plan_growth_rate = calculate_growth_rate(profile_data, 'Plan', 'YearMonth')
        
        variance_pct = ((total_actual - total_plan) / total_plan * 100) if total_plan > 0 else 0
        
        summary_data.append({
            'Profile': profile,
            'Total Actual': f"${total_actual:,.0f}",
            'Total Plan': f"${total_plan:,.0f}",
            'Variance': f"{variance_pct:+.1f}%",
            'Line Items': line_items,
            'Avg Monthly Actual': f"${avg_monthly_actual:,.0f}",
            'Avg Monthly Plan': f"${avg_monthly_plan:,.0f}",
            'Actual Growth Rate': f"{actual_growth_rate:.1f}%"
        })
    
    summary_df = pd.DataFrame(summary_data)
    st.dataframe(summary_df, use_container_width=True, hide_index=True)

def forecast_page(data):
    """Create the Forecast page with Univariate and Multivariate forecasting"""
    if data['sample_data'].empty:
        st.error("❌ Sample data not available for forecasting")
        return
    
    st.markdown('<div class="section-header"><h3>🔮 Forecast Analysis - Next 12 Months</h3></div>', unsafe_allow_html=True)
    
    # Forecast Controls
    col1, col2, col3 = st.columns(3)
    
    with col1:
        available_lineups = data['sample_data']['Lineup'].unique()
        selected_lineup = st.selectbox("Select Lineup", available_lineups)
    
    with col2:
        forecast_type = st.selectbox("Forecast Method", 
                                   ["Univariate (Actual Only)", "Multivariate (All Parameters)"])
    
    with col3:
        forecast_months = st.selectbox("Forecast Horizon", [6, 12, 18, 24], index=1)
    
    if st.button("🚀 Generate Forecast", type="primary"):
        with st.spinner("🔄 Generating forecast..."):
            lineup_data = data['sample_data'][data['sample_data']['Lineup'] == selected_lineup].copy()
            lineup_data = lineup_data.sort_values('DATE')
            
            if len(lineup_data) < 12:
                st.error(f"❌ Insufficient data for lineup {selected_lineup}")
                return
            
            # Use enhanced forecasting
            from enhanced_forecasting import run_enhanced_forecasting
            
            # Generate forecast using enhanced module
            forecast_method = "univariate" if forecast_type == "Univariate (Actual Only)" else "multivariate"
            results = run_enhanced_forecasting(selected_lineup, forecast_method, forecast_months)
            
            if results and forecast_method in results:
                result_data = results[forecast_method]
                model_info = result_data['model']
                forecast_info = result_data['forecast']
                
                st.success(f"✅ {forecast_type} forecast generated for {selected_lineup}")
                
                # Display model performance metrics
                col1, col2, col3, col4, col5 = st.columns(5)
                with col1:
                    st.metric("MAPE", f"{model_info['mape']:.2f}%")
                with col2:
                    st.metric("MAE", f"{model_info['mae']:.2f}")
                with col3:
                    st.metric("R² Score", f"{model_info['r2']:.4f}")
                with col4:
                    if 'forecast_bias' in model_info:
                        st.metric("Forecast Bias", f"{model_info['forecast_bias']:.2f}")
                    else:
                        st.metric("Forecast Bias", "N/A")
                with col5:
                    if 'tracking_signal' in model_info:
                        st.metric("Tracking Signal", f"{model_info['tracking_signal']:.4f}")
                    else:
                        st.metric("Tracking Signal", "N/A")
                
                if forecast_info:
                    # Create comprehensive chart with test period
                    chart_col1, chart_col2 = st.columns([2, 1])
                    
                    with chart_col1:
                        fig = go.Figure()
                        
                        # Historical data - show as one continuous line
                        fig.add_trace(go.Scatter(
                            x=lineup_data['DATE'], 
                            y=lineup_data['Actual'],
                            mode='lines+markers', 
                            name='Historical Actual',
                            line=dict(color='#667eea', width=3)
                        ))
                        
                        # Test period predictions (if available)
                        if 'test_analysis' in model_info:
                            fig.add_trace(go.Scatter(
                                x=model_info['test_analysis']['Date'], 
                                y=model_info['test_analysis']['Predicted'],
                                mode='lines+markers', 
                                name='Test Period (Predicted)',
                                line=dict(color='#2196F3', width=3, dash='dash')
                            ))
                        
                        # Future forecast
                        fig.add_trace(go.Scatter(
                            x=forecast_info['dates'], 
                            y=forecast_info['forecasts'],
                            mode='lines+markers', 
                            name=f'Future Forecast ({forecast_info["method"]})',
                            line=dict(color='#FF9800', width=3, dash='dot')
                        ))
                        
                        # Connection line
                        if len(lineup_data) > 0:
                            fig.add_trace(go.Scatter(
                                x=[lineup_data['DATE'].iloc[-1], forecast_info['dates'][0]], 
                                y=[lineup_data['Actual'].iloc[-1], forecast_info['forecasts'][0]],
                                mode='lines',
                                line=dict(color='#FF9800', width=2, dash='dot'),
                                showlegend=False
                            ))
                        
                        fig.update_layout(
                            title=f'📊 {forecast_type} Analysis for Lineup: {selected_lineup}',
                            template='plotly_white',
                            height=500,
                            xaxis_title="Date",
                            yaxis_title="Amount ($)",
                            hovermode='x unified',
                            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="center", x=0.5)
                        )
                        
                        st.plotly_chart(fig, use_container_width=True)
                    
                    with chart_col2:
                        # Test period accuracy table
                        if 'test_analysis' in model_info:
                            st.markdown("#### 📊 Test Period Accuracy")
                            
                            test_df = model_info['test_analysis'].copy()
                            test_df['Date'] = pd.to_datetime(test_df['Date']).dt.strftime('%Y-%m')
                            test_df['Actual'] = test_df['Actual'].apply(lambda x: f"{x:,.0f}")
                            test_df['Predicted'] = test_df['Predicted'].apply(lambda x: f"{x:,.0f}")
                            test_df['Error'] = test_df['Error'].apply(lambda x: f"{x:+.0f}")
                            test_df['Percentage_Error'] = test_df['Percentage_Error'].apply(lambda x: f"{x:.1f}%")
                            
                            # Display table
                            st.dataframe(
                                test_df[['Date', 'Actual', 'Predicted', 'Error', 'Percentage_Error']],
                                use_container_width=True,
                                hide_index=True,
                                column_config={
                                    'Date': 'Month',
                                    'Actual': 'Actual ($)',
                                    'Predicted': 'Predicted ($)',
                                    'Error': 'Error ($)',
                                    'Percentage_Error': 'Error %'
                                }
                            )
                        else:
                            st.info("📊 Test period analysis not available for this method")
                    
                    # Show feature importance for multivariate
                    if forecast_method == "multivariate" and 'radar_chart' in result_data:
                        st.markdown('<div class="section-header"><h3>🕸️ Feature Importance Analysis</h3></div>', unsafe_allow_html=True)
                        
                        col1, col2 = st.columns(2)
                        
                        with col1:
                            # Spider chart
                            if result_data['radar_chart']:
                                st.plotly_chart(result_data['radar_chart'], use_container_width=True)
                        
                        with col2:
                            # Category breakdown chart
                            if result_data['category_chart']:
                                st.plotly_chart(result_data['category_chart'], use_container_width=True)
                        
                        # Show top features table
                        st.markdown("#### 🔝 Top 10 Most Important Variables")
                        top_features_df = pd.DataFrame(
                            model_info['top_features'][:10],
                            columns=['Feature', 'Importance']
                        )
                        top_features_df['Importance'] = top_features_df['Importance'].apply(lambda x: f"{x:.4f}")
                        st.dataframe(top_features_df, use_container_width=True, hide_index=True)
                        
                        # Feature category breakdown
                        if 'category_breakdown' in result_data:
                            st.markdown("#### 📊 Feature Category Importance")
                            category_df = pd.DataFrame(
                                list(result_data['category_breakdown'].items()),
                                columns=['Category', 'Total Importance']
                            )
                            category_df['Total Importance'] = category_df['Total Importance'].apply(lambda x: f"{x:.4f}")
                            category_df = category_df.sort_values('Total Importance', ascending=False)
                            st.dataframe(category_df, use_container_width=True, hide_index=True)
                
                # Forecast summary table
                st.markdown("#### 📋 Forecast Details")
                forecast_df = pd.DataFrame({
                    'Month': [date.strftime('%B %Y') for date in forecast_info['dates']],
                    'Date': forecast_info['dates'],
                    'Forecast': [f"${val:,.0f}" for val in forecast_info['forecasts']]
                })
                st.dataframe(forecast_df, use_container_width=True, hide_index=True)
            
            else:
                st.error("❌ Failed to generate forecast")
            
            # External Variables Analysis - 8 charts in 2 rows
            # Load external data for analysis
            external_data = load_external_data()
            
            # First row - 4 charts
            ext_col1, ext_col2, ext_col3, ext_col4 = st.columns(4)
            
            with ext_col1:
                create_external_chart(external_data, 'fis_data', 'FIS Stock Price', 'Price')
            
            with ext_col2:
                create_external_chart(external_data, 'dow_banks', 'Dow Jones Banks', 'Price')
            
            with ext_col3:
                create_external_chart(external_data, 'nasdaq_tech', 'NASDAQ Tech', 'Price')
            
            with ext_col4:
                create_external_chart(external_data, 'sp500', 'S&P 500', 'Close')
            
            # Second row - 4 charts
            ext_col5, ext_col6, ext_col7, ext_col8 = st.columns(4)
            
            with ext_col5:
                create_external_chart(external_data, 'kbw_nasdaq', 'KBW FinTech', 'Price')
            
            with ext_col6:
                create_external_chart(external_data, 'fedfunds', 'Fed Funds Rate', 'Federal Fund Rate')
            
            with ext_col7:
                create_external_chart(external_data, 'unemployment', 'Unemployment Rate', 'Unemployment_Rate')
            
            with ext_col8:
                create_external_chart(external_data, 'cpi', 'Consumer Price Index', 'CPI')

@st.cache_data
def load_external_data():
    """Load external variables data for analysis"""
    external_data = {}
    
    # Load financial market data
    try:
        external_data['fis_data'] = pd.read_csv('FIS Historical Data.csv')
        external_data['fis_data']['Date'] = pd.to_datetime(external_data['fis_data']['Date'], format='%d-%m-%Y')
        external_data['fis_data']['Price'] = pd.to_numeric(external_data['fis_data']['Price'], errors='coerce')
    except:
        external_data['fis_data'] = pd.DataFrame()
    
    try:
        external_data['dow_banks'] = pd.read_csv('Dow Jones Banks Historical Data.csv')
        external_data['dow_banks']['Date'] = pd.to_datetime(external_data['dow_banks']['Date'], format='%d-%m-%Y')
        external_data['dow_banks']['Price'] = pd.to_numeric(external_data['dow_banks']['Price'], errors='coerce')
    except:
        external_data['dow_banks'] = pd.DataFrame()
    
    try:
        external_data['nasdaq_tech'] = pd.read_csv('NASDAQ 100 Technology Sector Historical Data.csv')
        external_data['nasdaq_tech']['Date'] = pd.to_datetime(external_data['nasdaq_tech']['Date'], format='%d-%m-%Y')
        external_data['nasdaq_tech']['Price'] = pd.to_numeric(external_data['nasdaq_tech']['Price'].str.replace(',', ''), errors='coerce')
    except:
        external_data['nasdaq_tech'] = pd.DataFrame()
    
    try:
        external_data['sp500'] = pd.read_csv('INDEX_US_S&P US_SPX.csv')
        external_data['sp500']['Date'] = external_data['sp500']['Date'].apply(lambda x: f"01-{x}")
        external_data['sp500']['Date'] = pd.to_datetime(external_data['sp500']['Date'], format='%d-%b-%y')
        external_data['sp500']['Close'] = pd.to_numeric(external_data['sp500']['Close'].astype(str).str.replace(',', ''), errors='coerce')
    except:
        external_data['sp500'] = pd.DataFrame()
    
    try:
        external_data['kbw_nasdaq'] = pd.read_csv('KBW Nasdaq Financial Technology Historical Data.csv')
        external_data['kbw_nasdaq']['Date'] = pd.to_datetime(external_data['kbw_nasdaq']['Date'], format='%d-%m-%Y')
        external_data['kbw_nasdaq']['Price'] = pd.to_numeric(external_data['kbw_nasdaq']['Price'].str.replace(',', ''), errors='coerce')
    except:
        external_data['kbw_nasdaq'] = pd.DataFrame()
    
    # Load economic data
    try:
        external_data['fedfunds'] = pd.read_excel('FEDFUNDS.xlsx')
        external_data['fedfunds']['Date'] = pd.to_datetime(external_data['fedfunds']['Date'])
    except:
        external_data['fedfunds'] = pd.DataFrame()
    
    try:
        external_data['unemployment'] = pd.read_excel('Unemployment Rate.xlsx', sheet_name='Monthly')
        external_data['unemployment']['Date'] = pd.to_datetime(external_data['unemployment']['Date'])
        if 'Unemployment Rate' in external_data['unemployment'].columns:
            external_data['unemployment'] = external_data['unemployment'].rename(columns={'Unemployment Rate': 'Unemployment_Rate'})
    except:
        external_data['unemployment'] = pd.DataFrame()
    
    try:
        external_data['cpi'] = pd.read_excel('Consumer Price Index.xlsx', sheet_name='Monthly')
        external_data['cpi']['Date'] = pd.to_datetime(external_data['cpi']['Date'])
        if 'Consumer Price Index' in external_data['cpi'].columns:
            external_data['cpi'] = external_data['cpi'].rename(columns={'Consumer Price Index': 'CPI'})
    except:
        external_data['cpi'] = pd.DataFrame()
    
    return external_data

def create_external_chart(external_data, data_key, title, value_col):
    """Create external variable chart"""
    if data_key in external_data and not external_data[data_key].empty:
        df = external_data[data_key].copy()
        
        # Take recent data (last 24 months)
        df = df.tail(24)
        
        fig = px.line(df, x='Date', y=value_col, 
                     title=title,
                     template='plotly_white')
        fig.update_traces(line=dict(width=2))
        fig.update_layout(
            height=250,
            title_font_size=12,
            title_font_color='#1e293b',
            xaxis_title="",
            yaxis_title="",
            margin=dict(l=20, r=20, t=40, b=20)
        )
        st.plotly_chart(fig, use_container_width=True)
    else:
        st.info(f"📊 {title} data not available")

def main():
    # Main header
    st.markdown("""
    <div class="main-header">
        <h1>📊 Financial Analytics Dashboard</h1>
        <p style="margin: 0.5rem 0 0 0; font-size: 1.1rem; opacity: 0.9;">Professional Data Overview & Forecasting</p>
    </div>
    """, unsafe_allow_html=True)
    
    # Load data
    data = load_data()
    
    # Page selection using session state
    if 'current_page' not in st.session_state:
        st.session_state.current_page = 'Data Overview'
    
    # Single set of navigation buttons
    col1, col2, col3 = st.columns([1, 1, 1])
    
    with col1:
        pass  # Empty column for spacing
    
    with col2:
        nav_col1, nav_col2 = st.columns(2)
        with nav_col1:
            if st.button("📊 Data Overview", use_container_width=True, 
                        type="primary" if st.session_state.current_page == 'Data Overview' else "secondary"):
                st.session_state.current_page = 'Data Overview'
        
        with nav_col2:
            if st.button("🔮 Forecast", use_container_width=True,
                        type="primary" if st.session_state.current_page == 'Forecast' else "secondary"):
                st.session_state.current_page = 'Forecast'
    
    with col3:
        pass  # Empty column for spacing
    
    # Display selected page
    if st.session_state.current_page == 'Data Overview':
        data_overview_page(data)
    elif st.session_state.current_page == 'Forecast':
        forecast_page(data)

if __name__ == "__main__":
    main()
