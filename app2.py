import pandas as pd
import numpy as np
import streamlit as st
import plotly.graph_objects as go
import plotly.express as px
from datetime import datetime, timedelta
import re
from scipy import stats
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
import warnings
warnings.filterwarnings('ignore')

# Configure page settings
st.set_page_config(
    page_title="Energy Production Dashboard",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for professional styling
st.markdown("""
    <style>
    .main-header {
        font-size: 3em;
        font-weight: bold;
        color: #1f77b4;
        margin-bottom: 10px;
    }
    .sub-header {
        font-size: 1.5em;
        font-weight: bold;
        color: #2c3e50;
        margin-top: 20px;
        margin-bottom: 10px;
    }
    .metric-card {
        background-color: #f8f9fa;
        padding: 20px;
        border-radius: 10px;
        border-left: 5px solid #1f77b4;
    }
    </style>
""", unsafe_allow_html=True)

# ============================================================================
# CHATBOT FUNCTION
# ============================================================================
def get_chatbot_response(question, df):
    """Generate intelligent responses based on dataset queries"""
    question_lower = question.lower()
    
    # Initialize response
    response = ""
    
    # Total production queries
    if any(word in question_lower for word in ['total production', 'total energy', 'how much']):
        total = df['Production'].sum()
        response = f"📊 **Total Production**: {total:,.0f} units\n\nAverage per record: {df['Production'].mean():,.0f}"
    
    # Wind energy queries
    elif 'wind' in question_lower:
        wind_df = df[df['Source'] == 'Wind']
        if len(wind_df) > 0:
            response = f"💨 **Wind Energy Stats**:\n\n"
            response += f"- Total Production: {wind_df['Production'].sum():,.0f}\n"
            response += f"- Average: {wind_df['Production'].mean():,.0f}\n"
            response += f"- Peak: {wind_df['Production'].max():,.0f}\n"
            response += f"- Records: {len(wind_df):,}"
        else:
            response = "No wind energy data found."
    
    # Solar energy queries
    elif 'solar' in question_lower:
        solar_df = df[df['Source'] == 'Solar']
        if len(solar_df) > 0:
            response = f"☀️ **Solar Energy Stats**:\n\n"
            response += f"- Total Production: {solar_df['Production'].sum():,.0f}\n"
            response += f"- Average: {solar_df['Production'].mean():,.0f}\n"
            response += f"- Peak: {solar_df['Production'].max():,.0f}\n"
            response += f"- Records: {len(solar_df):,}"
        else:
            response = "No solar energy data found."
    
    # Peak production queries
    elif any(word in question_lower for word in ['peak', 'maximum', 'highest']):
        max_prod = df['Production'].max()
        max_row = df[df['Production'] == max_prod].iloc[0]
        response = f"⚡ **Peak Production**:\n\n"
        response += f"- Value: {max_prod:,.0f}\n"
        response += f"- Source: {max_row['Source']}\n"
        response += f"- Date: {max_row['Date']}\n"
        response += f"- Hour: {max_row['Start_Hour']}-{max_row['End_Hour']}\n"
        response += f"- Season: {max_row['Season']}"
    
    # Minimum production queries
    elif any(word in question_lower for word in ['minimum', 'lowest', 'least']):
        min_prod = df['Production'].min()
        min_row = df[df['Production'] == min_prod].iloc[0]
        response = f"📉 **Minimum Production**:\n\n"
        response += f"- Value: {min_prod:,.0f}\n"
        response += f"- Source: {min_row['Source']}\n"
        response += f"- Date: {min_row['Date']}\n"
        response += f"- Hour: {min_row['Start_Hour']}-{min_row['End_Hour']}\n"
        response += f"- Season: {min_row['Season']}"
    
    # Season queries
    elif any(word in question_lower for word in ['spring', 'summer', 'fall', 'winter', 'season']):
        response = f"🌍 **Production by Season**:\n\n"
        season_stats = df.groupby('Season')['Production'].agg(['sum', 'mean', 'count'])
        for season, row in season_stats.iterrows():
            response += f"**{season}**: Avg {row['mean']:,.0f} | Total {row['sum']:,.0f} | Records {int(row['count']):,}\n"
    
    # Average production queries
    elif any(word in question_lower for word in ['average', 'mean', 'typical']):
        avg_prod = df['Production'].mean()
        response = f"📊 **Average Production**: {avg_prod:,.0f} units per record\n\n"
        response += f"- Standard Deviation: {df['Production'].std():,.0f}\n"
        response += f"- Minimum: {df['Production'].min():,.0f}\n"
        response += f"- Maximum: {df['Production'].max():,.0f}"
    
    # Hourly analysis queries
    elif any(word in question_lower for word in ['hour', 'time of day', 'peak time', 'night']):
        response = f"⏰ **Hourly Production Analysis**:\n\n"
        hourly = df.groupby('Start_Hour')['Production'].mean().sort_values(ascending=False)
        response += f"**Peak Hours**:\n"
        for hour, val in hourly.head(3).items():
            response += f"- {int(hour)}:00 - {int(hour)+1}:00: {val:,.0f}\n"
    
    # Day of week queries
    elif any(word in question_lower for word in ['day', 'monday', 'tuesday', 'wednesday', 'thursday', 'friday', 'saturday', 'sunday', 'weekend', 'weekday']):
        response = f"📅 **Production by Day of Week**:\n\n"
        daily = df.groupby('Day_Name')['Production'].mean()
        day_order = ['Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Saturday', 'Sunday']
        for day in day_order:
            if day in daily.index:
                response += f"- {day}: {daily[day]:,.0f}\n"
    
    # Source comparison queries
    elif any(word in question_lower for word in ['source', 'compare', 'which source', 'energy source']):
        response = f"🏭 **Production by Energy Source**:\n\n"
        source_stats = df.groupby('Source')['Production'].agg(['sum', 'mean', 'count'])
        for source, row in source_stats.iterrows():
            pct = (row['sum'] / df['Production'].sum()) * 100
            response += f"**{source}**: {row['mean']:,.0f} avg | {pct:.1f}% of total\n"
    
    # Record count queries
    elif any(word in question_lower for word in ['how many', 'records', 'data points', 'entries']):
        response = f"📊 **Dataset Summary**:\n\n"
        response += f"- Total Records: {len(df):,}\n"
        response += f"- Date Range: {df['Date'].min().date()} to {df['Date'].max().date()}\n"
        response += f"- Energy Sources: {', '.join(df['Source'].unique())}\n"
        response += f"- Seasons: {', '.join(df['Season'].unique())}"
    
    # Help/Info queries
    elif any(word in question_lower for word in ['help', 'what can', 'tell me', 'info', 'about']):
        response = """💡 **I can help you with:**
- Production totals and averages
- Wind and solar energy statistics
- Peak and minimum production values
- Seasonal trends and analysis
- Hourly and daily production patterns
- Energy source comparisons
- Dataset overview and statistics

Try asking questions like:
- "What's the total production?"
- "Tell me about wind energy"
- "What hour has peak production?"
- "Compare all energy sources"
- "Which season has highest production?"
"""
    
    # Default response
    else:
        response = f"""❓ I couldn't understand that question. 

**Try asking me about:**
- Total or average production
- Specific energy sources (Wind, Solar)
- Peak/minimum production values
- Seasonal trends
- Hourly/daily patterns
- Energy source comparisons

Or type 'help' for more options!"""
    
    return response

# Initialize chat history in session state
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

# Load data
@st.cache_data
def load_data():
    df = pd.read_csv('Energy Production Dataset.csv')
    df['Date'] = pd.to_datetime(df['Date'])
    df = df.fillna(0)
    return df

df = load_data()

# ============================================================================
# SIDEBAR - ENERGY SOURCE STATISTICS & FILTERS
# ============================================================================
st.sidebar.markdown("## ⚡ Energy Sources Overview")

# Display energy source images
col_solar, col_wind = st.sidebar.columns(2)

with col_solar:
    st.sidebar.markdown("### ☀️ Solar")
    try:
        from PIL import Image
        # Create a placeholder image visualization for Solar
        st.sidebar.markdown("""
        <div style="background: linear-gradient(135deg, #FFD700 0%, #FFA500 100%); 
                    padding: 30px; border-radius: 10px; text-align: center; color: white;">
            <div style="font-size: 48px; margin-bottom: 10px;">☀️</div>
            <div style="font-weight: bold;">Solar Power</div>
            <div style="font-size: 12px; margin-top: 5px;">Renewable Energy</div>
        </div>
        """, unsafe_allow_html=True)
    except:
        pass

with col_wind:
    st.sidebar.markdown("### 💨 Wind")
    try:
        st.sidebar.markdown("""
        <div style="background: linear-gradient(135deg, #87CEEB 0%, #4682B4 100%); 
                    padding: 30px; border-radius: 10px; text-align: center; color: white;">
            <div style="font-size: 48px; margin-bottom: 10px;">💨</div>
            <div style="font-weight: bold;">Wind Power</div>
            <div style="font-size: 12px; margin-top: 5px;">Renewable Energy</div>
        </div>
        """, unsafe_allow_html=True)
    except:
        pass

st.sidebar.markdown("---")

# Display wind and solar production statistics with visual indicators
col1, col2 = st.sidebar.columns(2)

with col1:
    wind_prod = df[df['Source'] == 'Wind']['Production'].sum()
    wind_avg = df[df['Source'] == 'Wind']['Production'].mean()
    st.sidebar.metric(
        "💨 Wind",
        f"{wind_avg:,.0f}",
        delta="Avg Production"
    )

with col2:
    solar_prod = df[df['Source'] == 'Solar']['Production'].sum()
    solar_avg = df[df['Source'] == 'Solar']['Production'].mean()
    st.sidebar.metric(
        "☀️ Solar",
        f"{solar_avg:,.0f}",
        delta="Avg Production"
    )

# Visual representation of energy sources
st.sidebar.markdown("---")
st.sidebar.markdown("**Production Distribution**")
source_totals = df.groupby('Source')['Production'].sum()
col1, col2 = st.sidebar.columns([1, 1])
for source, value in source_totals.items():
    percentage = (value / source_totals.sum()) * 100
    st.sidebar.write(f"{source}: {percentage:.1f}%")

st.sidebar.markdown("---")
st.sidebar.title("🎯 Filters")
st.sidebar.markdown("---")

# Source filter
sources = df['Source'].unique()
selected_sources = st.sidebar.multiselect(
    "Energy Source",
    options=sources,
    default=sources
)

# Season filter
seasons = df['Season'].unique()
selected_seasons = st.sidebar.multiselect(
    "Season",
    options=seasons,
    default=seasons
)

# Advanced filters
st.sidebar.markdown("### 🔧 Advanced Filters")

# View type dropdown
view_type = st.sidebar.selectbox(
    "📊 Select View Type",
    options=["Overview", "Detailed Analysis", "Forecasting", "Comparisons"],
    index=0
)

# Production range filter
prod_min, prod_max = st.sidebar.slider(
    "Production Range",
    int(df['Production'].min()),
    int(df['Production'].max()),
    (int(df['Production'].min()), int(df['Production'].max())),
    step=100
)

# Date range filter
date_range = st.sidebar.date_input(
    "Date Range",
    value=(df['Date'].min().date(), df['Date'].max().date()),
    min_value=df['Date'].min().date(),
    max_value=df['Date'].max().date()
)

# Hour of day filter
hour_range = st.sidebar.slider(
    "Hour of Day",
    0, 23,
    (0, 23)
)

# Filter dataframe
filtered_df = df[
    (df['Source'].isin(selected_sources)) & 
    (df['Season'].isin(selected_seasons)) &
    (df['Production'].between(prod_min, prod_max)) &
    (df['Date'].dt.date >= date_range[0]) &
    (df['Date'].dt.date <= date_range[1]) &
    (df['Start_Hour'].between(hour_range[0], hour_range[1]))
]

# ============================================================================
# HEADER
# ============================================================================
col1, col2 = st.columns([3, 1])
with col1:
    st.markdown('<div class="main-header">⚡ Energy Production Dashboard</div>', unsafe_allow_html=True)
    st.markdown("Professional Analysis & Visualization of Energy Production Data")
with col2:
    st.info(f"📊 Records: {len(filtered_df):,}")

st.markdown("---")

# ============================================================================
# CHATBOT INTERFACE - TOP SECTION
# ============================================================================
with st.expander("🤖 Energy Data Assistant - Ask Me Anything", expanded=True):
    col1, col2 = st.columns([3, 1])
    
    with col1:
        st.markdown("**Ask me about production, energy sources, trends, and more!**")
    
    with col2:
        if st.button("Clear Chat", key="clear_chat"):
            st.session_state.chat_history = []
            st.rerun()
    
    # Display chat history
    chat_container = st.container()
    with chat_container:
        if len(st.session_state.chat_history) > 0:
            for message in st.session_state.chat_history:
                with st.chat_message(message["role"]):
                    st.markdown(message["content"])
        else:
            st.info("💡 Ask me anything! Try: 'What's the total production?' or 'Tell me about wind energy'")
    
    # Input section
    user_input = st.chat_input("Ask me about the energy production data...", key="chatbot_input")
    
    if user_input:
        # Add user message to history
        st.session_state.chat_history.append({"role": "user", "content": user_input})
        
        # Generate bot response
        bot_response = get_chatbot_response(user_input, df)
        st.session_state.chat_history.append({"role": "assistant", "content": bot_response})
        
        # Rerun to display new messages
        st.rerun()

st.markdown("---")

# ============================================================================
# KEY METRICS - TOP ROW
# ============================================================================
st.markdown('<div class="sub-header">📈 Key Performance Indicators</div>', unsafe_allow_html=True)

col1, col2, col3, col4 = st.columns(4)

with col1:
    total_production = filtered_df['Production'].sum()
    st.metric(
        "Total Production",
        f"{total_production:,.0f}",
        delta=f"{(total_production/len(filtered_df)):,.0f} avg per record"
    )

with col2:
    avg_production = filtered_df['Production'].mean()
    st.metric(
        "Average Production",
        f"{avg_production:,.0f}",
        delta=f"±{filtered_df['Production'].std():,.0f}"
    )

with col3:
    max_production = filtered_df['Production'].max()
    st.metric(
        "Peak Production",
        f"{max_production:,.0f}",
        delta="Maximum recorded"
    )

with col4:
    min_production = filtered_df['Production'].min()
    st.metric(
        "Minimum Production",
        f"{min_production:,.0f}",
        delta="Lowest recorded"
    )

st.markdown("---")

# ============================================================================
# VISUALIZATIONS - MAIN SECTION
# ============================================================================
col1, col2 = st.columns(2)

with col1:
    st.markdown('<div class="sub-header">🏭 Production by Energy Source</div>', unsafe_allow_html=True)
    source_prod = filtered_df.groupby('Source')['Production'].agg(['sum', 'mean', 'count']).sort_values('sum', ascending=False)
    
    fig1 = go.Figure(data=[
        go.Bar(
            x=source_prod.index,
            y=source_prod['sum'],
            name='Total Production',
            marker_color='#1f77b4',
            text=source_prod['sum'].apply(lambda x: f'{x:,.0f}'),
            textposition='outside'
        )
    ])
    fig1.update_layout(
        height=400,
        showlegend=False,
        hovermode='x unified',
        margin=dict(b=50)
    )
    st.plotly_chart(fig1, use_container_width=True)

with col2:
    st.markdown('<div class="sub-header">🌍 Production by Season</div>', unsafe_allow_html=True)
    season_prod = filtered_df.groupby('Season')['Production'].sum().sort_values(ascending=False)
    
    colors = {'Spring': '#90EE90', 'Summer': '#FFD700', 'Fall': '#FF8C00', 'Winter': '#87CEEB'}
    fig2 = go.Figure(data=[
        go.Pie(
            labels=season_prod.index,
            values=season_prod.values,
            hole=0.3,
            marker_colors=[colors.get(s, '#1f77b4') for s in season_prod.index]
        )
    ])
    fig2.update_layout(height=400)
    st.plotly_chart(fig2, use_container_width=True)

st.markdown("---")

# ============================================================================
# HOURLY ANALYSIS
# ============================================================================
col1, col2 = st.columns(2)

with col1:
    st.markdown('<div class="sub-header">⏰ Production by Hour of Day</div>', unsafe_allow_html=True)
    hourly_prod = filtered_df.groupby('Start_Hour')['Production'].mean().sort_index()
    
    fig3 = go.Figure(data=[
        go.Scatter(
            x=hourly_prod.index,
            y=hourly_prod.values,
            mode='lines+markers',
            name='Avg Production',
            line=dict(color='#ff7f0e', width=3),
            marker=dict(size=8)
        )
    ])
    fig3.update_layout(
        height=400,
        hovermode='x unified',
        xaxis_title='Hour of Day',
        yaxis_title='Average Production',
        margin=dict(b=50)
    )
    st.plotly_chart(fig3, use_container_width=True)

with col2:
    st.markdown('<div class="sub-header">📅 Production by Day of Week</div>', unsafe_allow_html=True)
    day_order = ['Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Saturday', 'Sunday']
    daily_prod = filtered_df.groupby('Day_Name')['Production'].mean().reindex(day_order)
    
    fig4 = go.Figure(data=[
        go.Bar(
            x=daily_prod.index,
            y=daily_prod.values,
            marker_color='#2ca02c',
            text=[f'{x:,.0f}' for x in daily_prod.values],
            textposition='outside'
        )
    ])
    fig4.update_layout(
        height=400,
        showlegend=False,
        hovermode='x unified',
        xaxis_title='Day of Week',
        yaxis_title='Average Production',
        margin=dict(b=50)
    )
    st.plotly_chart(fig4, use_container_width=True)

st.markdown("---")

# ============================================================================
# PERFORMANCE METRICS & KPIs
# ============================================================================
st.markdown('<div class="sub-header">📊 Performance Metrics & Benchmarking</div>', unsafe_allow_html=True)

col1, col2, col3, col4 = st.columns(4)

with col1:
    efficiency = (filtered_df['Production'].mean() / filtered_df['Production'].max()) * 100
    st.metric(
        "Average Efficiency",
        f"{efficiency:.1f}%",
        delta=f"vs Peak {filtered_df['Production'].max():,.0f}"
    )

with col2:
    consistency = 100 - (filtered_df['Production'].std() / filtered_df['Production'].mean() * 100)
    st.metric(
        "Production Consistency",
        f"{consistency:.1f}%",
        delta="Coefficient of Variation"
    )

with col3:
    daily_records = len(filtered_df) / len(filtered_df['Date'].dt.date.unique())
    st.metric(
        "Avg Records/Day",
        f"{daily_records:.1f}",
        delta=f"Total Days: {len(filtered_df['Date'].dt.date.unique())}"
    )

with col4:
    peak_hour = filtered_df.groupby('Start_Hour')['Production'].mean().idxmax()
    st.metric(
        "Peak Production Hour",
        f"{int(peak_hour)}:00",
        delta="Highest average output"
    )

st.markdown("---")

# ============================================================================
# SOURCE PERFORMANCE COMPARISON
# ============================================================================
st.markdown('<div class="sub-header">⚡ Energy Source Performance Comparison</div>', unsafe_allow_html=True)

source_comparison = filtered_df.groupby('Source')['Production'].agg([
    ('Total', 'sum'),
    ('Average', 'mean'),
    ('Median', 'median'),
    ('Std Dev', 'std'),
    ('Min', 'min'),
    ('Max', 'max'),
    ('Count', 'count')
]).round(2)

# Add efficiency and reliability metrics
source_comparison['Efficiency %'] = (source_comparison['Average'] / source_comparison['Max'] * 100).round(2)
source_comparison['Reliability %'] = ((1 - source_comparison['Std Dev'] / source_comparison['Average']) * 100).round(2)

st.dataframe(source_comparison, use_container_width=True)

# Comparison chart
col1, col2 = st.columns(2)

with col1:
    fig_comparison = go.Figure()
    for source in source_comparison.index:
        fig_comparison.add_trace(go.Bar(
            name=source,
            x=['Average', 'Median', 'Max'],
            y=[
                source_comparison.loc[source, 'Average'],
                source_comparison.loc[source, 'Median'],
                source_comparison.loc[source, 'Max']
            ]
        ))
    fig_comparison.update_layout(
        title="Source Production Comparison",
        height=400,
        barmode='group',
        hovermode='x unified'
    )
    st.plotly_chart(fig_comparison, use_container_width=True)

with col2:
    fig_reliability = go.Figure(data=[
        go.Bar(
            x=source_comparison.index,
            y=source_comparison['Reliability %'],
            marker_color='#2ca02c',
            text=source_comparison['Reliability %'].apply(lambda x: f'{x:.1f}%'),
            textposition='outside'
        )
    ])
    fig_reliability.update_layout(
        title="Production Reliability by Source",
        height=400,
        yaxis_title="Reliability Score (%)",
        showlegend=False,
        hovermode='x'
    )
    st.plotly_chart(fig_reliability, use_container_width=True)

st.markdown("---")
st.markdown('<div class="sub-header">📊 Statistical Summary</div>', unsafe_allow_html=True)

col1, col2 = st.columns(2)

with col1:
    st.markdown("**Production Statistics by Source**")
    stats_by_source = filtered_df.groupby('Source')['Production'].agg([
        ('Count', 'count'),
        ('Mean', 'mean'),
        ('Median', 'median'),
        ('Std Dev', 'std'),
        ('Min', 'min'),
        ('Max', 'max')
    ]).round(2)
    st.dataframe(stats_by_source, use_container_width=True)

with col2:
    st.markdown("**Production Statistics by Season**")
    stats_by_season = filtered_df.groupby('Season')['Production'].agg([
        ('Count', 'count'),
        ('Mean', 'mean'),
        ('Median', 'median'),
        ('Std Dev', 'std'),
        ('Min', 'min'),
        ('Max', 'max')
    ]).round(2)
    st.dataframe(stats_by_season, use_container_width=True)

st.markdown("---")

# ============================================================================
# ADVANCED ANALYSIS SECTION
# ============================================================================
st.markdown('<div class="sub-header">🔬 Advanced Statistical Analysis</div>', unsafe_allow_html=True)

tab1, tab2, tab3, tab4 = st.tabs(["Correlation", "Trend Analysis", "Forecasting", "Anomalies"])

with tab1:
    st.markdown("**Production Correlation by Source & Hour**")
    
    # Create correlation matrix
    corr_data = filtered_df.pivot_table(
        values='Production',
        index='Start_Hour',
        columns='Source',
        aggfunc='mean'
    )
    
    fig_corr = go.Figure(data=go.Heatmap(
        z=corr_data.values,
        x=corr_data.columns,
        y=corr_data.index,
        colorscale='RdBu',
        text=np.round(corr_data.values, 2),
        texttemplate='%{text}',
        textfont={"size": 10},
        colorbar=dict(title="Avg Production")
    ))
    fig_corr.update_layout(
        title="Production Heatmap: Source vs Hour",
        height=400,
        xaxis_title="Energy Source",
        yaxis_title="Hour of Day"
    )
    st.plotly_chart(fig_corr, use_container_width=True)

with tab2:
    st.markdown("**Trend Analysis Over Time**")
    
    # Calculate daily trends
    daily_trend = filtered_df.groupby(filtered_df['Date'].dt.date)['Production'].agg(['mean', 'sum', 'std'])
    daily_trend['date'] = daily_trend.index
    
    # Add moving average
    daily_trend['MA_7'] = daily_trend['mean'].rolling(window=7).mean()
    
    fig_trend = go.Figure()
    fig_trend.add_trace(go.Scatter(
        x=daily_trend.index,
        y=daily_trend['mean'],
        name='Daily Average',
        mode='lines',
        line=dict(color='#1f77b4', width=1),
        opacity=0.5
    ))
    fig_trend.add_trace(go.Scatter(
        x=daily_trend.index,
        y=daily_trend['MA_7'],
        name='7-Day Moving Average',
        mode='lines',
        line=dict(color='#ff7f0e', width=3)
    ))
    fig_trend.update_layout(
        title="Production Trend with Moving Average",
        height=400,
        xaxis_title="Date",
        yaxis_title="Production",
        hovermode='x unified'
    )
    st.plotly_chart(fig_trend, use_container_width=True)

with tab3:
    st.markdown("**Simple Linear Forecast (7 Days)**")
    
    # Prepare data for forecasting
    daily_avg = filtered_df.groupby(filtered_df['Date'].dt.date)['Production'].mean().reset_index()
    daily_avg.columns = ['date', 'production']
    daily_avg['days_num'] = np.arange(len(daily_avg))
    
    if len(daily_avg) > 5:
        # Fit linear model
        X = daily_avg['days_num'].values.reshape(-1, 1)
        y = daily_avg['production'].values
        
        model = LinearRegression()
        model.fit(X, y)
        
        # Forecast next 7 days
        future_days = np.arange(len(daily_avg), len(daily_avg) + 7).reshape(-1, 1)
        forecast = model.predict(future_days)
        
        forecast_dates = [daily_avg['date'].max() + timedelta(days=i) for i in range(1, 8)]
        
        fig_forecast = go.Figure()
        fig_forecast.add_trace(go.Scatter(
            x=daily_avg['date'],
            y=y,
            name='Historical',
            mode='lines',
            line=dict(color='#1f77b4', width=2)
        ))
        fig_forecast.add_trace(go.Scatter(
            x=forecast_dates,
            y=forecast,
            name='Forecast',
            mode='lines+markers',
            line=dict(color='#ff7f0e', width=2, dash='dash'),
            marker=dict(size=8)
        ))
        fig_forecast.update_layout(
            title="7-Day Production Forecast",
            height=400,
            xaxis_title="Date",
            yaxis_title="Production",
            hovermode='x unified'
        )
        st.plotly_chart(fig_forecast, use_container_width=True)
        
        st.success(f"Forecast R² Score: {model.score(X, y):.3f}")
    else:
        st.warning("Not enough data for reliable forecasting")

with tab4:
    st.markdown("**Anomaly Detection (Z-Score > 2.5)**")
    
    # Detect anomalies
    filtered_df_copy = filtered_df.copy()
    filtered_df_copy['z_score'] = np.abs(stats.zscore(filtered_df_copy['Production']))
    anomalies = filtered_df_copy[filtered_df_copy['z_score'] > 2.5]
    
    fig_anomaly = go.Figure()
    fig_anomaly.add_trace(go.Scatter(
        x=filtered_df_copy['Date'],
        y=filtered_df_copy['Production'],
        mode='markers',
        name='Normal',
        marker=dict(color='#1f77b4', size=4),
        text=filtered_df_copy['Source']
    ))
    fig_anomaly.add_trace(go.Scatter(
        x=anomalies['Date'],
        y=anomalies['Production'],
        mode='markers',
        name='Anomalies',
        marker=dict(color='red', size=10, symbol='star'),
        text=anomalies['Source']
    ))
    fig_anomaly.update_layout(
        title="Anomaly Detection",
        height=400,
        xaxis_title="Date",
        yaxis_title="Production",
        hovermode='closest'
    )
    st.plotly_chart(fig_anomaly, use_container_width=True)
    
    st.info(f"🚨 Found {len(anomalies)} anomalies ({len(anomalies)/len(filtered_df_copy)*100:.2f}% of data)")

st.markdown("---")

# ============================================================================
# PREDICTION BOARD
# ============================================================================
st.markdown('<div class="sub-header">🔮 AI-Powered Prediction Board</div>', unsafe_allow_html=True)

pred_col1, pred_col2, pred_col3 = st.columns(3)

with pred_col1:
    prediction_days = st.selectbox(
        "Forecast Period",
        options=[7, 14, 30],
        format_func=lambda x: f"{x} Days"
    )

with pred_col2:
    prediction_source = st.selectbox(
        "Energy Source",
        options=df['Source'].unique()
    )

with pred_col3:
    confidence_level = st.slider("Confidence Level", 70, 99, 95, step=1)

# Prepare data for prediction
source_data = df[df['Source'] == prediction_source].copy()
daily_prod = source_data.groupby(source_data['Date'].dt.date)['Production'].mean().reset_index()
daily_prod.columns = ['date', 'production']
daily_prod['days_num'] = np.arange(len(daily_prod))

if len(daily_prod) > 10:
    # Train model
    X = daily_prod['days_num'].values.reshape(-1, 1)
    y = daily_prod['production'].values
    
    model = LinearRegression()
    model.fit(X, y)
    
    # Generate predictions
    future_days = np.arange(len(daily_prod), len(daily_prod) + prediction_days).reshape(-1, 1)
    predictions = model.predict(future_days)
    
    # Calculate prediction intervals
    residuals = y - model.predict(X)
    std_error = np.std(residuals)
    
    # Z-score for confidence level
    from scipy.stats import norm
    z_score = norm.ppf((100 + confidence_level) / 200)
    margin_of_error = z_score * std_error
    
    forecast_dates = [daily_prod['date'].max() + timedelta(days=i) for i in range(1, prediction_days + 1)]
    upper_bound = predictions + margin_of_error
    lower_bound = predictions - margin_of_error
    
    # Create prediction chart
    fig_pred = go.Figure()
    
    # Historical data
    fig_pred.add_trace(go.Scatter(
        x=daily_prod['date'],
        y=y,
        name='Historical',
        mode='lines',
        line=dict(color='#1f77b4', width=2),
        fill=None
    ))
    
    # Predictions
    fig_pred.add_trace(go.Scatter(
        x=forecast_dates,
        y=predictions,
        name='Forecast',
        mode='lines+markers',
        line=dict(color='#ff7f0e', width=2),
        marker=dict(size=8)
    ))
    
    # Confidence interval
    fig_pred.add_trace(go.Scatter(
        x=forecast_dates + forecast_dates[::-1],
        y=upper_bound.tolist() + lower_bound[::-1].tolist(),
        fill='toself',
        fillcolor='rgba(255, 127, 14, 0.2)',
        line=dict(color='rgba(255,255,255,0)'),
        name=f'{confidence_level}% Confidence Interval',
        hoverinfo='skip'
    ))
    
    fig_pred.update_layout(
        title=f"{prediction_source} Energy Production Forecast ({prediction_days} Days)",
        height=450,
        xaxis_title="Date",
        yaxis_title="Production (units)",
        hovermode='x unified',
        template='plotly_white'
    )
    
    st.plotly_chart(fig_pred, use_container_width=True)
    
    # Prediction statistics
    pred_col1, pred_col2, pred_col3, pred_col4 = st.columns(4)
    
    with pred_col1:
        avg_forecast = predictions.mean()
        st.metric(
            "Average Forecast",
            f"{avg_forecast:,.0f}",
            delta=f"Next {prediction_days} days"
        )
    
    with pred_col2:
        max_forecast = predictions.max()
        st.metric(
            "Peak Forecast",
            f"{max_forecast:,.0f}",
            delta="Highest predicted"
        )
    
    with pred_col3:
        min_forecast = predictions.min()
        st.metric(
            "Min Forecast",
            f"{min_forecast:,.0f}",
            delta="Lowest predicted"
        )
    
    with pred_col4:
        model_score = model.score(X, y)
        st.metric(
            "Model Accuracy",
            f"{model_score*100:.1f}%",
            delta="R² Score"
        )
    
    # Detailed prediction table
    pred_df = pd.DataFrame({
        'Date': forecast_dates,
        'Forecast': predictions.round(0).astype(int),
        'Lower Bound': lower_bound.round(0).astype(int),
        'Upper Bound': upper_bound.round(0).astype(int),
        'Margin': margin_of_error.round(0).astype(int)
    })
    
    st.markdown("**Detailed Forecast Table**")
    st.dataframe(pred_df, use_container_width=True)
    
    # Download predictions
    pred_csv = pred_df.to_csv(index=False)
    st.download_button(
        "📥 Download Predictions",
        pred_csv,
        f"predictions_{prediction_source}_{prediction_days}days.csv",
        "text/csv"
    )

else:
    st.warning(f"⚠️ Not enough historical data for {prediction_source}. Need at least 10 days of data.")

st.markdown("---")
st.markdown('<div class="sub-header">📋 Detailed Data</div>', unsafe_allow_html=True)

col1, col2, col3 = st.columns([2, 1, 1])
with col1:
    rows_display = st.slider("Rows to display:", 10, min(500, len(filtered_df)), 50)
with col2:
    if st.button("🔄 Refresh Data"):
        st.cache_data.clear()
with col3:
    if st.button("📥 Download CSV"):
        csv = filtered_df.to_csv(index=False)
        st.download_button(
            label="Click to Download",
            data=csv,
            file_name="energy_production_data.csv",
            mime="text/csv"
        )
    
    # Download JSON option
    if st.button("📥 Download JSON"):
        json_data = filtered_df.to_json(date_format='iso', indent=2)
        st.download_button(
            label="Download JSON",
            data=json_data,
            file_name="energy_production_data.json",
            mime="application/json"
        )

st.dataframe(
    filtered_df.head(rows_display),
    use_container_width=True,
    height=400
)

st.markdown("---")

# ============================================================================
# FOOTER
# ============================================================================
col1, col2, col3 = st.columns(3)
with col1:
    st.caption(f"📅 Data Period: {filtered_df['Date'].min().date()} to {filtered_df['Date'].max().date()}")
with col2:
    st.caption(f"🔍 Total Records Displayed: {len(filtered_df):,}")
with col3:
    st.caption("Dashboard created with Streamlit & Plotly") 