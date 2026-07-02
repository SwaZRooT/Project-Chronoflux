import streamlit as st
import pandas as pd
import datetime as dt

# Configure the Streamlit page
st.set_page_config(page_title="Chronoflux Time Machine", layout="wide")

st.title("⏱️ Project Chronoflux: The Time Machine UI")
st.markdown("Mastering Point-in-Time (PIT) correctness to prevent data leakage and observe true historical transition states.")

# 1. Load Data
@st.cache_data
def load_data():
    df = pd.read_csv('scored_transitions.csv')
    df['date'] = pd.to_datetime(df['date'])
    return df

try:
    df = load_data()
except FileNotFoundError:
    st.error("Missing 'scored_transitions.csv'. Please run the Week 2 scripts first.")
    st.stop()

# 2. The Time Machine UI (Sidebar)
st.sidebar.header("Time Travel Controls")
min_date = df['date'].min().date()
max_date = df['date'].max().date()

# The slider acts as the PIT observation date
selected_date = st.sidebar.slider(
    "Select Observation Date (PIT):",
    min_value=min_date,
    max_value=max_date,
    value=min_date + dt.timedelta(days=180) # Default to mid-year
)

st.sidebar.markdown(f"**Current Observation Date:** `{selected_date}`")
st.sidebar.success("✅ PIT Logic Active: All future events beyond this date are masked from the pipeline.")

# 3. Apply Point-in-Time (PIT) Logic
# Rigorously mask any events that occurred AFTER the selected date
mask = df['date'].dt.date <= selected_date
historical_df = df[mask]

# Extract the *latest* state for each user as of the observation date
# This mimics exactly what the system would have known on that specific day
if not historical_df.empty:
    latest_states = historical_df.sort_values('date').groupby('user_id').tail(1)
    
    # Dashboard Metrics
    st.subheader(f"Network Overview as of {selected_date}")
    col1, col2, col3 = st.columns(3)
    col1.metric("Total Users Observed", len(latest_states))
    
    # Identify high churn risk (> 50% probability of shifting to 'Drifting')
    high_risk_count = len(latest_states[latest_states['churn_risk_score'] > 0.5])
    col2.metric("High Churn Risk Users", high_risk_count)
    
    discovery_count = len(latest_states[latest_states['Segment'] == 'Discovery'])
    col3.metric("Users in 'Discovery'", discovery_count)

    st.divider()

    # Visualizations
    col_chart, col_data = st.columns([1, 1])
    
    with col_chart:
        st.markdown("**User Segmentation State**")
        segment_counts = latest_states['Segment'].value_counts().reset_index()
        segment_counts.columns = ['Segment', 'User Count']
        st.bar_chart(segment_counts.set_index('Segment'))

    with col_data:
        st.markdown("**Localized Churn-Risk Monitor**")
        st.markdown("Users most likely to transition to the *Drifting* state tomorrow.")
        risk_df = latest_states[['user_id', 'Segment', 'churn_risk_score']].sort_values(by='churn_risk_score', ascending=False)
        st.dataframe(risk_df.head(15), use_container_width=True, hide_index=True)

else:
    st.warning("No data available for the selected date. Please move the slider forward in time.")
