import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from datetime import datetime, timedelta
import sqlite3
import json
from pathlib import Path

# ---------------------------
# DATABASE FUNCTIONS
# ---------------------------
def init_database():
    """Initialize SQLite database for storing claim analyses"""
    conn = sqlite3.connect('fraud_claims.db')
    c = conn.cursor()
    c.execute('''
        CREATE TABLE IF NOT EXISTS claims_analysis (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            claim_id TEXT UNIQUE,
            claimant_name TEXT,
            claim_amount REAL,
            incident_date TEXT,
            claim_date TEXT,
            incident_type TEXT,
            description TEXT,
            previous_claims INTEGER,
            incident_severity TEXT,
            report_delay_days INTEGER,
            police_report_filed BOOLEAN,
            supporting_documents_provided BOOLEAN,
            suspicious_activity_flag BOOLEAN,
            city TEXT,
            fraud_decision TEXT,
            analysis_text TEXT,
            analyzed_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
    ''')
    conn.commit()
    conn.close()

def save_claim_analysis(claim_data, analysis_result, fraud_decision, city="Unknown"):
    """Save claim analysis to database"""
    conn = sqlite3.connect('fraud_claims.db')
    c = conn.cursor()
    try:
        c.execute('''
            INSERT OR REPLACE INTO claims_analysis 
            (claim_id, claimant_name, claim_amount, incident_date, claim_date,
             incident_type, description, previous_claims, incident_severity,
             report_delay_days, police_report_filed, supporting_documents_provided,
             suspicious_activity_flag, city, fraud_decision, analysis_text)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        ''', (
            claim_data['claim_id'],
            claim_data['claimant_name'],
            claim_data['claim_amount'],
            claim_data['incident_date'],
            claim_data['claim_date'],
            claim_data['incident_type'],
            claim_data['description'],
            claim_data['previous_claims'],
            claim_data['incident_severity'],
            claim_data['report_delay_days'],
            claim_data['police_report_filed'],
            claim_data['supporting_documents_provided'],
            claim_data['suspicious_activity_flag'],
            city,
            fraud_decision,
            analysis_result
        ))
        conn.commit()
        return True
    except Exception as e:
        st.error(f"Error saving to database: {e}")
        return False
    finally:
        conn.close()

def load_claims_data():
    """Load all claims data from database"""
    conn = sqlite3.connect('fraud_claims.db')
    try:
        df = pd.read_sql_query("SELECT * FROM claims_analysis", conn)
    except Exception as e:
        print(f"Error loading data: {e}")
        df = pd.DataFrame()
    finally:
        conn.close()
    return df

# ---------------------------
# DASHBOARD ANALYTICS
# ---------------------------
def show_analytics_dashboard():
    """Main analytics dashboard"""
    st.title("📊 Insurance Fraud Analytics Dashboard")
    st.markdown("### Real-time insights from analyzed claims")
    
    # Initialize database
    init_database()
    
    # Load data
    df = load_claims_data()
    
    if df.empty:
        st.warning("⚠️ No claims data available yet.")
        st.info("👉 Go to the **Single Claim Analysis** or **Batch Analysis** tab to add claims. The dashboard will update automatically!")
        
        # Show helpful instructions
        st.markdown("---")
        st.subheader("🚀 Getting Started")
        st.markdown("""
        **To populate this dashboard:**
        1. Go to the **"Single Claim Analysis"** tab
        2. Fill in the claim details form
        3. Click **"Analyze Claim"**
        4. Come back here to see your data!
        
        **Or for bulk data:**
        - Use the **"Batch Analysis"** tab to upload multiple claims via JSON
        """)
        return
    
    # Convert date columns
    df['incident_date'] = pd.to_datetime(df['incident_date'])
    df['claim_date'] = pd.to_datetime(df['claim_date'])
    df['analyzed_at'] = pd.to_datetime(df['analyzed_at'])
    df['month'] = df['incident_date'].dt.to_period('M')
    
    # Sidebar filters
    st.sidebar.header("🔍 Filters")
    
    # Date range filter
    min_date = df['incident_date'].min().date()
    max_date = df['incident_date'].max().date()
    date_range = st.sidebar.date_input(
        "Date Range",
        value=(min_date, max_date),
        min_value=min_date,
        max_value=max_date
    )
    
    # City filter
    cities = ['All'] + sorted(df['city'].unique().tolist())
    selected_city = st.sidebar.selectbox("City", cities)
    
    # Apply filters
    mask = (df['incident_date'].dt.date >= date_range[0]) & (df['incident_date'].dt.date <= date_range[1])
    if selected_city != 'All':
        mask &= (df['city'] == selected_city)
    
    filtered_df = df[mask]
    
    # ---------------------------
    # KEY METRICS
    # ---------------------------
    st.markdown("---")
    col1, col2, col3, col4 = st.columns(4)
    
    total_claims = len(filtered_df)
    fraud_claims = len(filtered_df[filtered_df['fraud_decision'] == 'FRAUDULENT'])
    legit_claims = total_claims - fraud_claims
    fraud_rate = (fraud_claims / total_claims * 100) if total_claims > 0 else 0
    
    with col1:
        st.metric("Total Claims", f"{total_claims:,}")
    with col2:
        st.metric("Fraudulent Claims", f"{fraud_claims:,}", delta=f"{fraud_rate:.1f}%", delta_color="inverse")
    with col3:
        st.metric("Legitimate Claims", f"{legit_claims:,}")
    with col4:
        total_amount = filtered_df['claim_amount'].sum()
        st.metric("Total Amount", f"${total_amount:,.0f}")
    
    # ---------------------------
    # DASHBOARD TABS
    # ---------------------------
    tab1, tab2, tab3, tab4 = st.tabs([
        "📈 Monthly Trends", 
        "🥧 Fraud Distribution", 
        "🏙️ City Analysis",
        "📋 Detailed Data"
    ])
    
    # TAB 1: MONTHLY TRENDS
    with tab1:
        st.subheader("Monthly Fraud Trends")
        
        # Group by month
        monthly_data = filtered_df.groupby(['month', 'fraud_decision']).size().reset_index(name='count')
        monthly_data['month_str'] = monthly_data['month'].astype(str)
        
        # Create line chart
        fig = px.line(
            monthly_data,
            x='month_str',
            y='count',
            color='fraud_decision',
            title='Fraud vs Legitimate Claims Over Time',
            labels={'month_str': 'Month', 'count': 'Number of Claims', 'fraud_decision': 'Decision'},
            markers=True,
            color_discrete_map={'FRAUDULENT': '#ff4444', 'LEGITIMATE': '#44ff44'}
        )
        fig.update_layout(height=400)
        st.plotly_chart(fig, use_container_width=True)
        
        # Monthly fraud rate
        monthly_fraud_rate = filtered_df.groupby('month').apply(
            lambda x: (x['fraud_decision'] == 'FRAUDULENT').sum() / len(x) * 100
        ).reset_index(name='fraud_rate')
        monthly_fraud_rate['month_str'] = monthly_fraud_rate['month'].astype(str)
        
        fig2 = px.bar(
            monthly_fraud_rate,
            x='month_str',
            y='fraud_rate',
            title='Monthly Fraud Rate (%)',
            labels={'month_str': 'Month', 'fraud_rate': 'Fraud Rate (%)'},
            color='fraud_rate',
            color_continuous_scale='Reds'
        )
        fig2.update_layout(height=350)
        st.plotly_chart(fig2, use_container_width=True)
    
    # TAB 2: FRAUD DISTRIBUTION
    with tab2:
        st.subheader("Fraud Distribution Analysis")
        
        col1, col2 = st.columns(2)
        
        with col1:
            # Pie chart
            fraud_counts = filtered_df['fraud_decision'].value_counts()
            fig = px.pie(
                values=fraud_counts.values,
                names=fraud_counts.index,
                title='Fraud vs Legitimate Claims',
                color=fraud_counts.index,
                color_discrete_map={'FRAUDULENT': '#ff4444', 'LEGITIMATE': '#44ff44'}
            )
            st.plotly_chart(fig, use_container_width=True)
        
        with col2:
            # By incident type
            incident_fraud = filtered_df.groupby(['incident_type', 'fraud_decision']).size().reset_index(name='count')
            fig = px.bar(
                incident_fraud,
                x='incident_type',
                y='count',
                color='fraud_decision',
                title='Fraud by Incident Type',
                barmode='group',
                color_discrete_map={'FRAUDULENT': '#ff4444', 'LEGITIMATE': '#44ff44'}
            )
            st.plotly_chart(fig, use_container_width=True)
        
        # Fraud by severity
        severity_fraud = filtered_df.groupby(['incident_severity', 'fraud_decision']).size().reset_index(name='count')
        fig = px.bar(
            severity_fraud,
            x='incident_severity',
            y='count',
            color='fraud_decision',
            title='Fraud by Incident Severity',
            barmode='stack',
            color_discrete_map={'FRAUDULENT': '#ff4444', 'LEGITIMATE': '#44ff44'}
        )
        st.plotly_chart(fig, use_container_width=True)
    
    # TAB 3: CITY ANALYSIS
    with tab3:
        st.subheader("City-wise Fraud Analysis")
        
        # Top 5 cities with highest fraud rate
        city_stats = filtered_df.groupby('city').agg({
            'fraud_decision': lambda x: (x == 'FRAUDULENT').sum(),
            'claim_id': 'count'
        }).reset_index()
        city_stats.columns = ['city', 'fraud_count', 'total_claims']
        city_stats['fraud_rate'] = (city_stats['fraud_count'] / city_stats['total_claims'] * 100).round(2)
        city_stats = city_stats.sort_values('fraud_rate', ascending=False)
        
        st.markdown("### 🏆 Top 5 Cities with Highest Fraud Rate")
        top_5_cities = city_stats.head(5)
        
        fig = px.bar(
            top_5_cities,
            x='city',
            y='fraud_rate',
            title='Top 5 Cities by Fraud Rate',
            labels={'fraud_rate': 'Fraud Rate (%)', 'city': 'City'},
            color='fraud_rate',
            color_continuous_scale='Reds',
            text='fraud_rate'
        )
        fig.update_traces(texttemplate='%{text:.1f}%', textposition='outside')
        fig.update_layout(height=400)
        st.plotly_chart(fig, use_container_width=True)
        
        # Display table
        st.dataframe(
            top_5_cities[['city', 'total_claims', 'fraud_count', 'fraud_rate']].style.format({
                'fraud_rate': '{:.2f}%'
            }),
            use_container_width=True
        )
        
        # All cities map
        st.markdown("### 📍 All Cities Overview")
        fig2 = px.scatter(
            city_stats,
            x='total_claims',
            y='fraud_rate',
            size='fraud_count',
            color='fraud_rate',
            hover_data=['city'],
            title='City Claims vs Fraud Rate',
            labels={'total_claims': 'Total Claims', 'fraud_rate': 'Fraud Rate (%)'},
            color_continuous_scale='Reds'
        )
        st.plotly_chart(fig2, use_container_width=True)
    
    # TAB 4: DETAILED DATA
    with tab4:
        st.subheader("Detailed Claims Data")
        
        # Search and filter
        search = st.text_input("🔍 Search by Claim ID or Claimant Name")
        
        display_df = filtered_df.copy()
        if search:
            display_df = display_df[
                display_df['claim_id'].str.contains(search, case=False) |
                display_df['claimant_name'].str.contains(search, case=False)
            ]
        
        # Display options
        col1, col2 = st.columns(2)
        with col1:
            show_fraud_only = st.checkbox("Show Fraudulent Claims Only")
        with col2:
            sort_by = st.selectbox("Sort by", ['analyzed_at', 'claim_amount', 'fraud_decision'])
        
        if show_fraud_only:
            display_df = display_df[display_df['fraud_decision'] == 'FRAUDULENT']
        
        display_df = display_df.sort_values(sort_by, ascending=False)
        
        # Display data
        st.dataframe(
            display_df[[
                'claim_id', 'claimant_name', 'city', 'claim_amount', 
                'incident_type', 'incident_date', 'fraud_decision', 
                'report_delay_days', 'previous_claims'
            ]],
            use_container_width=True,
            height=400
        )
        
        # Export data
        if st.button("📥 Export to CSV"):
            csv = display_df.to_csv(index=False)
            st.download_button(
                label="Download CSV",
                data=csv,
                file_name=f"fraud_claims_export_{datetime.now().strftime('%Y%m%d')}.csv",
                mime="text/csv"
            )

if __name__ == "__main__":
    st.set_page_config(page_title="Fraud Analytics", page_icon="📊", layout="wide")
    show_analytics_dashboard()