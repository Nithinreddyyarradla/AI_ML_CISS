"""
Streamlit Dashboard for Sepsis Early Detection

Clinical Decision Support Interface featuring:
- Patient risk overview
- Individual patient monitoring
- Risk trajectory visualization
- Model explanations
- Alert management
- AI-powered summaries using OpenAI
"""

import os
import sys
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from datetime import datetime, timedelta
import yaml
import requests
from typing import Dict, List, Optional

# OpenAI integration
try:
    from openai import OpenAI
    OPENAI_AVAILABLE = True
except ImportError:
    OPENAI_AVAILABLE = False

# Page config
st.set_page_config(
    page_title="Sepsis Early Detection",
    page_icon=None,
    layout="wide",
    initial_sidebar_state="expanded"
)

# Load configuration
@st.cache_resource
def load_config():
    config_path = Path(__file__).parent.parent / "config" / "config.yaml"
    if config_path.exists():
        with open(config_path, 'r') as f:
            return yaml.safe_load(f)
    return {
        'dashboard': {
            'risk_thresholds': {'low': 0.3, 'medium': 0.6, 'high': 0.8}
        }
    }


config = load_config()

# API configuration
API_URL = os.getenv("API_URL", "http://localhost:8000")

# OpenAI configuration
@st.cache_resource
def get_openai_client():
    """Initialize OpenAI client if API key is available."""
    api_key = os.environ.get("OPENAI_API_KEY")
    if api_key and OPENAI_AVAILABLE:
        return OpenAI(api_key=api_key)
    return None


def generate_ai_summary(prompt: str, context: str, max_tokens: int = 300) -> str:
    """
    Generate AI-powered summary using OpenAI.

    Args:
        prompt: The specific question/prompt for the summary
        context: Data context to analyze
        max_tokens: Maximum tokens for response

    Returns:
        AI-generated summary or fallback message
    """
    client = get_openai_client()

    if not client:
        return None

    try:
        response = client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[
                {
                    "role": "system",
                    "content": "You are a clinical decision support AI assistant analyzing ICU patient data for sepsis risk. Provide concise, actionable insights for healthcare providers. Be direct and focus on clinically relevant information. Use bullet points for clarity."
                },
                {
                    "role": "user",
                    "content": f"{prompt}\n\nData Context:\n{context}"
                }
            ],
            temperature=0.3,
            max_tokens=max_tokens
        )
        return response.choices[0].message.content
    except Exception as e:
        return f"AI summary unavailable: {str(e)}"


def render_ai_summary_box(title: str, summary: str, icon: str = "[AI]"):
    """Render a styled AI summary box."""
    if summary:
        st.markdown(f"""
        <div style="background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
                    padding: 20px; border-radius: 10px; margin: 10px 0;">
            <h4 style="color: white; margin: 0 0 10px 0;">{icon} {title}</h4>
            <div style="background: rgba(255,255,255,0.95); padding: 15px; border-radius: 8px;">
                {summary.replace(chr(10), '<br>')}
            </div>
        </div>
        """, unsafe_allow_html=True)
    else:
        st.info("Set OPENAI_API_KEY environment variable to enable AI summaries.")


def get_risk_color(risk_score: float) -> str:
    """Get color based on risk level."""
    thresholds = config['dashboard']['risk_thresholds']
    if risk_score >= thresholds['high']:
        return "#FF4B4B"  # Red
    elif risk_score >= thresholds['medium']:
        return "#FFA500"  # Orange
    elif risk_score >= thresholds['low']:
        return "#FFD700"  # Yellow
    return "#00CC66"  # Green


def get_risk_level(risk_score: float) -> str:
    """Get risk level label."""
    thresholds = config['dashboard']['risk_thresholds']
    if risk_score >= thresholds['high']:
        return "CRITICAL"
    elif risk_score >= thresholds['medium']:
        return "HIGH"
    elif risk_score >= thresholds['low']:
        return "MODERATE"
    return "LOW"


# Generate synthetic patient data for demo
@st.cache_data(ttl=60)
def generate_demo_patients(n_patients: int = 20) -> pd.DataFrame:
    """Generate demo patient data."""
    np.random.seed(42)

    patients = []
    for i in range(n_patients):
        # Some patients are high risk
        is_high_risk = np.random.random() < 0.2

        if is_high_risk:
            risk_score = np.random.uniform(0.6, 0.95)
            hr = np.random.normal(110, 15)
            temp = np.random.normal(38.5, 0.5)
            sbp = np.random.normal(90, 10)
            rr = np.random.normal(26, 4)
            lactate = np.random.uniform(2.5, 6)
        else:
            risk_score = np.random.uniform(0.05, 0.4)
            hr = np.random.normal(78, 12)
            temp = np.random.normal(37, 0.3)
            sbp = np.random.normal(120, 12)
            rr = np.random.normal(16, 3)
            lactate = np.random.uniform(0.5, 1.8)

        patients.append({
            'patient_id': f'P{1001 + i}',
            'name': f'Patient {1001 + i}',
            'age': np.random.randint(35, 85),
            'gender': np.random.choice(['M', 'F']),
            'room': f'{np.random.choice(["ICU", "CCU", "MICU"])}-{np.random.randint(1, 20)}',
            'risk_score': risk_score,
            'risk_level': get_risk_level(risk_score),
            'heart_rate': round(hr, 1),
            'temperature': round(temp, 1),
            'systolic_bp': round(sbp, 1),
            'respiratory_rate': round(rr, 1),
            'spo2': round(np.clip(np.random.normal(96, 3), 85, 100), 1),
            'lactate': round(lactate, 2),
            'wbc': round(np.random.uniform(4, 18), 1),
            'last_update': datetime.now() - timedelta(minutes=np.random.randint(5, 60))
        })

    return pd.DataFrame(patients)


def generate_patient_history(patient_id: str, hours: int = 24) -> pd.DataFrame:
    """Generate patient vital sign history."""
    np.random.seed(hash(patient_id) % 2**32)

    timestamps = [datetime.now() - timedelta(hours=i) for i in range(hours, 0, -1)]

    # Simulate deterioration for some patients
    is_deteriorating = np.random.random() < 0.3

    if is_deteriorating:
        base_hr = 75
        hr_trend = np.linspace(0, 30, hours)
        hr = base_hr + hr_trend + np.random.normal(0, 5, hours)

        base_risk = 0.2
        risk_trend = np.linspace(0, 0.6, hours)
        risk = base_risk + risk_trend + np.random.normal(0, 0.03, hours)
        risk = np.clip(risk, 0, 1)
    else:
        hr = np.random.normal(78, 8, hours)
        risk = np.random.uniform(0.1, 0.3, hours)

    data = {
        'timestamp': timestamps,
        'hour': list(range(hours)),
        'risk_score': risk,
        'heart_rate': hr,
        'temperature': np.random.normal(37, 0.3, hours),
        'systolic_bp': np.random.normal(118, 8, hours),
        'respiratory_rate': np.random.normal(16, 2, hours),
        'spo2': np.clip(np.random.normal(97, 1.5, hours), 88, 100)
    }

    return pd.DataFrame(data)


def render_sidebar():
    """Render sidebar with navigation and filters."""
    st.sidebar.title("Sepsis Monitor")

    page = st.sidebar.radio(
        "Navigation",
        ["Overview", "Patient Monitor", "Alerts", "Analytics", "Settings"]
    )

    st.sidebar.divider()

    # Filters
    st.sidebar.subheader("Filters")

    risk_filter = st.sidebar.multiselect(
        "Risk Level",
        ["LOW", "MODERATE", "HIGH", "CRITICAL"],
        default=["HIGH", "CRITICAL"]
    )

    unit_filter = st.sidebar.multiselect(
        "Unit",
        ["ICU", "CCU", "MICU"],
        default=["ICU", "CCU", "MICU"]
    )

    st.sidebar.divider()

    # System status
    st.sidebar.subheader("System Status")
    st.sidebar.success("Model: Active")
    st.sidebar.info(f"Last refresh: {datetime.now().strftime('%H:%M:%S')}")

    # OpenAI Status
    if get_openai_client():
        st.sidebar.success("AI Summaries: Enabled")
    else:
        st.sidebar.warning("AI Summaries: Disabled")
        st.sidebar.caption("Set OPENAI_API_KEY to enable")

    if st.sidebar.button("Refresh Data"):
        st.cache_data.clear()
        st.rerun()

    return page, risk_filter, unit_filter


def render_overview(patients_df: pd.DataFrame, risk_filter: List[str], unit_filter: List[str]):
    """Render overview dashboard."""
    st.title("Sepsis Early Detection Dashboard")

    # Filter patients
    filtered_df = patients_df[
        (patients_df['risk_level'].isin(risk_filter)) &
        (patients_df['room'].str.split('-').str[0].isin(unit_filter))
    ]

    # AI Summary Section
    with st.expander("AI Overview Summary", expanded=True):
        if st.button("Generate AI Summary", key="overview_ai"):
            with st.spinner("Analyzing patient data..."):
                # Prepare context for AI
                total = len(patients_df)
                critical = len(patients_df[patients_df['risk_level'] == 'CRITICAL'])
                high = len(patients_df[patients_df['risk_level'] == 'HIGH'])
                moderate = len(patients_df[patients_df['risk_level'] == 'MODERATE'])
                low = len(patients_df[patients_df['risk_level'] == 'LOW'])
                avg_risk = patients_df['risk_score'].mean()
                max_risk = patients_df['risk_score'].max()
                avg_lactate = patients_df['lactate'].mean()
                high_lactate = len(patients_df[patients_df['lactate'] > 2])

                context = f"""
                ICU Patient Overview:
                - Total patients: {total}
                - Critical risk: {critical} ({critical/total*100:.1f}%)
                - High risk: {high} ({high/total*100:.1f}%)
                - Moderate risk: {moderate} ({moderate/total*100:.1f}%)
                - Low risk: {low} ({low/total*100:.1f}%)
                - Average risk score: {avg_risk:.1%}
                - Maximum risk score: {max_risk:.1%}
                - Average lactate: {avg_lactate:.2f} mmol/L
                - Patients with elevated lactate (>2): {high_lactate}
                - Units: ICU, CCU, MICU
                """

                prompt = "Provide a brief clinical summary of the current ICU status. Highlight key concerns, patients needing immediate attention, and any patterns you notice. Keep it concise (3-4 bullet points)."

                summary = generate_ai_summary(prompt, context)
                if summary:
                    st.markdown(summary)
                else:
                    st.info("Set OPENAI_API_KEY to enable AI summaries")

    # Summary metrics
    col1, col2, col3, col4 = st.columns(4)

    with col1:
        st.metric(
            "Total Patients",
            len(patients_df),
            delta=None
        )

    with col2:
        high_risk = len(patients_df[patients_df['risk_level'].isin(['HIGH', 'CRITICAL'])])
        st.metric(
            "High Risk",
            high_risk,
            delta=f"{high_risk/len(patients_df)*100:.0f}%",
            delta_color="inverse"
        )

    with col3:
        alerts = len(patients_df[patients_df['risk_score'] >= 0.8])
        st.metric(
            "Active Alerts",
            alerts,
            delta_color="inverse" if alerts > 0 else "normal"
        )

    with col4:
        avg_risk = patients_df['risk_score'].mean()
        st.metric(
            "Avg Risk Score",
            f"{avg_risk:.1%}",
            delta=None
        )

    st.divider()

    # Patient list and risk distribution
    col1, col2 = st.columns([2, 1])

    with col1:
        st.subheader("Patient Risk Overview")

        # Sortable patient table
        display_df = filtered_df[['patient_id', 'room', 'age', 'risk_score', 'risk_level', 'last_update']].copy()
        display_df['risk_score'] = display_df['risk_score'].apply(lambda x: f"{x:.1%}")
        display_df = display_df.sort_values('risk_level', key=lambda x: x.map({
            'CRITICAL': 0, 'HIGH': 1, 'MODERATE': 2, 'LOW': 3
        }))

        # Style the dataframe
        def highlight_risk(row):
            color = get_risk_color(float(row['risk_score'].strip('%')) / 100)
            return [f'background-color: {color}20' for _ in row]

        st.dataframe(
            display_df,
            use_container_width=True,
            hide_index=True,
            column_config={
                'patient_id': 'Patient ID',
                'room': 'Room',
                'age': 'Age',
                'risk_score': 'Risk Score',
                'risk_level': 'Risk Level',
                'last_update': st.column_config.DatetimeColumn(
                    'Last Update',
                    format="HH:mm"
                )
            }
        )

    with col2:
        st.subheader("Risk Distribution")

        # Risk level pie chart
        risk_counts = patients_df['risk_level'].value_counts()
        colors = {
            'LOW': '#00CC66',
            'MODERATE': '#FFD700',
            'HIGH': '#FFA500',
            'CRITICAL': '#FF4B4B'
        }

        fig = px.pie(
            values=risk_counts.values,
            names=risk_counts.index,
            color=risk_counts.index,
            color_discrete_map=colors
        )
        fig.update_layout(
            margin=dict(t=0, b=0, l=0, r=0),
            height=250
        )
        st.plotly_chart(fig, use_container_width=True)

        # Risk score histogram
        fig2 = px.histogram(
            patients_df,
            x='risk_score',
            nbins=20,
            title="Risk Score Distribution"
        )
        fig2.update_layout(
            height=200,
            margin=dict(t=30, b=0, l=0, r=0)
        )
        st.plotly_chart(fig2, use_container_width=True)


def render_patient_monitor(patients_df: pd.DataFrame):
    """Render individual patient monitoring view."""
    st.title("Patient Monitor")

    # Patient selector
    col1, col2 = st.columns([1, 3])

    with col1:
        patient_id = st.selectbox(
            "Select Patient",
            patients_df['patient_id'].tolist(),
            format_func=lambda x: f"{x} - {patients_df[patients_df['patient_id']==x]['room'].values[0]}"
        )

    patient = patients_df[patients_df['patient_id'] == patient_id].iloc[0]

    # Patient header
    with col2:
        risk_color = get_risk_color(patient['risk_score'])
        st.markdown(f"""
        <div style="background-color: {risk_color}20; padding: 10px; border-radius: 5px; border-left: 4px solid {risk_color};">
            <h3 style="margin: 0;">{patient['patient_id']} - {patient['room']}</h3>
            <p style="margin: 0;">Age: {patient['age']} | Gender: {patient['gender']} | Risk: {patient['risk_level']} ({patient['risk_score']:.1%})</p>
        </div>
        """, unsafe_allow_html=True)

    st.divider()

    # Vital signs
    st.subheader("Current Vital Signs")
    cols = st.columns(6)

    vitals = [
        ("HR", f"{patient['heart_rate']:.0f}", "bpm", patient['heart_rate'] > 100 or patient['heart_rate'] < 60),
        ("Temp", f"{patient['temperature']:.1f}", "C", patient['temperature'] > 38 or patient['temperature'] < 36),
        ("BP", f"{patient['systolic_bp']:.0f}", "mmHg", patient['systolic_bp'] < 90),
        ("RR", f"{patient['respiratory_rate']:.0f}", "/min", patient['respiratory_rate'] > 22),
        ("SpO2", f"{patient['spo2']:.0f}", "%", patient['spo2'] < 94),
        ("Lactate", f"{patient['lactate']:.1f}", "mmol/L", patient['lactate'] > 2)
    ]

    for col, (label, value, unit, is_abnormal) in zip(cols, vitals):
        with col:
            color = "#FF4B4B" if is_abnormal else "#00CC66"
            st.markdown(f"""
            <div style="text-align: center; padding: 10px; background-color: {color}10; border-radius: 5px;">
                <p style="margin: 0; font-size: 12px; color: gray;">{label}</p>
                <p style="margin: 0; font-size: 24px; font-weight: bold; color: {color};">{value}</p>
                <p style="margin: 0; font-size: 12px; color: gray;">{unit}</p>
            </div>
            """, unsafe_allow_html=True)

    st.divider()

    # Risk trajectory
    st.subheader("Risk Trajectory (24 hours)")
    history = generate_patient_history(patient_id)

    fig = go.Figure()

    # Add risk score line
    fig.add_trace(go.Scatter(
        x=history['timestamp'],
        y=history['risk_score'],
        mode='lines+markers',
        name='Risk Score',
        line=dict(color='#FF4B4B', width=2),
        fill='tozeroy',
        fillcolor='rgba(255, 75, 75, 0.1)'
    ))

    # Add threshold lines
    fig.add_hline(y=0.8, line_dash="dash", line_color="red", annotation_text="Critical")
    fig.add_hline(y=0.6, line_dash="dash", line_color="orange", annotation_text="High")
    fig.add_hline(y=0.3, line_dash="dash", line_color="yellow", annotation_text="Moderate")

    fig.update_layout(
        height=300,
        margin=dict(t=0, b=0),
        yaxis=dict(title="Risk Score", range=[0, 1]),
        xaxis=dict(title="Time")
    )

    st.plotly_chart(fig, use_container_width=True)

    # Vital trends
    st.subheader("Vital Sign Trends")

    vital_choice = st.selectbox(
        "Select Vital Sign",
        ["heart_rate", "temperature", "systolic_bp", "respiratory_rate", "spo2"]
    )

    fig2 = px.line(
        history,
        x='timestamp',
        y=vital_choice,
        title=f"{vital_choice.replace('_', ' ').title()} Over Time"
    )
    fig2.update_layout(height=250)
    st.plotly_chart(fig2, use_container_width=True)

    # Risk factors
    st.subheader("Risk Factor Analysis")

    col1, col2 = st.columns(2)

    with col1:
        st.markdown("**Factors Increasing Risk:**")

        risk_factors = []
        if patient['heart_rate'] > 100:
            risk_factors.append(f"- Tachycardia (HR: {patient['heart_rate']:.0f})")
        if patient['temperature'] > 38:
            risk_factors.append(f"- Fever (Temp: {patient['temperature']:.1f}°C)")
        if patient['systolic_bp'] < 90:
            risk_factors.append(f"- Hypotension (SBP: {patient['systolic_bp']:.0f})")
        if patient['respiratory_rate'] > 22:
            risk_factors.append(f"- Tachypnea (RR: {patient['respiratory_rate']:.0f})")
        if patient['lactate'] > 2:
            risk_factors.append(f"- Elevated Lactate ({patient['lactate']:.1f} mmol/L)")

        if risk_factors:
            for factor in risk_factors:
                st.markdown(factor)
        else:
            st.info("No major risk factors identified")

    with col2:
        st.markdown("**Protective Factors:**")

        protective = []
        if patient['spo2'] >= 95:
            protective.append(f"- Good oxygenation (SpO2: {patient['spo2']:.0f}%)")
        if 60 <= patient['heart_rate'] <= 100:
            protective.append(f"- Normal heart rate (HR: {patient['heart_rate']:.0f})")
        if patient['systolic_bp'] >= 110:
            protective.append(f"- Adequate blood pressure (SBP: {patient['systolic_bp']:.0f})")

        if protective:
            for factor in protective:
                st.markdown(factor)
        else:
            st.warning("Limited protective factors")

    # AI Clinical Summary
    st.divider()
    st.subheader("AI Clinical Assessment")

    if st.button("Generate AI Assessment", key="patient_ai"):
        with st.spinner("Analyzing patient data..."):
            context = f"""
            Patient: {patient['patient_id']}
            Demographics: Age {patient['age']}, Gender {patient['gender']}
            Location: {patient['room']}

            Current Vitals:
            - Heart Rate: {patient['heart_rate']:.0f} bpm (Normal: 60-100)
            - Temperature: {patient['temperature']:.1f}°C (Normal: 36-38)
            - Systolic BP: {patient['systolic_bp']:.0f} mmHg (Normal: >90)
            - Respiratory Rate: {patient['respiratory_rate']:.0f}/min (Normal: 12-20)
            - SpO2: {patient['spo2']:.0f}% (Normal: >94%)
            - Lactate: {patient['lactate']:.1f} mmol/L (Normal: <2)
            - WBC: {patient['wbc']:.1f} ×10⁹/L (Normal: 4-12)

            Risk Assessment:
            - Sepsis Risk Score: {patient['risk_score']:.1%}
            - Risk Level: {patient['risk_level']}

            Risk Trajectory: {'Deteriorating' if history['risk_score'].iloc[-1] > history['risk_score'].iloc[0] + 0.1 else 'Stable/Improving'}
            """

            prompt = """Provide a comprehensive clinical assessment for this patient including:
            1. Current clinical status summary (1-2 sentences)
            2. Key concerns based on vitals and risk score
            3. Recommended monitoring priorities
            4. Suggested interventions if risk is elevated
            Keep the response clinically focused and actionable."""

            summary = generate_ai_summary(prompt, context, max_tokens=400)
            if summary:
                st.markdown(summary)
            else:
                st.info("Set OPENAI_API_KEY to enable AI clinical assessments")


def render_alerts(patients_df: pd.DataFrame):
    """Render alerts view."""
    st.title("Active Alerts")

    # Get high-risk patients
    alerts_df = patients_df[patients_df['risk_score'] >= config['dashboard']['risk_thresholds']['high']]
    alerts_df = alerts_df.sort_values('risk_score', ascending=False)

    if len(alerts_df) == 0:
        st.success("No active alerts at this time.")
        return

    st.error(f"{len(alerts_df)} patients require immediate attention")

    # AI Triage Summary
    with st.expander("AI Triage Recommendations", expanded=True):
        if st.button("Generate Triage Analysis", key="alerts_ai"):
            with st.spinner("Analyzing high-risk patients..."):
                # Prepare alert context
                alert_details = []
                for _, p in alerts_df.iterrows():
                    alert_details.append(f"""
                    - {p['patient_id']} ({p['room']}): Risk {p['risk_score']:.1%}, HR {p['heart_rate']:.0f}, Temp {p['temperature']:.1f}°C, BP {p['systolic_bp']:.0f}, Lactate {p['lactate']:.1f}""")

                context = f"""
                Active Sepsis Alerts: {len(alerts_df)} patients

                Patient Details:
                {''.join(alert_details)}

                Threshold for alert: Risk score >= {config['dashboard']['risk_thresholds']['high']}
                """

                prompt = """Based on these high-risk sepsis alerts, provide:
                1. Recommended priority order for clinical review (which patient first and why)
                2. Common patterns across these patients
                3. Immediate actions to consider for the highest-risk patient
                4. Resource allocation suggestions (staffing, monitoring equipment)
                Be concise and actionable for ICU staff."""

                summary = generate_ai_summary(prompt, context, max_tokens=450)
                if summary:
                    st.markdown(summary)
                else:
                    st.info("Set OPENAI_API_KEY to enable AI triage recommendations")

    st.divider()

    for _, patient in alerts_df.iterrows():
        with st.expander(f"[!] {patient['patient_id']} - {patient['room']} (Risk: {patient['risk_score']:.1%})", expanded=True):
            col1, col2, col3 = st.columns([2, 2, 1])

            with col1:
                st.markdown(f"""
                **Patient Info:**
                - Age: {patient['age']}
                - Gender: {patient['gender']}
                - Last Update: {patient['last_update'].strftime('%H:%M')}
                """)

            with col2:
                st.markdown(f"""
                **Key Vitals:**
                - HR: {patient['heart_rate']:.0f} bpm
                - Temp: {patient['temperature']:.1f}°C
                - BP: {patient['systolic_bp']:.0f} mmHg
                - Lactate: {patient['lactate']:.1f} mmol/L
                """)

            with col3:
                st.button("View Details", key=f"view_{patient['patient_id']}")
                st.button("Acknowledge", key=f"ack_{patient['patient_id']}")


def render_analytics(patients_df: pd.DataFrame):
    """Render analytics dashboard."""
    st.title("Analytics")

    # AI Analytics Summary
    with st.expander("AI Data Insights", expanded=True):
        if st.button("Generate Analytics Insights", key="analytics_ai"):
            with st.spinner("Analyzing patterns..."):
                # Compute statistics
                numeric_cols = ['risk_score', 'heart_rate', 'temperature', 'systolic_bp', 'respiratory_rate', 'lactate', 'wbc']
                stats = patients_df[numeric_cols].describe()

                # Compute correlations
                corr = patients_df[numeric_cols].corr()['risk_score'].drop('risk_score').sort_values(ascending=False)

                # Unit breakdown
                unit_stats = patients_df.groupby(patients_df['room'].str.split('-').str[0]).agg({
                    'risk_score': ['mean', 'max', 'count']
                }).round(3)

                # Age analysis
                age_risk_corr = patients_df['age'].corr(patients_df['risk_score'])

                context = f"""
                Patient Analytics Summary:

                Total Patients: {len(patients_df)}

                Risk Score Statistics:
                - Mean: {stats['risk_score']['mean']:.1%}
                - Std: {stats['risk_score']['std']:.1%}
                - Min: {stats['risk_score']['min']:.1%}
                - Max: {stats['risk_score']['max']:.1%}

                Top Correlations with Risk Score:
                {corr.head(5).to_string()}

                Unit-Level Statistics:
                {unit_stats.to_string()}

                Age-Risk Correlation: {age_risk_corr:.3f}

                Vital Sign Ranges:
                - Heart Rate: {stats['heart_rate']['min']:.0f}-{stats['heart_rate']['max']:.0f} (mean: {stats['heart_rate']['mean']:.0f})
                - Temperature: {stats['temperature']['min']:.1f}-{stats['temperature']['max']:.1f} (mean: {stats['temperature']['mean']:.1f})
                - Lactate: {stats['lactate']['min']:.1f}-{stats['lactate']['max']:.1f} (mean: {stats['lactate']['mean']:.1f})
                """

                prompt = """Analyze this ICU patient data and provide insights:
                1. Key statistical findings and their clinical significance
                2. Which vital signs are most predictive of sepsis risk?
                3. Are there unit-specific patterns that need attention?
                4. Recommendations for improving patient outcomes based on these patterns
                Focus on actionable insights for clinical quality improvement."""

                summary = generate_ai_summary(prompt, context, max_tokens=450)
                if summary:
                    st.markdown(summary)
                else:
                    st.info("Set OPENAI_API_KEY to enable AI analytics insights")

    st.divider()

    col1, col2 = st.columns(2)

    with col1:
        st.subheader("Risk Score Distribution by Unit")

        fig = px.box(
            patients_df,
            x=patients_df['room'].str.split('-').str[0],
            y='risk_score',
            color=patients_df['room'].str.split('-').str[0],
            title=""
        )
        fig.update_layout(height=300)
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        st.subheader("Risk Factors Correlation")

        # Simple correlation heatmap
        numeric_cols = ['risk_score', 'heart_rate', 'temperature', 'systolic_bp', 'respiratory_rate', 'lactate']
        corr = patients_df[numeric_cols].corr()

        fig = px.imshow(
            corr,
            text_auto='.2f',
            aspect='auto',
            color_continuous_scale='RdBu'
        )
        fig.update_layout(height=300)
        st.plotly_chart(fig, use_container_width=True)

    st.subheader("Age vs Risk Score")
    fig = px.scatter(
        patients_df,
        x='age',
        y='risk_score',
        color='risk_level',
        color_discrete_map={
            'LOW': '#00CC66',
            'MODERATE': '#FFD700',
            'HIGH': '#FFA500',
            'CRITICAL': '#FF4B4B'
        },
        size='lactate',
        hover_data=['patient_id', 'room']
    )
    fig.update_layout(height=400)
    st.plotly_chart(fig, use_container_width=True)


def render_settings():
    """Render settings page."""
    st.title("Settings")

    st.subheader("Alert Thresholds")

    col1, col2 = st.columns(2)

    with col1:
        high_threshold = st.slider(
            "High Risk Threshold",
            0.0, 1.0,
            config['dashboard']['risk_thresholds']['high'],
            0.05
        )

        medium_threshold = st.slider(
            "Moderate Risk Threshold",
            0.0, 1.0,
            config['dashboard']['risk_thresholds']['medium'],
            0.05
        )

    with col2:
        low_threshold = st.slider(
            "Low Risk Threshold",
            0.0, 1.0,
            config['dashboard']['risk_thresholds']['low'],
            0.05
        )

        refresh_rate = st.slider(
            "Auto-refresh (seconds)",
            10, 300,
            30,
            10
        )

    st.divider()

    st.subheader("Notification Settings")

    st.checkbox("Enable email alerts", value=True)
    st.checkbox("Enable SMS alerts", value=False)
    st.checkbox("Enable sound alerts", value=True)

    st.divider()

    if st.button("Save Settings"):
        st.success("Settings saved successfully!")


def main():
    """Main application."""
    # Generate demo data
    patients_df = generate_demo_patients()

    # Render sidebar and get selections
    page, risk_filter, unit_filter = render_sidebar()

    # Render selected page
    if page == "Overview":
        render_overview(patients_df, risk_filter, unit_filter)
    elif page == "Patient Monitor":
        render_patient_monitor(patients_df)
    elif page == "Alerts":
        render_alerts(patients_df)
    elif page == "Analytics":
        render_analytics(patients_df)
    elif page == "Settings":
        render_settings()


if __name__ == "__main__":
    main()
