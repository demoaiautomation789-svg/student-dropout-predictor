import streamlit as st
import pandas as pd
import numpy as np
import joblib
import os
import plotly.graph_objects as go

# Page config
st.set_page_config(
    page_title="Student Dropout Predictor",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# Custom CSS
st.markdown("""
<style>
    .main-header {
        text-align: center;
        padding: 1.5rem 1rem;
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        border-radius: 15px;
        margin-bottom: 2rem;
    }
    .main-header h1 {
        color: white;
        font-size: 2.2rem;
        margin-bottom: 0.3rem;
    }
    .main-header p {
        color: #e0e0f0;
        font-size: 1rem;
    }
    .result-safe {
        background: linear-gradient(135deg, #56ab2f 0%, #a8e063 100%);
        padding: 1.5rem;
        border-radius: 15px;
        text-align: center;
        color: white;
    }
    .result-risk {
        background: linear-gradient(135deg, #eb3349 0%, #f45c43 100%);
        padding: 1.5rem;
        border-radius: 15px;
        text-align: center;
        color: white;
    }
    .stButton>button {
        width: 100%;
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: white;
        font-weight: bold;
        border-radius: 10px;
        padding: 0.6rem;
        border: none;
        font-size: 1.05rem;
    }
    @media (max-width: 640px) {
        .main-header h1 { font-size: 1.6rem; }
        .main-header p { font-size: 0.85rem; }
    }
</style>
""", unsafe_allow_html=True)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

@st.cache_resource
def load_artifacts():
    model = joblib.load(os.path.join(BASE_DIR, 'best_model.pkl'))
    scaler = joblib.load(os.path.join(BASE_DIR, 'scaler.pkl'))
    encoders = joblib.load(os.path.join(BASE_DIR, 'encoders.pkl'))
    return model, scaler, encoders

model, scaler, encoders = load_artifacts()

st.markdown("""
<div class="main-header">
    <h1>🎓 Student Dropout Predictor</h1>
    <p>AI-powered early warning system for at-risk students</p>
</div>
""", unsafe_allow_html=True)

FEATURE_ORDER = ['Age', 'Gender', 'Family_Income', 'Internet_Access', 'Study_Hours_per_Day',
                  'Attendance_Rate', 'Assignment_Delay_Days', 'Travel_Time_Minutes',
                  'Part_Time_Job', 'Scholarship', 'Stress_Index', 'GPA', 'Semester_GPA',
                  'CGPA', 'Semester', 'Department', 'Parental_Education']

# Stress level dropdown mapping (label -> representative numeric value used by model)
STRESS_MAP = {
    "Low": 2.0,
    "Normal": 5.0,
    "High": 7.5,
    "Very High": 9.5
}

with st.expander("👤 Personal & Demographic Info", expanded=True):
    col1, col2 = st.columns(2)
    with col1:
        age = st.number_input("Age", min_value=17, max_value=30, value=21, step=1,
                               help="Student's current age in years.")
        gender = st.selectbox("Gender", ["Male", "Female"],
                               help="Student's gender as recorded in enrollment records.")
    with col2:
        family_income = st.number_input("Monthly Family Income (Rs.)", min_value=10000, max_value=400000,
                                         value=35000, step=1000,
                                         help="Total monthly household income. Lower income can increase financial pressure and dropout risk.")
        parental_education = st.selectbox("Parental Education", list(encoders['Parental_Education'].classes_),
                                           help="Highest education level completed by either parent. Higher parental education often correlates with more academic support at home.")

with st.expander("📚 Academic Info", expanded=True):
    col1, col2 = st.columns(2)
    with col1:
        semester = st.selectbox("Current Semester", ["Year 1", "Year 2", "Year 3", "Year 4"],
                                 help="The academic year the student is currently enrolled in.")
        department = st.selectbox("Department", list(encoders['Department'].classes_),
                                   help="Student's field of study/department.")
        gpa = st.number_input("GPA (current)", min_value=0.0, max_value=4.0, value=2.5, step=0.05,
                               help="Grade Point Average for the current term, on a 4.0 scale.")
    with col2:
        semester_gpa = st.number_input("Semester GPA", min_value=0.0, max_value=4.0, value=2.5, step=0.05,
                                        help="GPA achieved specifically in the most recent semester.")
        cgpa = st.number_input("CGPA (cumulative)", min_value=0.0, max_value=4.0, value=2.5, step=0.05,
                                help="Cumulative GPA across all completed semesters. Strongest single predictor of dropout in this model.")

with st.expander("📊 Behavior & Lifestyle", expanded=True):
    col1, col2 = st.columns(2)
    with col1:
        attendance = st.slider("Attendance Rate (%)", 0.0, 100.0, 80.0, 1.0,
                                help="Percentage of classes attended. Low attendance is one of the strongest dropout warning signs.")
        study_hours = st.slider("Study Hours per Day", 0.0, 10.0, 4.0, 0.5,
                                 help="Average number of hours the student studies per day outside class.")
        assignment_delay = st.slider("Avg Assignment Delay (days)", 0, 10, 2, 1,
                                      help="Average number of days assignments are submitted late. Frequent delays can signal disengagement.")
    with col2:
        travel_time = st.slider("Daily Commute (minutes)", 0, 120, 30, 5,
                                 help="Time spent traveling to campus each day. Long commutes can add fatigue and reduce study time.")
        stress_label = st.selectbox("Stress Level", list(STRESS_MAP.keys()),
                                     help="Student's self-reported stress level. Higher stress is linked to higher dropout risk in this model.")

with st.expander("💼 Other Factors", expanded=True):
    col1, col2, col3 = st.columns(3)
    with col1:
        internet_access = st.selectbox("Internet Access", ["Yes", "No"],
                                        help="Whether the student has reliable internet access at home.")
    with col2:
        part_time_job = st.selectbox("Part-Time Job", ["Yes", "No"],
                                      help="Whether the student works a part-time job alongside studies.")
    with col3:
        scholarship = st.selectbox("Scholarship", ["Yes", "No"],
                                    help="Whether the student currently holds a scholarship.")

st.markdown("<br>", unsafe_allow_html=True)
predict_btn = st.button("🔍 Predict Dropout Risk")

if predict_btn:
    stress_index = STRESS_MAP[stress_label]

    input_dict = {
        'Age': age,
        'Gender': encoders['Gender'].transform([gender])[0],
        'Family_Income': family_income,
        'Internet_Access': encoders['Internet_Access'].transform([internet_access])[0],
        'Study_Hours_per_Day': study_hours,
        'Attendance_Rate': attendance,
        'Assignment_Delay_Days': assignment_delay,
        'Travel_Time_Minutes': travel_time,
        'Part_Time_Job': encoders['Part_Time_Job'].transform([part_time_job])[0],
        'Scholarship': encoders['Scholarship'].transform([scholarship])[0],
        'Stress_Index': stress_index,
        'GPA': gpa,
        'Semester_GPA': semester_gpa,
        'CGPA': cgpa,
        'Semester': encoders['Semester'].transform([semester])[0],
        'Department': encoders['Department'].transform([department])[0],
        'Parental_Education': encoders['Parental_Education'].transform([parental_education])[0],
    }

    input_df = pd.DataFrame([input_dict])[FEATURE_ORDER]
    input_scaled = scaler.transform(input_df)

    prediction = model.predict(input_scaled)[0]
    probability = model.predict_proba(input_scaled)[0][1]

    st.markdown("<br>", unsafe_allow_html=True)

    if prediction == 1:
        st.markdown(f"""
        <div class="result-risk">
            <h2>⚠️ High Dropout Risk</h2>
            <h1>{probability*100:.1f}%</h1>
            <p>This student shows patterns similar to those who dropped out.</p>
        </div>
        """, unsafe_allow_html=True)
    else:
        st.markdown(f"""
        <div class="result-safe">
            <h2>✅ Low Dropout Risk</h2>
            <h1>{(1-probability)*100:.1f}%</h1>
            <p>This student shows patterns similar to those who stayed enrolled.</p>
        </div>
        """, unsafe_allow_html=True)

    st.progress(float(probability))
    st.caption(f"Model confidence — Dropout probability: {probability*100:.2f}%")

    # Explainability graph: which factors pushed this specific prediction which way
    st.markdown("### 📈 Why This Prediction Was Made")

    contributions = model.coef_[0] * input_scaled[0]
    contrib_series = pd.Series(contributions, index=FEATURE_ORDER).sort_values()

    bar_colors = ['#eb3349' if v > 0 else '#56ab2f' for v in contrib_series.values]

    fig = go.Figure(go.Bar(
        x=contrib_series.values,
        y=contrib_series.index,
        orientation='h',
        marker=dict(color=bar_colors, line=dict(width=0)),
        text=[f"{v:+.2f}" for v in contrib_series.values],
        textposition='outside',
        hovertemplate='%{y}: %{x:.3f}<extra></extra>'
    ))

    fig.update_layout(
        title=dict(text="Feature Contribution for This Student", x=0.5, xanchor='center',
                    font=dict(size=18)),
        xaxis_title="Contribution to Dropout Risk",
        yaxis_title=None,
        plot_bgcolor='rgba(0,0,0,0)',
        paper_bgcolor='rgba(0,0,0,0)',
        height=520,
        margin=dict(l=10, r=30, t=60, b=40),
        xaxis=dict(zeroline=True, zerolinecolor='rgba(0,0,0,0.4)', zerolinewidth=1.5,
                   gridcolor='rgba(0,0,0,0.06)'),
        font=dict(size=13)
    )

    st.plotly_chart(fig, use_container_width=True)

    col_a, col_b = st.columns(2)
    with col_a:
        st.markdown("🔴 **Red bars** — increase dropout risk")
    with col_b:
        st.markdown("🟢 **Green bars** — decrease dropout risk (help retention)")

    st.caption("This chart shows how much each of this student's entered values pushed the prediction toward dropout or toward retention.")

st.markdown("<br><hr>", unsafe_allow_html=True)
st.caption("Built with Logistic Regression • Scikit-learn • Streamlit")