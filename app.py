import streamlit as st
import pandas as pd
import joblib

# Page config
st.set_page_config(
    page_title="CardioScan AI · Heart Risk Predictor",
    page_icon="❤️",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# Load models
@st.cache_resource
def load_models():
    model   = joblib.load("KNN_heart.pkl")
    scaler  = joblib.load("scaler.pkl")
    columns = joblib.load("columns.pkl")
    return model, scaler, columns

model, scaler, expected_columns = load_models()

# ── Global CSS
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800;900&display=swap');

*, *::before, *::after { box-sizing: border-box; margin: 0; padding: 0; }

html, body, [data-testid="stAppViewContainer"] {
    font-family: 'Inter', sans-serif !important;
    background: #0a0a0f !important;
    color: #f0f0f5 !important;
}

[data-testid="stAppViewContainer"] {
    background: radial-gradient(ellipse 80% 50% at 20% 10%, rgba(220,38,38,0.18) 0%, transparent 60%),
                radial-gradient(ellipse 60% 40% at 80% 80%, rgba(139,0,0,0.12) 0%, transparent 55%),
                #0a0a0f !important;
    min-height: 100vh;
}

[data-testid="stHeader"] { display: none !important; }
footer { display: none !important; }
#MainMenu { display: none !important; }
[data-testid="stToolbar"] { display: none !important; }

.main .block-container {
    padding: 0 !important;
    max-width: 100% !important;
}

.hero-section {
    display: flex;
    flex-direction: column;
    align-items: center;
    justify-content: center;
    padding: 72px 24px 48px;
    text-align: center;
    position: relative;
}

.hero-badge {
    display: inline-flex;
    align-items: center;
    gap: 8px;
    background: rgba(220,38,38,0.12);
    border: 1px solid rgba(220,38,38,0.35);
    border-radius: 100px;
    padding: 6px 16px;
    font-size: 12px;
    font-weight: 600;
    letter-spacing: 1.2px;
    text-transform: uppercase;
    color: #ef4444;
    margin-bottom: 24px;
}

.hero-badge::before {
    content: '';
    width: 6px; height: 6px;
    border-radius: 50%;
    background: #ef4444;
    box-shadow: 0 0 8px #ef4444;
    animation: pulse-dot 1.8s ease-in-out infinite;
}

@keyframes pulse-dot {
    0%, 100% { opacity: 1; transform: scale(1); }
    50%       { opacity: 0.5; transform: scale(1.4); }
}

.hero-title {
    font-size: clamp(2.2rem, 6vw, 4.2rem);
    font-weight: 900;
    line-height: 1.08;
    letter-spacing: -2px;
    color: #ffffff;
    margin-bottom: 8px;
}

.hero-title .highlight {
    background: linear-gradient(135deg, #ef4444 0%, #dc2626 40%, #b91c1c 100%);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    background-clip: text;
}

.hero-sub {
    font-size: 1rem;
    color: rgba(255,255,255,0.45);
    font-weight: 400;
    max-width: 460px;
    line-height: 1.6;
    margin-top: 16px;
}

.stat-strip {
    display: flex;
    justify-content: center;
    gap: 0;
    margin: 48px auto 0;
    max-width: 700px;
    width: 100%;
    border: 1px solid rgba(255,255,255,0.07);
    border-radius: 16px;
    overflow: hidden;
    background: rgba(255,255,255,0.03);
    backdrop-filter: blur(20px);
}

.stat-item {
    flex: 1;
    text-align: center;
    padding: 22px 12px;
    border-right: 1px solid rgba(255,255,255,0.07);
}
.stat-item:last-child { border-right: none; }

.stat-value {
    font-size: 1.7rem;
    font-weight: 800;
    color: #ef4444;
    letter-spacing: -1px;
    line-height: 1;
}
.stat-label {
    font-size: 0.72rem;
    color: rgba(255,255,255,0.4);
    text-transform: uppercase;
    letter-spacing: 0.9px;
    margin-top: 4px;
    font-weight: 500;
}

.section {
    max-width: 1100px;
    margin: 0 auto;
    padding: 0 28px 60px;
}

.section-header {
    display: flex;
    align-items: center;
    gap: 12px;
    margin-bottom: 28px;
}

.section-num {
    width: 32px; height: 32px;
    border-radius: 8px;
    background: linear-gradient(135deg, #dc2626, #7f1d1d);
    display: flex; align-items: center; justify-content: center;
    font-size: 0.78rem;
    font-weight: 700;
    color: #fff;
    flex-shrink: 0;
}

.section-title {
    font-size: 1.15rem;
    font-weight: 700;
    color: #fff;
    letter-spacing: -0.4px;
}

.section-desc {
    font-size: 0.82rem;
    color: rgba(255,255,255,0.4);
    margin-top: 2px;
}

.divider {
    height: 1px;
    background: linear-gradient(90deg, transparent, rgba(220,38,38,0.3), transparent);
    margin: 8px 0 52px;
    max-width: 1100px;
    margin-left: auto;
    margin-right: auto;
}

[data-testid="stSlider"] label,
[data-testid="stSelectbox"] label,
[data-testid="stNumberInput"] label {
    font-size: 0.78rem !important;
    font-weight: 600 !important;
    text-transform: uppercase !important;
    letter-spacing: 0.9px !important;
    color: rgba(255,255,255,0.5) !important;
    margin-bottom: 4px !important;
}

[data-testid="stSelectbox"] > div > div,
[data-testid="stNumberInput"] input {
    background: rgba(255,255,255,0.05) !important;
    border: 1px solid rgba(255,255,255,0.1) !important;
    border-radius: 10px !important;
    color: #fff !important;
    font-family: 'Inter', sans-serif !important;
    font-size: 0.9rem !important;
    font-weight: 500 !important;
}

[data-testid="stButton"] > button {
    width: 100% !important;
    background: linear-gradient(135deg, #dc2626 0%, #b91c1c 100%) !important;
    color: #fff !important;
    border: none !important;
    border-radius: 12px !important;
    padding: 16px 32px !important;
    font-size: 1rem !important;
    font-weight: 700 !important;
    letter-spacing: 0.5px !important;
    font-family: 'Inter', sans-serif !important;
    cursor: pointer !important;
    box-shadow: 0 0 24px rgba(220,38,38,0.35), 0 4px 14px rgba(0,0,0,0.4) !important;
    margin-top: 8px !important;
    transition: transform 0.15s, box-shadow 0.15s !important;
}
[data-testid="stButton"] > button:hover {
    transform: translateY(-2px) !important;
    box-shadow: 0 0 36px rgba(220,38,38,0.5), 0 8px 22px rgba(0,0,0,0.45) !important;
}

.glass-card {
    background: rgba(255,255,255,0.04);
    border: 1px solid rgba(255,255,255,0.08);
    border-radius: 16px;
    padding: 22px 20px;
    backdrop-filter: blur(16px);
    margin-bottom: 24px;
}

.pill {
    display: inline-block;
    background: rgba(255,255,255,0.07);
    border: 1px solid rgba(255,255,255,0.1);
    border-radius: 100px;
    padding: 5px 14px;
    font-size: 0.76rem;
    color: rgba(255,255,255,0.55);
    font-weight: 500;
    margin: 3px;
}

.result-high {
    background: linear-gradient(135deg, rgba(220,38,38,0.18), rgba(127,29,29,0.12));
    border: 1px solid rgba(220,38,38,0.45);
    border-radius: 20px;
    padding: 36px 32px;
    text-align: center;
    margin-top: 24px;
    backdrop-filter: blur(20px);
}

.result-low {
    background: linear-gradient(135deg, rgba(22,163,74,0.15), rgba(20,83,45,0.1));
    border: 1px solid rgba(22,163,74,0.4);
    border-radius: 20px;
    padding: 36px 32px;
    text-align: center;
    margin-top: 24px;
    backdrop-filter: blur(20px);
}

.result-title-high {
    font-size: 1.6rem;
    font-weight: 800;
    color: #ef4444;
    letter-spacing: -0.5px;
    margin-bottom: 8px;
}

.result-title-low {
    font-size: 1.6rem;
    font-weight: 800;
    color: #4ade80;
    letter-spacing: -0.5px;
    margin-bottom: 8px;
}

.result-desc {
    font-size: 0.9rem;
    color: rgba(255,255,255,0.55);
    line-height: 1.6;
    max-width: 380px;
    margin: 0 auto;
}

.top-nav {
    display: flex;
    align-items: center;
    justify-content: space-between;
    padding: 18px 36px;
    border-bottom: 1px solid rgba(255,255,255,0.06);
    background: rgba(10,10,15,0.85);
    backdrop-filter: blur(20px);
    position: sticky;
    top: 0;
    z-index: 999;
}

.nav-logo {
    display: flex;
    align-items: center;
    gap: 10px;
    font-size: 1rem;
    font-weight: 800;
    color: #fff;
    letter-spacing: -0.5px;
}

.nav-logo-dot {
    width: 8px; height: 8px;
    border-radius: 50%;
    background: #ef4444;
    box-shadow: 0 0 10px #ef4444;
}

.model-badge {
    background: rgba(220,38,38,0.12);
    border: 1px solid rgba(220,38,38,0.3);
    border-radius: 8px;
    padding: 6px 14px;
    font-size: 0.76rem;
    font-weight: 600;
    color: #ef4444;
    letter-spacing: 0.5px;
}

::-webkit-scrollbar { width: 5px; }
::-webkit-scrollbar-track { background: #0a0a0f; }
::-webkit-scrollbar-thumb { background: #dc2626; border-radius: 4px; }

[data-testid="stHorizontalBlock"] {
    gap: 20px !important;
    align-items: start !important;
}
</style>
""", unsafe_allow_html=True)

# NAV BAR
st.markdown("""
<div class="top-nav">
    <div class="nav-logo">
        <div class="nav-logo-dot"></div>
        CardioScan <span style="color:#ef4444">AI</span>
    </div>
    <div style="font-size:0.72rem;text-transform:uppercase;letter-spacing:1px;color:rgba(255,255,255,0.35);font-weight:600;">Heart Risk Analysis Platform</div>
    <div class="model-badge">KNN · v1.0</div>
</div>
""", unsafe_allow_html=True)

# HERO
st.markdown("""
<div class="hero-section">
    <div class="hero-badge">AI-Powered Cardiac Assessment</div>
    <div class="hero-title">
        Predict Your <span class="highlight">Heart Disease</span><br>Risk in Seconds
    </div>
    <div class="hero-sub">
        Enter your clinical parameters below and get an instant AI-powered risk assessment using our trained K-Nearest Neighbour model.
    </div>
    <div class="stat-strip">
        <div class="stat-item">
            <div class="stat-value">918</div>
            <div class="stat-label">Training Samples</div>
        </div>
        <div class="stat-item">
            <div class="stat-value">11</div>
            <div class="stat-label">Clinical Features</div>
        </div>
        <div class="stat-item">
            <div class="stat-value">~87%</div>
            <div class="stat-label">Model Accuracy</div>
        </div>
        <div class="stat-item">
            <div class="stat-value">KNN</div>
            <div class="stat-label">Algorithm</div>
        </div>
    </div>
</div>
""", unsafe_allow_html=True)

# ─── FORM SECTION ──────────────────────────────────────────────────────────────
st.markdown('<div class="section">', unsafe_allow_html=True)

# Section 1
st.markdown("""
<div class="section-header">
    <div class="section-num">01</div>
    <div>
        <div class="section-title">Patient Demographics</div>
        <div class="section-desc">Basic personal and physiological information</div>
    </div>
</div>
""", unsafe_allow_html=True)

col1, col2, col3 = st.columns(3)
with col1:
    age = st.slider("Age (years)", 18, 100, 45, key="age")
with col2:
    sex = st.selectbox("Biological Sex", ["Male", "Female"], key="sex")
with col3:
    fasting_bs = st.selectbox("Fasting Blood Sugar > 120 mg/dL", ["No (0)", "Yes (1)"], key="fbs")

st.markdown('<div class="divider"></div>', unsafe_allow_html=True)

# Section 2
st.markdown("""
<div class="section-header">
    <div class="section-num">02</div>
    <div>
        <div class="section-title">Cardiovascular Markers</div>
        <div class="section-desc">Resting vitals and blood chemistry</div>
    </div>
</div>
""", unsafe_allow_html=True)

col4, col5 = st.columns(2)
with col4:
    resting_bp = st.slider("Resting Blood Pressure (mm Hg)", 80, 200, 120, key="rbp")
with col5:
    cholesterol = st.slider("Cholesterol (mg/dL)", 100, 600, 200, key="chol")

col6, col7 = st.columns(2)
with col6:
    max_hr = st.slider("Maximum Heart Rate Achieved", 60, 220, 150, key="mhr")
with col7:
    oldpeak = st.slider("Oldpeak – ST Depression", 0.0, 6.0, 1.0, step=0.1, key="op")

st.markdown('<div class="divider"></div>', unsafe_allow_html=True)

# Section 3
st.markdown("""
<div class="section-header">
    <div class="section-num">03</div>
    <div>
        <div class="section-title">Clinical Test Results</div>
        <div class="section-desc">ECG readings, angina, and chest pain classification</div>
    </div>
</div>
""", unsafe_allow_html=True)

col8, col9, col10, col11 = st.columns(4)
with col8:
    chest_pain = st.selectbox("Chest Pain Type", ["ATA – Atypical Angina", "NAP – Non-Anginal Pain", "TA – Typical Angina", "ASY – Asymptomatic"], key="cp")
with col9:
    resting_ecg = st.selectbox("Resting ECG", ["Normal", "ST – Abnormality", "LVH – Hypertrophy"], key="ecg")
with col10:
    exercise_angina = st.selectbox("Exercise-Induced Angina", ["No", "Yes"], key="ea")
with col11:
    st_slope = st.selectbox("ST Slope", ["Up – Upsloping", "Flat – Flat", "Down – Downsloping"], key="sts")

st.markdown('<div style="height:32px"></div>', unsafe_allow_html=True)

# PREDICT BUTTON
_, btn_col, _ = st.columns([1, 1.5, 1])
with btn_col:
    predict_clicked = st.button("Analyse Heart Risk", key="predict_btn")

st.markdown('<div style="height:20px"></div>', unsafe_allow_html=True)

# RESULT
if predict_clicked:
    sex_val   = 1 if sex == "Male" else 0
    fbs_val   = 1 if fasting_bs.startswith("Yes") else 0
    ea_val    = 1 if exercise_angina == "Yes" else 0
    cp_val    = chest_pain.split(" – ")[0]
    ecg_val   = resting_ecg.split(" – ")[0]
    slope_val = st_slope.split(" – ")[0]

    input_df = pd.DataFrame({
        "Age": [age], "Sex": [sex_val], "ChestPainType": [cp_val],
        "RestingBP": [resting_bp], "Cholesterol": [cholesterol], "FastingBS": [fbs_val],
        "RestingECG": [ecg_val], "MaxHR": [max_hr], "ExerciseAngina": [ea_val],
        "Oldpeak": [oldpeak], "ST_Slope": [slope_val],
    })

    input_df = pd.get_dummies(input_df, columns=["ChestPainType", "RestingECG", "ST_Slope"], drop_first=True, dtype=int)

    for col in expected_columns:
        if col not in input_df.columns:
            input_df[col] = 0
    input_df = input_df.reindex(columns=expected_columns, fill_value=0)

    numeric_cols = ["Age", "RestingBP", "Cholesterol", "MaxHR", "Oldpeak"]
    input_df[numeric_cols] = scaler.transform(input_df[numeric_cols])

    prediction = model.predict(input_df)[0]

    st.markdown(f"""
    <div class="glass-card">
        <div style="font-size:0.72rem;text-transform:uppercase;letter-spacing:1px;color:rgba(255,255,255,0.35);margin-bottom:14px;font-weight:600;">Input Summary</div>
        <div>
            <span class="pill">Age: {age} yrs</span>
            <span class="pill">Sex: {sex}</span>
            <span class="pill">BP: {resting_bp} mm Hg</span>
            <span class="pill">Cholesterol: {cholesterol} mg/dL</span>
            <span class="pill">Max HR: {max_hr}</span>
            <span class="pill">Oldpeak: {oldpeak}</span>
            <span class="pill">Chest Pain: {cp_val}</span>
            <span class="pill">ECG: {ecg_val}</span>
            <span class="pill">ST Slope: {slope_val}</span>
            <span class="pill">Angina: {exercise_angina}</span>
        </div>
    </div>
    """, unsafe_allow_html=True)

    if prediction == 1:
        st.markdown("""
        <div class="result-high">
            <div style="font-size:3rem;margin-bottom:12px;">🫀</div>
            <div class="result-title-high">High Risk of Heart Disease</div>
            <div class="result-desc">
                The model has identified elevated cardiovascular risk factors. Please consult a qualified cardiologist for a comprehensive clinical evaluation. This tool is for informational purposes only.
            </div>
            <div style="margin-top:20px;">
                <span class="pill" style="border-color:rgba(220,38,38,0.4);color:#ef4444;">⚠ Consult a Cardiologist</span>
                <span class="pill" style="border-color:rgba(220,38,38,0.4);color:#ef4444;">📋 Request ECG</span>
                <span class="pill" style="border-color:rgba(220,38,38,0.4);color:#ef4444;">🏃 Lifestyle Changes Advised</span>
            </div>
        </div>
        """, unsafe_allow_html=True)
    else:
        st.markdown("""
        <div class="result-low">
            <div style="font-size:3rem;margin-bottom:12px;">💚</div>
            <div class="result-title-low">Low Risk of Heart Disease</div>
            <div class="result-desc">
                Your clinical parameters suggest a lower risk profile. Continue maintaining a healthy lifestyle with regular check-ups. Always follow your physician&#39;s advice.
            </div>
            <div style="margin-top:20px;">
                <span class="pill" style="border-color:rgba(22,163,74,0.4);color:#4ade80;">✓ Keep Active</span>
                <span class="pill" style="border-color:rgba(22,163,74,0.4);color:#4ade80;">✓ Balanced Diet</span>
                <span class="pill" style="border-color:rgba(22,163,74,0.4);color:#4ade80;">✓ Annual Check-up</span>
            </div>
        </div>
        """, unsafe_allow_html=True)

st.markdown('</div>', unsafe_allow_html=True)

# FOOTER
st.markdown("""
<div style="border-top:1px solid rgba(255,255,255,0.06);padding:28px 36px;text-align:center;color:rgba(255,255,255,0.25);font-size:0.78rem;letter-spacing:0.3px;">
    CardioScan AI · Built with KNN · For educational use only · Not a medical device
    <br><span style="color:rgba(220,38,38,0.5);">❤</span> Developed with purpose
</div>
""", unsafe_allow_html=True)
