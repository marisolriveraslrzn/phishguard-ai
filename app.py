import re
import streamlit as st
import pandas as pd
import plotly.graph_objects as go
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

# 1. Configuración de página
st.set_page_config(
    page_title="PhishGuard AI",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# 2. CSS personalizado para replicar el diseño exacto de la imagen
st.markdown("""
<style>
    /* Fondo general */
    .stApp {
        background-color: #F3F6FA;
    }
    /* Ocultar menú superior de Streamlit */
    #MainMenu, header, footer {visibility: hidden;}
    .block-container {
        padding-top: 2rem;
        padding-bottom: 2rem;
        max-width: 1200px;
    }
    /* Encabezado principal */
    .main-header {
        text-align: center;
        margin-bottom: 2rem;
    }
    .main-title {
        font-size: 2.2rem;
        font-weight: 800;
        color: #1E293B;
        margin-bottom: 0.2rem;
    }
    .main-subtitle {
        font-size: 1rem;
        color: #64748B;
    }
    /* Tarjetas blancas principales */
    div[data-testid="stVerticalBlockBorderWrapper"] {
        background-color: #FFFFFF;
        border-radius: 16px;
        border: 1px solid #E2E8F0;
        box-shadow: 0 4px 12px rgba(15, 23, 42, 0.04);
        padding: 1.5rem;
    }
    /* Títulos de sección con línea azul lateral */
    .section-title {
        font-size: 1.25rem;
        font-weight: 700;
        color: #1E293B;
        border-left: 4px solid #3B82F6;
        padding-left: 10px;
        margin-bottom: 1.2rem;
    }
    /* Tarjetas KPI superiores derechas */
    .kpi-card {
        background-color: #F8FAFC;
        border: 1px solid #E2E8F0;
        border-radius: 12px;
        padding: 1rem;
        text-align: center;
    }
    .kpi-label {
        font-size: 0.75rem;
        font-weight: 700;
        color: #64748B;
        letter-spacing: 0.05em;
        text-transform: uppercase;
    }
    .kpi-value {
        font-size: 2.2rem;
        font-weight: 800;
        color: #1E293B;
        margin: 0.2rem 0;
    }
    /* Badges de resultado */
    .result-box {
        background-color: #F8FAFC;
        border-radius: 12px;
        padding: 1rem;
        margin-top: 1rem;
        border: 1px solid #E2E8F0;
    }
    .badge-danger {
        background-color: #FEE2E2;
        color: #DC2626;
        padding: 6px 14px;
        border-radius: 8px;
        font-weight: 800;
        font-size: 1.1rem;
        display: inline-block;
        margin-left: 8px;
    }
    .badge-safe {
        background-color: #DCFCE7;
        color: #16A34A;
        padding: 6px 14px;
        border-radius: 8px;
        font-weight: 800;
        font-size: 1.1rem;
        display: inline-block;
        margin-left: 8px;
    }
    /* Botones */
    .stButton > button {
        border-radius: 8px;
        font-weight: 600;
        border: 1px solid #E2E8F0;
        transition: all 0.2s;
    }
</style>
""", unsafe_allow_html=True)

# 3. Entrenamiento rápido del modelo NLP (TF-IDF + Regresión Logística)
@st.cache_resource
def load_model():
    data = [
        ("URGENT: Your account has been restricted. Click here to verify your identity immediately http://paypal-secure-login.verify-account.com", 1),
        ("Security Alert: Unusual sign-in activity detected. Confirm your password and credit card details within 24 hours.", 1),
        ("Your Netflix subscription payment failed. Update billing information now to avoid account suspension: http://bit.ly/3x9fake", 1),
        ("Dear Valued Customer, your bank account is locked. Verify SSN and PIN immediately.", 1),
        ("Congratulations! You won a $1000 gift card. Click the link to claim your prize before it expires.", 1),
        ("Hi team, attached are the notes from today's sprint planning meeting. Let me know if you have questions.", 0),
        ("Your Amazon order #114-3941689 has shipped and will arrive tomorrow by 8 PM.", 0),
        ("Reminder: Dentist appointment tomorrow at 10:00 AM. Reply YES to confirm.", 0),
        ("Please find attached the Q3 financial report for your review before Friday's board meeting.", 0),
        ("Hey Marisol, thanks for sharing the Python repository. The documentation looks super clean!", 0),
    ]
    df = pd.DataFrame(data, columns=["text", "label"])
    vectorizer = TfidfVectorizer(ngram_range=(1, 2), stop_words="english")
    X = vectorizer.fit_transform(df["text"])
    model = LogisticRegression()
    model.fit(X, df["label"])
    return vectorizer, model

vectorizer, model = load_model()

# 4. Motor de análisis híbrido (NLP + Heurística de Ciberseguridad)
def analyze_email(text):
    # Predicción ML
    vec = vectorizer.transform([text])
    ml_prob = model.predict_proba(vec)[0][1] * 100

    # Extracción de indicadores (IoCs)
    urls = re.findall(r'https?://[^\s<>"]+|www\.[^\s<>"]+', text)
    suspicious_domains = [u for u in urls if any(k in u.lower() for k in ["verify", "secure", "login", "bit.ly", "update", "account", "-"])]
    
    urgent_words = re.findall(r'\b(urgent|immediately|suspended|suspension|restricted|alert|24 hours|now|expire|locked|action required)\b', text, re.I)
    sensitive_words = re.findall(r'\b(password|credit card|ssn|pin|identity|billing|credentials|verify your|bank)\b', text, re.I)
    spoofing_signs = re.findall(r'(paypal-verification|security@|valued customer|dear user|support-team)', text, re.I)

    # Conteo por categorías (para el gráfico de barras)
    counts = {
        "Urgency": len(urgent_words),
        "Sensitive Info": len(sensitive_words),
        "Spoofing": len(spoofing_signs),
        "Suspicious Links": len(suspicious_domains)
    }

    active_flags = sum(1 for v in counts.values() if v > 0)
    heuristic_score = min(100, (counts["Urgency"] * 12) + (counts["Sensitive Info"] * 15) + (counts["Spoofing"] * 20) + (counts["Suspicious Links"] * 25))
    
    # Score final combinado
    final_score = int(min(100, max(ml_prob, heuristic_score))) if active_flags > 0 else int(ml_prob * 0.4)

    return {
        "score": final_score,
        "flags": active_flags,
        "links_found": len(urls),
        "has_suspicious_links": len(suspicious_domains) > 0,
        "urgent_triggers": len(urgent_words),
        "counts": counts
    }

# Textos de ejemplo
PHISHING_SAMPLE = """From: "PayPal Security" <security@paypal-verification.com>
Subject: URGENT: Your account has been restricted

Dear Valued Customer,

We noticed unusual activity on your PayPal account. To avoid permanent suspension, you must verify your identity immediately.

Click here to confirm your account: http://paypal-secure-login.verify-account.com/auth

Failure to act within 24 hours will result in permanent account closure and loss of funds. Please confirm your password and billing credentials now."""

LEGIT_SAMPLE = """From: "Laura Gómez" <laura.gomez@empresa.com>
Subject: Minuta de reunión y próximos pasos

Hola equipo,

Les comparto el resumen de la reunión de arquitectura de hoy. Ya quedaron definidos los endpoints de la API y la estructura de la base de datos en PostgreSQL.

Nos vemos el jueves a las 10:00 hs para revisar los avances.

Saludos,
Laura"""

if "email_input" not in st.session_state:
    st.session_state.email_input = PHISHING_SAMPLE

# 5. Interfaz Principal
st.markdown("""
<div class="main-header">
    <div class="main-title">🛡️ PhishGuard AI</div>
    <div class="main-subtitle">Paste an email content &rarr; instant fraud detection + deep analytics dashboard</div>
</div>
""", unsafe_allow_html=True)

col_left, col_right = st.columns([1.05, 1.15], gap="large")

# --- COLUMNA IZQUIERDA: EMAIL INSPECTOR ---
with col_left:
    with st.container(border=True):
        st.markdown('<div class="section-title">📧 Email Inspector</div>', unsafe_allow_html=True)
        
        email_text = st.text_area(
            label="Email content",
            value=st.session_state.email_input,
            height=230,
            label_visibility="collapsed"
        )
        
        b1, b2 = st.columns([1, 1.3])
        with b1:
            analyze_clicked = st.button("🔍 Analyze Email", type="primary", use_container_width=True)
        with b2:
            if st.button("⚠️ Load Phishing Sample", use_container_width=True):
                st.session_state.email_input = PHISHING_SAMPLE
                st.rerun()
                
        if st.button("✅ Load Legit Sample", use_container_width=False):
            st.session_state.email_input = LEGIT_SAMPLE
            st.rerun()

        # Ejecutar análisis
        res = analyze_email(email_text)

        # Caja de resultado inferior
        if res["score"] >= 50:
            st.markdown(f"""
            <div class="result-box">
                <span style="font-weight:700; color:#1E293B; font-size:1.05rem;">Detection result:</span>
                <span class="badge-danger">⚠️ FAKE / FRAUDULENT</span>
                <div style="color:#64748B; font-size:0.85rem; margin-top:8px;">
                    Risk score {res['score']}% &bull; Multiple scam indicators detected. Exercise caution.
                </div>
            </div>
            """, unsafe_allow_html=True)
        else:
            st.markdown(f"""
            <div class="result-box">
                <span style="font-weight:700; color:#1E293B; font-size:1.05rem;">Detection result:</span>
                <span class="badge-safe">✅ LEGITIMATE / SAFE</span>
                <div style="color:#64748B; font-size:0.85rem; margin-top:8px;">
                    Risk score {res['score']}% &bull; No critical phishing patterns detected.
                </div>
            </div>
            """, unsafe_allow_html=True)

# --- COLUMNA DERECHA: RISK INTELLIGENCE DASHBOARD ---
with col_right:
    with st.container(border=True):
        st.markdown('<div class="section-title">📊 Risk Intelligence Dashboard</div>', unsafe_allow_html=True)
        
        k1, k2 = st.columns(2, gap="medium")
        bar_color = "#EF4444" if res["score"] >= 50 else "#22C55E"
        risk_label = "⚠️ HIGH RISK" if res["score"] >= 50 else "✅ LOW RISK"
        
        with k1:
            st.markdown(f"""
            <div class="kpi-card">
                <div class="kpi-label">RISK SCORE</div>
                <div class="kpi-value">{res['score']}</div>
                <div style="background:#E2E8F0; border-radius:99px; height:8px; width:100%; margin:8px 0;">
                    <div style="background:{bar_color}; width:{res['score']}%; height:8px; border-radius:99px;"></div>
                </div>
                <div style="font-size:0.75rem; font-weight:700; color:#475569;">{risk_label}</div>
            </div>
            """, unsafe_allow_html=True)
            
        with k2:
            st.markdown(f"""
            <div class="kpi-card">
                <div class="kpi-label">SUSPICIOUS FLAGS</div>
                <div class="kpi-value">{res['flags']}</div>
                <div style="font-size:0.8rem; color:#64748B; margin-top:14px;">detected indicators</div>
            </div>
            """, unsafe_allow_html=True)

        # Fila de métricas intermedias
        st.markdown("<br>", unsafe_allow_html=True)
        m1, m2, m3 = st.columns(3)
        susp_text = "⚠️ Yes" if res["has_suspicious_links"] else "✅ No"
        m1.markdown(f"🔗 **Links found** `{res['links_found']}`")
        m2.markdown(f"⚠️ **Suspicious links** {susp_text}")
        m3.markdown(f"🚨 **Urgent triggers** `{res['urgent_triggers']}`")

        # Gráfico de barras estilizado
        categories = list(res["counts"].keys())
        values = list(res["counts"].values())
        colors = ["#F97316", "#EF4444", "#8B5CF6", "#06B6D4"]

        fig = go.Figure(data=[
            go.Bar(
                x=categories,
                y=values,
                marker_color=colors,
                width=0.45
            )
        ])
        fig.update_layout(
            height=220,
            margin=dict(l=20, r=20, t=25, b=20),
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            yaxis=dict(
                title="Count",
                gridcolor="#E2E8F0",
                dtick=1,
                range=[0, max(6, max(values) + 1)]
            ),
            xaxis=dict(showgrid=False),
            showlegend=False
        )
        st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})