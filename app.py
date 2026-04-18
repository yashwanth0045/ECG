import io
import os
import json
import numpy as np
import streamlit as st
import pandas as pd
import cv2
import joblib
import smtplib
import sqlite3
import plotly.express as px
import plotly.graph_objects as go
from email.message import EmailMessage
import matplotlib.pyplot as plt
from datetime import datetime
from scipy.signal import find_peaks, savgol_filter
from streamlit_option_menu import option_menu
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, Image
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.pagesizes import letter
from reportlab.lib.units import inch
from reportlab.lib import colors

st.set_page_config(
    page_title="EasyG - ECG Diagnosis",
    page_icon="🫀",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""
<style>
    * { margin: 0; padding: 0; box-sizing: border-box; }
    html, body, [class*="css"] { font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif; }
    .main { background: linear-gradient(135deg, #0f172a 0%, #1a1f3a 100%); }
    .header-container {
        background: linear-gradient(90deg, #0ea5e9 0%, #06b6d4 100%);
        padding: 25px; border-radius: 15px; margin-bottom: 25px;
        box-shadow: 0 8px 32px rgba(6, 182, 212, 0.3);
    }
    .header-container h1 { color: white; font-weight: 700; font-size: 2.2em; text-shadow: 0 2px 10px rgba(0, 0, 0, 0.3); }
    .metric-card {
        background: linear-gradient(135deg, #1e293b 0%, #0f172a 100%);
        border: 1px solid rgba(6, 182, 212, 0.3); border-radius: 12px; padding: 20px;
        box-shadow: 0 4px 15px rgba(0, 0, 0, 0.3); transition: all 0.3s ease;
    }
    .metric-card:hover {
        border-color: rgba(6, 182, 212, 0.8); box-shadow: 0 8px 25px rgba(6, 182, 212, 0.2);
        transform: translateY(-5px);
    }
    .result-card {
        background: linear-gradient(135deg, #1e293b 0%, #0f172a 100%);
        border: 2px solid rgba(6, 182, 212, 0.5); border-radius: 12px; padding: 25px;
        box-shadow: 0 4px 15px rgba(6, 182, 212, 0.2); margin: 15px 0;
    }
    .result-label { color: rgba(6, 182, 212, 0.8); font-size: 12px; font-weight: 600; text-transform: uppercase; letter-spacing: 1px; }
    .result-value { color: white; font-size: 24px; font-weight: 700; margin-top: 8px; }
    .stButton > button {
        background: linear-gradient(90deg, #0ea5e9 0%, #06b6d4 100%) !important;
        color: white !important; border: none !important; border-radius: 8px !important;
        padding: 10px 24px !important; font-weight: 600 !important; transition: all 0.3s ease !important;
        box-shadow: 0 4px 15px rgba(6, 182, 212, 0.3) !important;
    }
    .stButton > button:hover { transform: translateY(-2px) !important; box-shadow: 0 8px 25px rgba(6, 182, 212, 0.5) !important; }
    .stTextInput > div > div > input, .stPasswordInput > div > div > input {
        background: rgba(30, 41, 59, 0.8) !important; border: 1px solid rgba(6, 182, 212, 0.4) !important;
        border-radius: 8px !important; color: white !important;
    }
    .stFileUploader { border: 2px dashed rgba(6, 182, 212, 0.5) !important; border-radius: 12px !important; padding: 20px !important; }
    .stSuccess { background: linear-gradient(90deg, rgba(16, 185, 129, 0.2) 0%, rgba(6, 182, 212, 0.1) 100%) !important;
        border-left: 4px solid #10b981 !important; border-radius: 8px !important; }
    .stError { background: linear-gradient(90deg, rgba(239, 68, 68, 0.2) 0%, rgba(239, 68, 68, 0.1) 100%) !important;
        border-left: 4px solid #ef4444 !important; border-radius: 8px !important; }
    [data-testid="stSidebar"] { background: linear-gradient(180deg, #0f172a 0%, #1a1f3a 100%) !important; }
    .divider { height: 1px; background: linear-gradient(90deg, rgba(6, 182, 212, 0) 0%, rgba(6, 182, 212, 0.5) 50%, rgba(6, 182, 212, 0) 100%); margin: 20px 0; }
    @keyframes slideIn { from { opacity: 0; transform: translateY(20px); } to { opacity: 1; transform: translateY(0); } }
    .animated { animation: slideIn 0.6s ease-out; }
</style>
""", unsafe_allow_html=True)

DATABASE_FILE = "ecg_records.json"

# Diagnosis to Rhythm Mapping
DIAGNOSIS_RHYTHM_MAP = {
    "normal_ecg_images": "Normal Sinus Rhythm",
    "myocardial_infarction_ecg_images": "Abnormal - Myocardial Infarction",
    "abnormal_heartbeat_ecg_images": "Abnormal - Arrhythmia",
    "post_mi_history_ecg_images": "Abnormal - Post MI"
}


class NumpyEncoder(json.JSONEncoder):
    """Custom JSON encoder for NumPy types"""
    def default(self, obj):
        if isinstance(obj, (np.float32, np.float64)):
            return float(obj)
        elif isinstance(obj, (np.int64, np.int32)):
            return int(obj)
        elif isinstance(obj, np.ndarray):
            return obj.tolist()
        return super().default(obj)


def init_db():
    conn = sqlite3.connect("easyg.db")
    c = conn.cursor()
    c.execute('''
        CREATE TABLE IF NOT EXISTS Users (
            email TEXT PRIMARY KEY,
            name TEXT,
            role TEXT,
            password TEXT,
            phone TEXT,
            caregiver_email TEXT,
            telehealth_req BOOLEAN DEFAULT 0
        )
    ''')
    c.execute('''
        CREATE TABLE IF NOT EXISTS Scans (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            patient_email TEXT,
            diagnosis TEXT,
            confidence REAL,
            bpm INTEGER,
            rhythm TEXT,
            timestamp TEXT,
            notes TEXT,
            verified BOOLEAN DEFAULT 0,
            FOREIGN KEY (patient_email) REFERENCES Users (email)
        )
    ''')
    # Default admin
    c.execute("INSERT OR IGNORE INTO Users (email, name, role, password, phone, caregiver_email, telehealth_req) VALUES (?, ?, ?, ?, ?, ?, ?)",
              ("doctor@easyg.com", "Dr. Admin", "doctor", "123", "", "", 0))
    conn.commit()
    conn.close()

init_db()

def get_scans_from_db():
    conn = sqlite3.connect("easyg.db")
    df = pd.read_sql_query("SELECT id as ScanID, patient_email as PatientID, diagnosis as Diagnosis, confidence as [Confidence (%)], bpm as [Heart Rate (BPM)], rhythm as Rhythm, timestamp as Timestamp, notes as Notes, verified as Verified FROM Scans", conn)
    conn.close()
    return df.to_dict('records')

def add_record(record):
    """Add new record to SQLite database"""
    conn = sqlite3.connect("easyg.db")
    c = conn.cursor()
    c.execute('''
        INSERT INTO Scans (patient_email, diagnosis, confidence, bpm, rhythm, timestamp)
        VALUES (?, ?, ?, ?, ?, ?)
    ''', (record["PatientID"], record["Diagnosis"], record["Confidence (%)"], 
          record["Heart Rate (BPM)"], record["Rhythm"], str(record["Timestamp"])))
    conn.commit()
    conn.close()
    st.session_state["scans"] = get_scans_from_db()
    return st.session_state["scans"]


if "scans" not in st.session_state:
    st.session_state["scans"] = get_scans_from_db()

for key in ["authenticated", "current_user", "page", "analysis_count"]:
    if key not in st.session_state:
        if key == "authenticated":
            st.session_state[key] = False
        elif key == "current_user":
            st.session_state[key] = None
        elif key == "page":
            st.session_state[key] = "Login"
        elif key == "analysis_count":
            st.session_state[key] = 0


def digitize_ecg_image(uploaded_file):
    """Extract ECG waveform from image"""
    uploaded_file.seek(0)
    img = cv2.imdecode(np.frombuffer(uploaded_file.read(), np.uint8), cv2.IMREAD_GRAYSCALE)

    if img is None:
        st.error("❌ Failed to load image")
        return None, None

    _, thresh = cv2.threshold(img, 100, 255, cv2.THRESH_BINARY)

    signal = []
    height, width = thresh.shape
    target_len = 200
    step = width / target_len

    for i in range(target_len):
        x = int(i * step)
        if x >= width:
            break
        col = thresh[:, x]
        black_pix = np.where(col < 50)[0]

        if len(black_pix) > 0:
            signal.append(height - np.mean(black_pix))
        else:
            signal.append(signal[-1] if len(signal) > 0 else 0)

    signal = np.array(signal)
    return signal, img


def compute_hr_and_rhythm(signal, fs=250):
    """Compute heart rate (actual rhythm based on diagnosis will be set later)"""
    signal_norm = (signal - np.min(signal)) / (np.max(signal) - np.min(signal) + 1e-6)
    peaks, _ = find_peaks(signal_norm, distance=fs * 0.3, height=0.3, prominence=0.2)

    if len(peaks) < 2:
        return 0, peaks

    bpm = (len(peaks) / (len(signal) / fs)) * 60
    return int(bpm), peaks


def get_rhythm_from_diagnosis(diagnosis_label):
    """Map diagnosis to appropriate rhythm description"""
    return DIAGNOSIS_RHYTHM_MAP.get(diagnosis_label, "Unknown Rhythm")


@st.cache_resource(show_spinner="🔄 Loading AI Model...")
def load_ecg_model():
    """Load model, encoder, and scaler"""
    model_path = "ecg_model.pkl"
    encoder_path = "label_encoder.pkl"
    scaler_path = "scaler.pkl"

    if not all(os.path.exists(p) for p in [model_path, encoder_path, scaler_path]):
        st.error("❌ Model files missing. Run: `python train_model.py`")
        return None, None, None

    try:
        model = joblib.load(model_path)
        encoder = joblib.load(encoder_path)
        scaler = joblib.load(scaler_path)
        return model, encoder, scaler
    except Exception as e:
        st.error(f"❌ Failed to load model: {e}")
        return None, None, None


def plot_ecg_signal(signal, peaks=None):
    """Plot ECG signal with zoom capability using Plotly"""
    time_axis = np.linspace(0, len(signal) / 250, len(signal))

    fig = go.Figure()
    fig.add_trace(go.Scatter(x=time_axis, y=signal, mode='lines', name='ECG Signal', line=dict(color='#06b6d4', width=2)))

    if peaks is not None and len(peaks) > 0:
        fig.add_trace(go.Scatter(x=time_axis[peaks], y=signal[peaks], mode='markers', name='R-Peaks', 
                                 marker=dict(color='#ef4444', size=8, symbol='x')))

    fig.update_layout(
        title="Interactive ECG Waveform",
        xaxis_title="Time (s)",
        yaxis_title="Amplitude (mV)",
        plot_bgcolor="#0f172a",
        paper_bgcolor="#1a1f3a",
        font=dict(color="white"),
        margin=dict(l=20, r=20, t=40, b=20),
        legend=dict(font=dict(color="white"))
    )
    return fig


def plot_ecg_for_pdf(signal, peaks=None):
    """Plot ECG signal specifically formatted for PDF printing (White background)"""
    fig, ax = plt.subplots(figsize=(12, 4))
    time_axis = np.linspace(0, len(signal) / 250, len(signal))
    ax.plot(time_axis, signal, linewidth=1.5, color='#0284c7')
    if peaks is not None and len(peaks) > 0:
        ax.plot(time_axis[peaks], signal[peaks], 'ro', markersize=6)
    ax.set_xlabel('Time (seconds)', fontsize=10)
    ax.set_ylabel('Amplitude', fontsize=10)
    ax.set_title('Extracted Patient ECG Waveform', fontsize=12, fontweight='bold')
    ax.grid(True, alpha=0.3)
    fig.patch.set_facecolor('#ffffff')
    ax.set_facecolor('#ffffff')
    fig.tight_layout()
    return fig

def generate_pdf_report(pid, diagnosis, conf, bpm, rhythm, fig=None, notes=None, verified=False):
    """Generate professional PDF report"""
    buffer = io.BytesIO()
    doc = SimpleDocTemplate(buffer, pagesize=letter, leftMargin=0.75 * inch, rightMargin=0.75 * inch, topMargin=0.75 * inch, bottomMargin=0.75 * inch)
    styles = getSampleStyleSheet()

    # Enhanced Styles
    title_style = ParagraphStyle(
        'CustomTitle', parent=styles['Heading1'], fontSize=22,
        textColor=colors.HexColor('#0284c7'), spaceAfter=15, alignment=1, fontName='Helvetica-Bold'
    )
    heading_style = ParagraphStyle(
        'CustomHeading', parent=styles['Heading2'], fontSize=14,
        textColor=colors.HexColor('#0369a1'), spaceAfter=8, fontName='Helvetica-Bold'
    )
    
    t_style = TableStyle([
        ('BACKGROUND', (0, 0), (-1, -1), colors.white),
        ('TEXTCOLOR', (0, 0), (0, -1), colors.HexColor('#334155')),  
        ('TEXTCOLOR', (1, 0), (1, -1), colors.HexColor('#0f172a')),  
        ('FONTNAME', (0, 0), (0, -1), 'Helvetica-Bold'),             
        ('FONTNAME', (1, 0), (1, -1), 'Helvetica'),                  
        ('ALIGN', (0, 0), (-1, -1), 'LEFT'),
        ('BOTTOMPADDING', (0, 0), (-1, -1), 10),
        ('TOPPADDING', (0, 0), (-1, -1), 10),
        ('GRID', (0, 0), (-1, -1), 0.5, colors.HexColor('#e2e8f0')), 
    ])

    elements = [
        Paragraph("EASYG - CARDIAC DIAGNOSIS REPORT", title_style),
        Spacer(1, 0.2 * inch),
        Paragraph("Patient Information", heading_style),
    ]

    patient_data = [
        ["Patient ID / Reference:", pid],
        ["Date of Analysis:", datetime.now().strftime("%B %d, %Y - %H:%M")]
    ]
    elements.append(Table(patient_data, colWidths=[2.5*inch, 4.5*inch], style=t_style))
    elements.append(Spacer(1, 0.2 * inch))
    
    elements.append(Paragraph("Clinical Findings", heading_style))
    clinical_data = [
        ["Primary Diagnosis AI:", diagnosis],
        ["Model Confidence:", f"{conf:.1f}%"],
        ["Est. Heart Rate:", f"{bpm} BPM"],
        ["Rhythm Structure:", rhythm]
    ]
    elements.append(Table(clinical_data, colWidths=[2.5*inch, 4.5*inch], style=t_style))
    elements.append(Spacer(1, 0.2 * inch))

    if notes and notes.strip():
        elements.append(Paragraph("Doctor's Clinical Notes", heading_style))
        elements.append(Paragraph(notes, styles['Normal']))
        elements.append(Spacer(1, 0.2 * inch))
        
    if verified:
        green_stamp = ParagraphStyle('GreenStamp', parent=styles['Normal'], textColor=colors.HexColor('#16a34a'), fontName='Helvetica-Bold')
        elements.append(Paragraph("✅ OFFICIALLY REVIEWED & VERIFIED BY PHYSICIAN", green_stamp))
        elements.append(Spacer(1, 0.2 * inch))

    if fig is not None:
        img_buffer = io.BytesIO()
        fig.savefig(img_buffer, format='png', bbox_inches='tight', dpi=300, facecolor='#ffffff')
        img_buffer.seek(0)
        elements.append(Paragraph("ECG Waveform Matrix", heading_style))
        elements.append(Image(img_buffer, width=7.0*inch, height=2.0*inch))
        elements.append(Spacer(1, 0.2 * inch))
        
    elements.append(Paragraph("Clinical Recommendation", heading_style))
    
    alert_style = ParagraphStyle(
        'Alert', parent=styles['Normal'], fontSize=12, fontName='Helvetica-Bold',
        textColor=colors.HexColor('#b91c1c') if conf > 85 else (colors.HexColor('#b45309') if conf > 75 else colors.HexColor('#0f172a')),
        backColor=colors.HexColor('#fef2f2') if conf > 85 else (colors.HexColor('#fffbeb') if conf > 75 else colors.HexColor('#f8fafc')),
        borderColor=colors.HexColor('#ef4444') if conf > 85 else (colors.HexColor('#f59e0b') if conf > 75 else colors.HexColor('#cbd5e1')),
        borderWidth=1, borderPadding=10, borderRadius=5
    )

    if conf > 85:
        rec = "HIGH CONFIDENCE ALERT: Immediate cardiologist review and clinical correlation strongly recommended. Potential critical anomaly detected."
    elif conf > 75:
        rec = "MODERATE CONFIDENCE: Clinical correlation advised to verify morphological abnormalities."
    else:
        rec = "NORMAL VARIANT: Further review and continuous observation recommended."

    elements.append(Paragraph(rec, alert_style))
    elements.append(Spacer(1, 0.4 * inch))
    
    footer_style = ParagraphStyle('Footer', parent=styles['Normal'], fontSize=9, textColor=colors.gray, alignment=1)
    elements.append(Paragraph("Report automatically generated by EasyG AI-Powered ECG Diagnostics Platform.", footer_style))
    elements.append(Paragraph("This is an AI-assisted tool and should not be used as the sole basis for clinical decisions.", footer_style))

    doc.build(elements)
    buffer.seek(0)
    return buffer


def send_email_to_patient(receiver_email, subject, body, attachment_buffer=None, filename="ECG_Report.pdf", cc_email=""):
    """
    Real Email Dispatch System (Requires actual configuration)
    """
    # ⚠️ TODO: To deploy this live, the hospital must enter an App Password here.
    # Gmail App Passwords can be generated in Google Account Security Settings.
    SENDER_EMAIL = "placementsjce27@gmail.com"
    SENDER_APP_PASSWORD = "jwle zelx fhkn ooxz"

    if SENDER_EMAIL == "your_hospital_admin@gmail.com":
        st.warning(f"⚠️ **DEMO MODE**: Real Email requires configuration. Simulated Email successfully addressed to `{receiver_email}`.")
        return False

    msg = EmailMessage()
    msg['Subject'] = subject
    msg['From'] = SENDER_EMAIL
    msg['To'] = receiver_email
    
    if cc_email and cc_email.strip():
        msg['Cc'] = cc_email
        
    msg.set_content(body)

    if attachment_buffer:
        msg.add_attachment(attachment_buffer.getvalue(), maintype='application', subtype='pdf', filename=filename)

    try:
        with smtplib.SMTP_SSL('smtp.gmail.com', 465) as smtp:
            smtp.login(SENDER_EMAIL, SENDER_APP_PASSWORD)
            smtp.send_message(msg)
        return True
    except Exception as e:
        st.error(f"❌ Failed to dispatch email via SMTP: {e}")
        return False


def login_page():
    """Modern login page"""
    col1, col2, col3 = st.columns([1, 2, 1])

    with col2:
        st.markdown("<div class='animated'>", unsafe_allow_html=True)
        st.markdown("<div class='header-container'><h1>🫀 EasyG</h1></div>", unsafe_allow_html=True)
        st.markdown("### 🔐 Login to Your Account")

        email = st.text_input("📧 Email Address", placeholder="doctor@easyg.com")
        password = st.text_input("🔑 Password", type="password", placeholder="123")

        col_login, col_signup = st.columns(2)

        with col_login:
            if st.button("🔓 Login", use_container_width=True):
                conn = sqlite3.connect("easyg.db")
                c = conn.cursor()
                c.execute("SELECT * FROM Users WHERE email=? AND password=?", (email, password))
                user = c.fetchone()
                conn.close()
                if user:
                    st.session_state["authenticated"] = True
                    st.session_state["current_user"] = email
                    st.success("✅ Login successful!")
                    st.rerun()
                else:
                    st.error("❌ Invalid credentials")

        with col_signup:
            if st.button("📝 Sign Up", use_container_width=True):
                st.session_state["page"] = "SignUp"
                st.rerun()

        st.markdown("---")
        st.markdown("**Demo Credentials:**\n- Username: `doctor`\n- Password: `123`")
        st.markdown("</div>", unsafe_allow_html=True)


def signup_page():
    """Modern signup page"""
    col1, col2, col3 = st.columns([1, 2, 1])

    with col2:
        st.markdown("<div class='animated'>", unsafe_allow_html=True)
        st.markdown("<div class='header-container'><h1>🫀 EasyG</h1></div>", unsafe_allow_html=True)
        st.markdown("### 🆕 Register New Account")

        name = st.text_input("👤 Full Name", placeholder="Dr. John Smith")
        role = st.selectbox("Assign Role", ["patient", "doctor"])
        email = st.text_input("📧 Email Address", placeholder="patient@easyg.com")
        caregiver_email = ""
        phone = ""
        if role == "patient":
            phone = st.text_input("📱 Phone Number", placeholder="+1234567890")
            caregiver_email = st.text_input("👨‍👩‍👧 Caregiver/PCP Notification Email (Optional)", placeholder="caregiver@example.com")

        password = st.text_input("🔑 Password", type="password", placeholder="Create a strong password")
        password_confirm = st.text_input("🔐 Confirm Password", type="password", placeholder="Confirm password")

        col_register, col_back = st.columns(2)

        with col_register:
            if st.button("✅ Register", use_container_width=True):
                if not name or not email or not password:
                    st.error("❌ All fields required")
                elif password != password_confirm:
                    st.error("❌ Passwords don't match")
                else:
                    try:
                        conn = sqlite3.connect("easyg.db")
                        c = conn.cursor()
                        c.execute("INSERT INTO Users (email, name, role, password, phone, caregiver_email, telehealth_req) VALUES (?, ?, ?, ?, ?, ?, ?)",
                                  (email, name, role, password, phone, caregiver_email, 0))
                        conn.commit()
                        conn.close()
                        st.success("✅ Account created! Please login.")
                        st.session_state["page"] = "Login"
                        st.rerun()
                    except sqlite3.IntegrityError:
                        st.error("❌ Email already registered")

        with col_back:
            if st.button("⬅️ Back to Login", use_container_width=True):
                st.session_state["page"] = "Login"
                st.rerun()

        st.markdown("</div>", unsafe_allow_html=True)


def app():
    """Main application"""
    curr_user = st.session_state["current_user"]
    
    conn = sqlite3.connect("easyg.db")
    c = conn.cursor()
    c.execute("SELECT name, role FROM Users WHERE email=?", (curr_user,))
    user = c.fetchone()
    conn.close()
    
    if not user:
        st.session_state["authenticated"] = False
        st.rerun()
        
    name, role = user[0], user[1]

    with st.sidebar:
        st.markdown("<div class='header-container'><h1>🫀 EasyG</h1></div>", unsafe_allow_html=True)
        icon = "🩺" if role == "patient" else "👨‍⚕️"
        st.markdown(f"### {icon} {name} \n **Role:** {role.capitalize()}")
        st.divider()

        if role == "doctor":
            menu_options = ["📊 Dashboard", "🩺 Analysis", "📂 Records"]
            menu_icons = ["graph-up", "activity", "folder"]
        else:
            menu_options = ["📂 Records"]
            menu_icons = ["folder"]

        selected = option_menu(
            menu_title="Menu",
            options=menu_options,
            icons=menu_icons,
            menu_icon="menu-button-wide"
        )

        st.divider()
        col_stats = st.columns(2)
        with col_stats[0]:
            st.metric("📊 Total Scans", len(st.session_state["scans"]))
        with col_stats[1]:
            st.metric("✅ Completed", len(st.session_state["scans"]))

        st.divider()

        if st.button("🔓 Logout", use_container_width=True):
            st.session_state["authenticated"] = False
            st.session_state["current_user"] = None
            st.rerun()

    if selected == "📊 Dashboard":
        st.markdown("<div class='header-container'><h1>📊 Dashboard</h1></div>", unsafe_allow_html=True)

        conn = sqlite3.connect("easyg.db")
        c = conn.cursor()
        c.execute("SELECT name, email, phone FROM Users WHERE telehealth_req=1")
        reqs = c.fetchall()
        conn.close()
        for req in reqs:
            st.error(f"🚨 **TELEHEALTH ALERT:** Patient {req[0]} (`{req[1]}`) has requested an urgent consultation! Phone: {req[2]}")

        if not st.session_state["scans"]:
            st.info("📭 No records yet. Start analyzing ECG images.")
        else:
            df = pd.DataFrame(st.session_state["scans"])

            total_scans = len(df)
            urgent_cases = len(df[df["Confidence (%)"] > 85])
            pending_cases = len(df[(df["Confidence (%)"] > 75) & (df["Confidence (%)"] <= 85)])
            normal_cases = len(df[df["Confidence (%)"] <= 75])

            st.subheader("📈 Key Metrics")
            col1, col2, col3, col4 = st.columns(4)

            with col1:
                st.metric("📊 Total Scans", total_scans)
            with col2:
                st.metric("🔴 Urgent (>85%)", urgent_cases)
            with col3:
                st.metric("🟡 Pending (75-85%)", pending_cases)
            with col4:
                st.metric("🟢 Normal (<75%)", normal_cases)

            st.markdown("<div class='divider'></div>", unsafe_allow_html=True)

            st.subheader("📉 Disease Distribution")
            col_graph, col_stats_detail = st.columns([2, 1])

            with col_graph:
                diagnosis_counts = df["Diagnosis"].value_counts()
                fig, ax = plt.subplots(figsize=(10, 5))
                ax.bar(range(len(diagnosis_counts)), diagnosis_counts.values, color='#06b6d4')
                ax.set_xticks(range(len(diagnosis_counts)))
                ax.set_xticklabels(diagnosis_counts.index, rotation=45, ha='right')
                ax.set_ylabel('Count', color='white')
                ax.set_facecolor('#0f172a')
                fig.patch.set_facecolor('#1a1f3a')
                ax.tick_params(colors='white')
                st.pyplot(fig, use_container_width=True)

            with col_stats_detail:
                st.markdown("### 📋 Breakdown")
                for diagnosis, count in diagnosis_counts.items():
                    st.write(f"**{diagnosis}**: {count}")

            st.markdown("<div class='divider'></div>", unsafe_allow_html=True)

            st.subheader("📋 Recent Records")
            display_df = df[["PatientID", "Diagnosis", "Confidence (%)", "Heart Rate (BPM)", "Rhythm", "Timestamp"]].tail(10).copy()
            display_df["Status"] = display_df.apply(
                lambda x: "🔴 Urgent" if x["Confidence (%)"] > 85 else ("🟡 Pending" if x["Confidence (%)"] > 75 else "🟢 Normal"),
                axis=1
            )
            st.dataframe(display_df, use_container_width=True, hide_index=True)

    elif selected == "🩺 Analysis":
        st.markdown("<div class='header-container'><h1>🩺 ECG Analysis</h1></div>", unsafe_allow_html=True)

        col1, col2 = st.columns([2, 1])

        with col1:
            st.markdown("### 📤 Upload ECG Image")
            uploaded = st.file_uploader("Drag and drop or click", type=['png', 'jpg', 'jpeg'])

        with col2:
            st.markdown("### 📋 Patient Info")
            
            conn = sqlite3.connect("easyg.db")
            c = conn.cursor()
            c.execute("SELECT email, name FROM Users WHERE role='patient'")
            patients = c.fetchall()
            conn.close()
            
            if len(patients) > 0:
                patient_opts = {p[0]: f"{p[1]} ({p[0]})" for p in patients}
                pid = st.selectbox("Assign Scan to Patient", options=list(patient_opts.keys()), format_func=lambda x: patient_opts[x])
            else:
                st.warning("No registered patients found. Using manual ID.")
                pid = st.text_input("Patient ID", placeholder="patient@example.com")

        st.markdown("<div class='divider'></div>", unsafe_allow_html=True)

        if st.button("🚀 Run Analysis", use_container_width=True):
            if uploaded and pid:
                with st.spinner("🔄 Analyzing ECG..."):
                    signal, img = digitize_ecg_image(uploaded)

                    if signal is not None:
                        model, encoder, scaler = load_ecg_model()

                        if model is not None:
                            signal_scaled = scaler.transform([signal])[0]
                            prediction = model.predict([signal_scaled])[0]
                            probabilities = model.predict_proba([signal_scaled])[0]
                            confidence = max(probabilities) * 100

                            diagnosis_label = encoder.inverse_transform([prediction])[0]
                            # Clean up the output string (strip out "_ecg_images") so reports look professional
                            diagnosis_name = diagnosis_label.replace("_ecg_images", "").replace("_", " ").title()
                            if diagnosis_name == "Myocardial Infarction":
                                diagnosis_name = "Myocardial Infarction (MI)"

                            if len(signal) >= 11:
                                clean_signal = savgol_filter(signal, window_length=11, polyorder=3)
                            else:
                                clean_signal = signal

                            bpm, peaks = compute_hr_and_rhythm(clean_signal)
                            rhythm = get_rhythm_from_diagnosis(diagnosis_label)

                            record = {
                                "PatientID": pid,
                                "Diagnosis": diagnosis_name,
                                "Confidence (%)": float(confidence),
                                "Heart Rate (BPM)": int(bpm),
                                "Rhythm": rhythm,
                                "Timestamp": datetime.now().isoformat()
                            }
                            add_record(record)

                            st.success("✅ Analysis complete!")

                            st.markdown("<div class='divider'></div>", unsafe_allow_html=True)
                            st.subheader("📊 Results")

                            # Results in separate cards
                            col_res1, col_res2 = st.columns(2)

                            with col_res1:
                                st.markdown("""
                                <div class='result-card'>
                                    <div class='result-label'>🫀 Diagnosis</div>
                                    <div class='result-value'>""" + diagnosis_name + """</div>
                                </div>
                                """, unsafe_allow_html=True)

                            with col_res2:
                                st.markdown("""
                                <div class='result-card'>
                                    <div class='result-label'>📊 Confidence</div>
                                    <div class='result-value'>""" + f"{confidence:.1f}%" + """</div>
                                </div>
                                """, unsafe_allow_html=True)

                            col_res3, col_res4 = st.columns(2)

                            with col_res3:
                                st.markdown("""
                                <div class='result-card'>
                                    <div class='result-label'>💓 Heart Rate</div>
                                    <div class='result-value'>""" + f"{bpm} BPM" + """</div>
                                </div>
                                """, unsafe_allow_html=True)

                            with col_res4:
                                st.markdown("""
                                <div class='result-card'>
                                    <div class='result-label'>📈 Rhythm</div>
                                    <div class='result-value'>""" + rhythm + """</div>
                                </div>
                                """, unsafe_allow_html=True)

                            st.markdown("<div class='divider'></div>", unsafe_allow_html=True)

                            st.subheader("📉 ECG Waveform")
                            fig = plot_ecg_signal(clean_signal, peaks)
                            st.plotly_chart(fig, use_container_width=True)

                            st.markdown("<div class='divider'></div>", unsafe_allow_html=True)

                            pdf_fig = plot_ecg_for_pdf(clean_signal, peaks)
                            pdf_buffer = generate_pdf_report(pid, diagnosis_name, confidence, bpm, rhythm, pdf_fig)
                            
                            col_down, col_email = st.columns(2)
                            
                            with col_down:
                                st.download_button(
                                    label="📥 Download PDF Report",
                                    data=pdf_buffer,
                                    file_name=f"ECG_Report_{pid}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.pdf",
                                    mime="application/pdf",
                                    use_container_width=True
                                )
                                
                            with col_email:
                                if st.button("📧 Send Report to Patient", use_container_width=True):
                                    conn = sqlite3.connect("easyg.db")
                                    c = conn.cursor()
                                    c.execute("SELECT name FROM Users WHERE email=? AND role='patient'", (pid,))
                                    pat = c.fetchone()
                                    conn.close()
                                    
                                    if pat:
                                        p_name = pat[0]
                                        subject = f"Your Cardiac Analysis Report - EasyG"
                                        body = f"Hello {p_name},\n\nPlease find attached your automated ECG Analysis Report downloaded from your EasyG patient portal.\n\nDiagnosis: {diagnosis_name}\n\nClinical correlations are advised. Please review this document with your primary cardiologist.\n\nWarm regards,\nEasyG AI Notification System"
                                        
                                        success = send_email_to_patient(pid, subject, body, pdf_buffer, filename=f"ECG_Report_{pid}.pdf")
                                        if success:
                                            st.success(f"✅ REAL EMAIL DISPATCHED: PDF properly encapsulated and delivered securely to `{pid}`")
                                    else:
                                        st.error(f"❌ ERR: Patient Email '{pid}' not found in verification portal.")

                            if confidence > 85 and "normal" not in diagnosis_label.lower():
                                st.error("🚨 CRITICAL ANOMALY: Triggering Automated Emergency Notification Protocol!")
                                conn = sqlite3.connect("easyg.db")
                                c = conn.cursor()
                                c.execute("SELECT name, caregiver_email FROM Users WHERE email=? AND role='patient'", (pid,))
                                pat = c.fetchone()
                                conn.close()
                                
                                if pat:
                                    p_name = pat[0]
                                    c_email = pat[1]
                                    alert_subject = "URGENT MEDICAL ALERT - EasyG Diagnostics"
                                    alert_body = f"URGENT CLINICAL ALERT\n\nDear {p_name},\n\nOur autonomous intelligence matrix has detected a severe critical anomaly in your most recent ECG scan.\n\nFlagged Condition: {diagnosis_name}\n\nThis is a Time-Sensitive Notification. We heavily rely on you to immediately check your patient portal and consult your emergency clinical care provider.\n\n- The EasyG Safety Over-watch System."
                                    
                                    success = send_email_to_patient(pid, alert_subject, alert_body, attachment_buffer=pdf_buffer, filename=f"ECG_Emergency_Report_{pid}.pdf", cc_email=c_email)
                                    if success:
                                        if c_email and str(c_email).strip():
                                            st.warning(f"📧 REAL URGENT MEDICAL EMAIL Alert forcefully pushed to `{pid}` and CC'd to caregiver `{c_email}`")
                                        else:
                                            st.warning(f"📧 REAL URGENT MEDICAL EMAIL Alert forcefully pushed to `{pid}`.")
                                else:
                                    st.warning("⚠️ No valid patient email anchored to this account for Alert dispatches.")
            else:
                st.warning("⚠️ Please upload an ECG image and enter Patient ID")

    elif selected == "📂 Records":
        st.markdown("<div class='header-container'><h1>📂 Patient Records</h1></div>", unsafe_allow_html=True)

        if not st.session_state["scans"]:
            st.info("📭 No records found.")
        else:
            df = pd.DataFrame(st.session_state["scans"])
            
            curr_user = st.session_state["current_user"]
            
            conn = sqlite3.connect("easyg.db")
            c = conn.cursor()
            c.execute("SELECT role FROM Users WHERE email=?", (curr_user,))
            user_data = c.fetchone()
            conn.close()
            role = user_data[0] if user_data else "doctor"
            
            if role == "patient":
                df = df[df["PatientID"] == curr_user]
                if df.empty:
                    st.info("📭 No linked patient records resolved inside user account.")
                    st.stop()
                    
                st.subheader("📈 Your Heart Rate Trends")
                filtered_df = df.copy()
                filtered_df["Timestamp"] = pd.to_datetime(filtered_df["Timestamp"])
                trend_fig = px.line(filtered_df.sort_values("Timestamp"), x="Timestamp", y="Heart Rate (BPM)", 
                                   title="Heart Rate Over Time", markers=True)
                trend_fig.update_layout(plot_bgcolor="#0f172a", paper_bgcolor="#1a1f3a", font=dict(color="white"))
                trend_fig.update_traces(line_color='#06b6d4', marker=dict(color='#ef4444', size=8))
                st.plotly_chart(trend_fig, use_container_width=True)
                
                if st.button("🏥 Request Telehealth Consultation", use_container_width=True):
                    conn = sqlite3.connect("easyg.db")
                    c = conn.cursor()
                    c.execute("UPDATE Users SET telehealth_req=1 WHERE email=?", (curr_user,))
                    conn.commit()
                    conn.close()
                    st.success("✅ Telehealth Request Submitted to Doctor Dashboard!")
                st.markdown("<div class='divider'></div>", unsafe_allow_html=True)

            st.subheader("🔍 Filter Records")
            col_filter1, col_filter2 = st.columns(2)

            with col_filter1:
                patient_filter = st.multiselect("Filter by Patient Email", options=df["PatientID"].unique(), default=df["PatientID"].unique())

            with col_filter2:
                confidence_range = st.slider("Confidence Range (%)", 0, 100, (0, 100))

            filtered_df = df[
                (df["PatientID"].isin(patient_filter)) &
                (df["Confidence (%)"] >= confidence_range[0]) &
                (df["Confidence (%)"] <= confidence_range[1])
            ].copy()

            filtered_df["Status"] = filtered_df.apply(
                lambda x: "🔴 Urgent" if x["Confidence (%)"] > 85 else ("🟡 Pending" if x["Confidence (%)"] > 75 else "🟢 Normal"),
                axis=1
            )

            st.subheader(f"📋 Showing {len(filtered_df)} of {len(df)} Records")
            st.dataframe(filtered_df, use_container_width=True, hide_index=True)

            st.markdown("<div class='divider'></div>", unsafe_allow_html=True)

            col_csv, col_clear = st.columns(2)

            with col_csv:
                csv = filtered_df.to_csv(index=False)
                st.download_button(
                    label="📥 Export as CSV",
                    data=csv,
                    file_name=f"ECG_Records_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
                    mime="text/csv",
                    use_container_width=True
                )

            with col_clear:
                if role == "doctor":
                    if st.button("📦 Batch Export PDFs (ZIP)", use_container_width=True):
                        import zipfile
                        import io
                        zip_buffer = io.BytesIO()
                        with zipfile.ZipFile(zip_buffer, "a", zipfile.ZIP_DEFLATED, False) as zip_file:
                            for idx, row in filtered_df.iterrows():
                                pdf_buf = generate_pdf_report(row["PatientID"], row["Diagnosis"], row["Confidence (%)"], row["Heart Rate (BPM)"], row["Rhythm"], None, row["Notes"], row["Verified"])
                                zip_file.writestr(f"Scan_{row['ScanID']}_{row['PatientID']}.pdf", pdf_buf.getvalue())
                        st.download_button(
                            label="📥 Download ZIP Archive",
                            data=zip_buffer.getvalue(),
                            file_name=f"ECG_BatchExport_{datetime.now().strftime('%Y%m%d_%H%M%S')}.zip",
                            mime="application/zip",
                            use_container_width=True
                        )

            if role == "doctor":
                st.markdown("<div class='divider'></div>", unsafe_allow_html=True)
                st.subheader("👨‍⚕️ Clinical Review & Sign Off")
                unverified = filtered_df[filtered_df["Verified"] == 0]
                if not unverified.empty:
                    opts = {row["ScanID"]: f"Scan #{row['ScanID']} - Patient: {row['PatientID']} ({row['Diagnosis']})" for _, row in unverified.iterrows()}
                    sel_id = st.selectbox("Select Scan to Verify", options=list(opts.keys()), format_func=lambda x: opts[x])
                    c_notes = st.text_area("Clinical Notes", placeholder="Enter official physician determinations here...")
                    if st.button("✅ Clinically Verify"):
                        conn = sqlite3.connect("easyg.db")
                        c = conn.cursor()
                        c.execute("UPDATE Scans SET notes=?, verified=1 WHERE id=?", (c_notes, sel_id))
                        
                        # Fetch scan details to send email
                        c.execute("SELECT patient_email, diagnosis, confidence, bpm, rhythm FROM Scans WHERE id=?", (sel_id,))
                        scan = c.fetchone()
                        
                        if scan:
                            pid, diagnosis, conf, bpm, rhythm = scan
                            c.execute("SELECT name, caregiver_email FROM Users WHERE email=? AND role='patient'", (pid,))
                            pat = c.fetchone()
                            if pat:
                                p_name = pat[0]
                                c_email = pat[1]
                                
                                # Generate updated PDF with notes and verified=True
                                pdf_buffer = generate_pdf_report(pid, diagnosis, conf, bpm, rhythm, None, c_notes, True)
                                
                                subject = f"Clinical Review Completed - EasyG Diagnostics"
                                body = f"Hello {p_name},\n\nYour recent ECG scan ({diagnosis}) has been officially reviewed and verified by your physician.\n\nPhysician's Clinical Notes:\n{c_notes}\n\nPlease find your updated, legally verified medical report attached. Follow up with your doctor regarding these notes.\n\nWarm regards,\nEasyG AI Notification System"
                                
                                success = send_email_to_patient(pid, subject, body, attachment_buffer=pdf_buffer, filename=f"ECG_Verified_Report_{pid}.pdf", cc_email=c_email)
                                if success:
                                    if c_email and str(c_email).strip():
                                        st.success(f"📧 Verified Report dispatched to `{pid}` and CC'd to Caregiver `{c_email}`")
                                    else:
                                        st.success(f"📧 Verified Report dispatched to `{pid}`")
                                        
                        conn.commit()
                        conn.close()
                        st.success("✅ Record Officially Verified! Note: Change will reflect upon next dashboard reload.")
                else:
                    st.success("All displayed scans have been clinically verified.")
                    st.rerun()


if not st.session_state["authenticated"]:
    if st.session_state["page"] == "Login":
        login_page()
    else:
        signup_page()
else:
    app()
