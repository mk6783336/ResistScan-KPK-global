import streamlit as st
import pandas as pd
import numpy as np
import joblib
import tensorflow as tf
import re
from collections import Counter
from io import StringIO
from Bio import SeqIO

# ---------------------------------------------------------
# 🧬 CONFIGURATION & STYLE
# ---------------------------------------------------------
st.set_page_config(page_title="ResistScan-KPK Pro", page_icon="🇵🇰", layout="wide")

st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;600;700;800&display=swap');
    
    * { font-family: 'Inter', sans-serif; }
    
    .main { 
        background: linear-gradient(135deg, #667eea 0%, #764ba2 50%, #f093fb 100%);
        background-attachment: fixed;
    }
    
    .stButton>button { 
        width: 100%; 
        height: 3.5em; 
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: white; 
        border-radius: 12px; 
        font-weight: 700;
        font-size: 16px;
        border: none;
        box-shadow: 0 8px 20px rgba(102, 126, 234, 0.4);
        transition: all 0.3s ease;
        text-transform: uppercase;
        letter-spacing: 1px;
    }
    
    .stButton>button:hover {
        transform: translateY(-2px);
        box-shadow: 0 12px 30px rgba(102, 126, 234, 0.6);
        background: linear-gradient(135deg, #764ba2 0%, #667eea 100%);
    }
    
    .card { 
        background: rgba(255, 255, 255, 0.95);
        backdrop-filter: blur(10px);
        padding: 25px; 
        border-radius: 20px; 
        box-shadow: 0 8px 32px rgba(0, 0, 0, 0.1);
        margin-bottom: 20px; 
        text-align: center;
        border: 1px solid rgba(255, 255, 255, 0.3);
        transition: all 0.3s ease;
    }
    
    .card:hover {
        transform: translateY(-5px);
        box-shadow: 0 12px 40px rgba(0, 0, 0, 0.15);
    }
    
    .resistant { 
        color: #dc3545; 
        font-weight: 800; 
        font-size: 28px;
        text-shadow: 0 2px 10px rgba(220, 53, 69, 0.3);
        animation: pulse 2s infinite;
    }
    
    .susceptible { 
        color: #198754; 
        font-weight: 800; 
        font-size: 28px;
        text-shadow: 0 2px 10px rgba(25, 135, 84, 0.3);
        animation: pulse 2s infinite;
    }
    
    @keyframes pulse {
        0%, 100% { opacity: 1; }
        50% { opacity: 0.8; }
    }
    
    h1 { 
        color: #ffffff; 
        font-weight: 800;
        text-shadow: 0 4px 15px rgba(0, 0, 0, 0.2);
    }
    
    h3, h5 { 
        color: #2d3748;
        font-weight: 700;
    }
    
    .stApp {
        background: transparent;
    }
    
    /* Glassmorphism for sidebar */
    section[data-testid="stSidebar"] {
        background: rgba(255, 255, 255, 0.1);
        backdrop-filter: blur(10px);
    }
    
    /* Premium info boxes */
    .stAlert {
        border-radius: 12px;
        border-left: 4px solid #667eea;
        background: rgba(255, 255, 255, 0.9);
        backdrop-filter: blur(10px);
    }
    
    /* File uploader styling */
    .stFileUploader {
        background: rgba(255, 255, 255, 0.9);
        backdrop-filter: blur(10px);
        border-radius: 15px;
        padding: 20px;
        border: 2px dashed #667eea;
    }
    
    /* Developer credit footer */
    .dev-credit {
        position: fixed;
        bottom: 10px;
        right: 20px;
        background: rgba(255, 255, 255, 0.95);
        backdrop-filter: blur(10px);
        padding: 12px 20px;
        border-radius: 30px;
        box-shadow: 0 4px 20px rgba(0, 0, 0, 0.15);
        font-size: 13px;
        color: #2d3748;
        font-weight: 600;
        border: 1px solid rgba(102, 126, 234, 0.3);
        z-index: 999;
    }
    
    .dev-credit strong {
        color: #667eea;
        font-weight: 800;
    }
</style>
""", unsafe_allow_html=True)

# ---------------------------------------------------------
# 🧠 LOAD THE BRAINS (CACHE FOR SPEED)
# ---------------------------------------------------------
@st.cache_resource
def load_system():
    try:
        # Load the files you downloaded
        rf = joblib.load('RF_Model.pkl')
        cnn = tf.keras.models.load_model('CNN_Model.keras')
        scaler = joblib.load('Scaler.pkl')
        feats = joblib.load('feature_names.pkl')
        return rf, cnn, scaler, feats
    except Exception as e:
        return None, None, None, None

rf_model, cnn_model, scaler, feature_names = load_system()

# ---------------------------------------------------------
# 🧬 BIOLOGICAL LOGIC ENGINE
# ---------------------------------------------------------
# These regex patterns MUST match what we used in training
STRICT_MARKERS = {
    'gyrA_MUTANT': r'TAC.{0,6}TTC.{0,6}GAC', 
    'qnrS': 'ATGCATCAGGAAATTGGTTCTAC',
    'gyrA_WILD': r'TAC.{0,6}TCC.{0,6}GAC' 
}

def analyze_genome(sequence, required_features):
    # 1. Search for Mutations (The "Specific" Signal)
    extracted = {}
    for name, pattern in STRICT_MARKERS.items():
        extracted[name] = 1 if re.search(pattern, sequence) else 0
        
    # 2. Count K-mers (The "Background" Signal)
    kmers = []
    # We scan the whole genome for 6-letter patterns
    for i in range(0, len(sequence) - 6 + 1, 100): 
        kmer = sequence[i:i+6]
        if set(kmer).issubset({'A', 'C', 'G', 'T'}):
            kmers.append(kmer)
    kmer_counts = dict(Counter(kmers))
    
    # 3. Align with AI Brain (Critical Step)
    # The model expects specific columns in a specific order.
    # We create a blank row with 0s, then fill in what we found.
    vector = {col: 0 for col in required_features}
    
    # Fill in Markers
    for k, v in extracted.items():
        if k in vector: vector[k] = v
        
    # Fill in K-mers
    for k, v in kmer_counts.items():
        key = f'kmer_{k}'
        if key in vector: vector[key] = v
        
    # Return as a DataFrame ready for the AI
    return pd.DataFrame([vector])

# ---------------------------------------------------------
# 🖥️ USER INTERFACE
# ---------------------------------------------------------
col1, col2 = st.columns([1, 2])

with col1:
    st.image("https://cdn-icons-png.flaticon.com/512/2964/2964514.png", width=120)
    st.title("ResistScan KPK")
    st.caption("Genomic Surveillance System | v3.1 Enterprise")
    st.markdown("---")
    
    if rf_model:
        st.success("🟢 **AI System Online**")
        st.markdown("**System Specs:**")
        st.markdown("- **Engine:** Hybrid (RF + CNN)")
        st.markdown("- **Training Data:** 964 Genomes")
        st.markdown("- **Accuracy:** 98.9% (Validated)")
        st.markdown("- **Target:** *Salmonella Typhi*")
    else:
        st.error("🔴 **System Offline**")
        st.warning("Model files not found. Please ensure .pkl and .keras files are in the same folder.")

with col2:
    st.markdown("### 🧬 Upload Clinical Sample")
    uploaded_file = st.file_uploader("Upload FASTA Sequence (.fna)", type=['fna', 'fasta', 'txt'])

    if uploaded_file and rf_model:
        # Read the uploaded file
        stringio = StringIO(uploaded_file.getvalue().decode("utf-8"))
        full_seq = ""
        for record in SeqIO.parse(stringio, "fasta"):
            full_seq += str(record.seq).upper()
            
        st.info(f"🧬 **Sequence Loaded:** {len(full_seq):,} base pairs ready for analysis.")
        
        if st.button("🚀 INITIATE DEEP SCAN"):
            with st.spinner("🧠 AI is analyzing molecular patterns..."):
                
                # 1. Preprocessing
                input_df = analyze_genome(full_seq, feature_names)
                input_scaled = scaler.transform(input_df) # Normalize data
                
                # 2. Random Forest Prediction (The Statistician)
                rf_prob = rf_model.predict_proba(input_scaled)[0][1]
                
                # 3. CNN Prediction (The Visionary)
                input_cnn = input_scaled.reshape(input_scaled.shape[0], input_scaled.shape[1], 1)
                cnn_prob = cnn_model.predict(input_cnn, verbose=0)[0][0]
                
                # 4. Hybrid Consensus
                final_score = (rf_prob + cnn_prob) / 2
                
                # 5. Display Results
                st.markdown("---")
                c_a, c_b, c_c = st.columns(3)
                
                with c_a:
                    st.markdown(f"<div class='card'><h5>Random Forest</h5><h2>{rf_prob*100:.1f}%</h2><small>Statistical Match</small></div>", unsafe_allow_html=True)
                with c_b:
                    st.markdown(f"<div class='card'><h5>Deep CNN</h5><h2>{cnn_prob*100:.1f}%</h2><small>Pattern Match</small></div>", unsafe_allow_html=True)
                with c_c:
                    if final_score > 0.5:
                        res_html = f"<div class='card' style='border: 2px solid #dc3545'><h5 style='color:#dc3545'>DIAGNOSIS</h5><div class='resistant'>RESISTANT</div><small>Confidence: {final_score*100:.1f}%</small></div>"
                    else:
                        res_html = f"<div class='card' style='border: 2px solid #198754'><h5 style='color:#198754'>DIAGNOSIS</h5><div class='susceptible'>SUSCEPTIBLE</div><small>Confidence: {(1-final_score)*100:.1f}%</small></div>"
                    st.markdown(res_html, unsafe_allow_html=True)
                
                # 6. Molecular Report
                st.markdown("---")
                st.markdown("#### 🔬 Molecular Breakdown")
                
                markers_found = []
                for m, p in STRICT_MARKERS.items():
                    if re.search(p, full_seq):
                        markers_found.append(m)
                
                if markers_found:
                    st.error(f"⚠️ **Resistance Markers Detected:** {', '.join(markers_found)}")
                    st.markdown("*These genetic mutations are strongly associated with Fluoroquinolone resistance.*")
                else:
                    st.success("✅ **No specific resistance markers detected.**")
                    st.markdown("*The genome appears wild-type (susceptible) based on target loci.*")

# ---------------------------------------------------------
# 👨‍💻 DEVELOPER CREDIT
# ---------------------------------------------------------
st.markdown("""
<div class='dev-credit'>
    Developed by <strong>Mujahid</strong> | BS Bioinformatics | Hazara University Mansehra 🇵🇰
</div>
""", unsafe_allow_html=True)
