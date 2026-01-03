# 🧬 ResistScan-KPK Global

**AI-Powered Genomic Surveillance System for Antibiotic Resistance Detection**

[![Python](https://img.shields.io/badge/Python-3.11+-blue.svg)](https://www.python.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.52+-red.svg)](https://streamlit.io/)
[![TensorFlow](https://img.shields.io/badge/TensorFlow-2.20+-orange.svg)](https://www.tensorflow.org/)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

## 📋 Overview

ResistScan-KPK is a cutting-edge genomic surveillance platform that leverages hybrid AI (Random Forest + Deep CNN) to detect fluoroquinolone resistance in *Salmonella Typhi* genomes with **98.9% accuracy**. This tool analyzes FASTA sequences to identify resistance markers and predict antibiotic susceptibility.

### 🎯 Key Features

- **Hybrid AI Engine**: Combines Random Forest (statistical analysis) and Deep CNN (pattern recognition)
- **High Accuracy**: 98.9% validated accuracy on 964 genomes
- **Molecular Insights**: Detects specific resistance markers (gyrA mutations, qnrS genes)
- **Real-time Analysis**: Fast genomic sequence processing
- **Premium UI**: Modern glassmorphism design with smooth animations
- **User-Friendly**: Simple drag-and-drop FASTA file upload

## 🚀 Quick Start

### Prerequisites

- Python 3.11 or higher
- pip package manager

### Installation

1. **Clone the repository**
```bash
git clone https://github.com/mk6783336/ResistScan-KPK-global.git
cd ResistScan-KPK-global
```

2. **Install dependencies**
```bash
pip install streamlit pandas numpy joblib tensorflow biopython scikit-learn
```

3. **Launch the application**
```bash
streamlit run app.py
```

4. **Access the app**
- Open your browser and navigate to `http://localhost:8501`

## 📁 Project Structure

```
ResistScan-KPK-global/
├── app.py                 # Main Streamlit application
├── CNN_Model.keras        # Deep learning model (Convolutional Neural Network)
├── RF_Model.pkl          # Random Forest classifier
├── Scaler.pkl            # Feature scaler for normalization
├── feature_names.pkl     # Feature definitions
├── README.md             # Project documentation
└── requirements.txt      # Python dependencies
```

## 🧬 How It Works

1. **Upload**: Upload a FASTA file containing *Salmonella Typhi* genomic sequences
2. **Analysis**: The system extracts genetic markers and k-mer patterns
3. **AI Prediction**: 
   - Random Forest analyzes statistical patterns
   - CNN identifies complex genomic signatures
4. **Diagnosis**: Hybrid consensus determines RESISTANT or SUSCEPTIBLE status
5. **Report**: View molecular breakdown and detected resistance markers

## 🔬 Technical Details

### AI Models
- **Random Forest**: Ensemble learning for robust statistical classification
- **Deep CNN**: Pattern recognition in genomic sequences
- **Training Data**: 964 validated *Salmonella Typhi* genomes

### Resistance Markers Detected
- `gyrA_MUTANT`: Fluoroquinolone resistance mutation
- `qnrS`: Quinolone resistance gene
- `gyrA_WILD`: Wild-type (susceptible) pattern

### Performance Metrics
- **Accuracy**: 98.9%
- **Training Genomes**: 964
- **Target Pathogen**: *Salmonella Typhi*

## 🎨 User Interface

The application features a premium design with:
- Vibrant purple-pink gradient background
- Glassmorphism cards with backdrop blur
- Smooth hover animations
- Responsive layout
- Real-time analysis feedback

## 📊 Use Cases

- **Clinical Diagnostics**: Rapid resistance screening
- **Epidemiological Surveillance**: Track resistance patterns
- **Research**: Study antibiotic resistance mechanisms
- **Public Health**: Inform treatment strategies

## 🛠️ Technologies Used

- **Frontend**: Streamlit
- **ML Framework**: TensorFlow, scikit-learn
- **Data Processing**: Pandas, NumPy
- **Bioinformatics**: Biopython
- **Deployment**: Python 3.13

## 👨‍💻 Developer

**Mujahid**  
BS Bioinformatics  
Hazara University Mansehra, Pakistan 🇵🇰

## 📄 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## 🙏 Acknowledgments

- Hazara University Mansehra for academic support
- Open-source bioinformatics community
- TensorFlow and scikit-learn teams

## 📧 Contact

For questions, collaborations, or support:
- GitHub: [@mk6783336](https://github.com/mk6783336)
- Project: [ResistScan-KPK-global](https://github.com/mk6783336/ResistScan-KPK-global)

## 🌟 Citation

If you use ResistScan-KPK in your research, please cite:

```
Mujahid (2026). ResistScan-KPK: AI-Powered Genomic Surveillance for Antibiotic Resistance.
Hazara University Mansehra. https://github.com/mk6783336/ResistScan-KPK-global
```

---

**Made with ❤️ for advancing genomic surveillance in Pakistan and beyond**
