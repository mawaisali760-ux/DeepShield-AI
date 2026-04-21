# 🧠 DeepShield AI - Advanced Deepfake Detection System

## Overview
DeepShield AI is an advanced deepfake detection system that uses EfficientNet-B0 with Grad-CAM explainability to detect AI-generated images and videos.

## Features
- 🔍 **Real-time Detection** with confidence scoring
- 🔥 **Explainable AI** with Grad-CAM heatmaps
- 📦 **Batch Processing** for multiple files
- 🎬 **Video Analysis** with temporal consistency
- 📊 **Analytics Dashboard** with real-time statistics
- 🔒 **Privacy First** - All processing done locally

## Technology Stack
- **Backend**: PyTorch, EfficientNet-B0
- **UI**: Gradio with Glassmorphism Design
- **Video Processing**: OpenCV
- **Database**: SQLite

## Installation

### Prerequisites
- Python 3.8 or higher
- pip package manager

### Steps:1

1. **Clone the repository**
```bash
git clone https://github.com/mawaisali760-ux/DeepShield-AI.git
cd DeepShield-AI

''' Step 2: 
1. **Create Virtual Environment**

Windows:
python -m venv venv
venv\Scripts\activate

Linux/Mac:
python3 -m venv venv
source venv/bin/activate

Step 3: Install Dependencies
pip install -r requirements.txt

Step 4: Download the Trained Model

Download best_model-v3.pt from: [ADD YOUR GOOGLE DRIVE LINK HERE]

Place the file in the models/ folder:

mkdir -p models
# Move the downloaded file to models/ folder

Step 5: Run the Application
python web-app.py

Step 6: Open in Browser

Once running, you'll see:
🌐 Launching Gradio app with Glassmorphism UI...
Running on local URL: http://127.0.0.1:7860
