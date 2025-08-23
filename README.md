⚡ Electricity Consumption Predictor — README

This guide shows how to create a Python virtual environment, install requirements, and run the Streamlit app on both Windows and macOS/Linux.

💻 Setup and Installation
1. Create a Python Virtual Environment 🐍

# Windows
python -m venv .venv
.venv\Scripts\Activate.ps1

# macOs
python3 -m venv .venv
source .venv/bin/activat


2. Install Dependencies 📦
pip install --upgrade pip
pip install -r requirements.txt


🚀 Running the App

# Windows (PowerShell or CMD)
streamlit run electricity_app.py

# macOS / Linux
streamlit run electricity_app.py

💡 Using the App
Upload model => Download the file with .joblib (trained model) 
then upload model to run the app and practice with it :) 
