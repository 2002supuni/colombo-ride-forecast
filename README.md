# Colombo Ride-Hailing Demand Forecast

A web app that predicts ride demand 15 minutes ahead across 20 Colombo zones.

## Run locally

```bash
pip install -r requirements.txt
streamlit run app.py
```

Then open http://localhost:8501 in your browser.

## Deploy to Streamlit Cloud (free, public URL)

1. Push this folder to a GitHub repository
2. Go to share.streamlit.io
3. Click "New app"
4. Select your GitHub repo and set main file = app.py
5. Click Deploy

Your app will be live at: https://your-app-name.streamlit.app

## Project structure

```
app.py            ← The entire web app (self-contained)
requirements.txt  ← Python packages needed
README.md         ← This file
```

## Features
- Single zone demand prediction with surge risk
- All-zone heatmap snapshot
- Feature importance chart
- Per-zone model performance
