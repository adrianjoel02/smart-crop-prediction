# 🌱 Smart Crop Prediction System
**MMJ44603 — Artificial Intelligence for Agriculture**
Semester 2, Academic Year 2025/2026

---

## Project Overview
AI-powered Decision Support System that recommends the best crop based on
soil nutrients (N, P, K) and environmental conditions (temperature, humidity, pH, rainfall).

## Tech Stack
- **Backend:** Python 3.10+ / Flask
- **ML:** Scikit-Learn (5 algorithms)
- **Frontend:** HTML5 / Bootstrap 5 / Chart.js
- **Model:** Best-performing algorithm saved as `crop_model.pkl`

## Quick Start

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Train models (first run only)
python train_model.py

# 3. Launch app
python app.py

# 4. Open browser
# http://localhost:5000
```

## Dataset
- Source: Kaggle — Crop Recommendation Dataset
- Records: 8,800
- Features: N, P, K, temperature, humidity, ph, rainfall
- Classes: 22 crop types (400 records each — perfectly balanced)

## Machine Learning Models
| Algorithm     | Accuracy |
|---------------|----------|
| Decision Tree | ~92.78%  |
| Random Forest | ~91.53%  |
| KNN           | ~91.48%  |
| SVM           | ~93.24%  |
| Naive Bayes   | ~93.81%  |

## Project Structure
```
smart_crop_app/
├── app.py              # Flask backend
├── train_model.py      # ML training script
├── requirements.txt
├── data/
│   └── crop_recommendation.csv
├── models/
│   ├── crop_model.pkl  # Trained model
│   └── metadata.json   # Performance metrics
├── templates/
│   ├── base.html
│   ├── index.html
│   ├── predict.html
│   ├── result.html
│   ├── dashboard.html
│   ├── about.html
│   ├── dataset.html
│   ├── crops.html
│   └── history.html
└── static/
    ├── css/style.css
    └── js/script.js
```

## Pages
1. **Home** — Landing page with hero, features, model snapshot
2. **Predict** — Input form for soil/environmental data
3. **Result** — Crop recommendation with confidence score
4. **Dashboard** — Model performance charts and comparison
5. **Crops** — Information library for all 22 crops
6. **Dataset** — Dataset statistics and variable descriptions
7. **About** — Project info, objectives, and references
8. **History** — Session prediction history

## API Endpoint
```
POST /api/predict
Content-Type: application/json

{
  "N": 90, "P": 42, "K": 43,
  "temperature": 20.9, "humidity": 82.0,
  "ph": 6.5, "rainfall": 202.9
}
```

---
© 2025/2026 MMJ44603 Mini Project
