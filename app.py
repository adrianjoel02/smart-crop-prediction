"""
Smart Crop Prediction System - Flask Backend
Course: MMJ44603 Artificial Intelligence for Agriculture
Semester 2, Academic Year 2025/2026
"""

import os, json, time, datetime
import numpy as np
import joblib
from flask import (
    Flask, render_template, request,
    jsonify, session, redirect, url_for
)

# ─────────────────────────────────────────────
# APP INIT
# ─────────────────────────────────────────────
app = Flask(__name__)
app.secret_key = 'mmj44603-smart-crop-2025'

BASE_DIR   = os.path.dirname(__file__)
MODEL_PATH = os.path.join(BASE_DIR, 'models', 'crop_model.pkl')
META_PATH  = os.path.join(BASE_DIR, 'models', 'metadata.json')

# ─────────────────────────────────────────────
# LOAD MODEL & METADATA
# ─────────────────────────────────────────────
bundle   = joblib.load(MODEL_PATH)
MODEL    = bundle['model']
SCALER   = bundle['scaler']
LE       = bundle['label_encoder']
USE_SC   = bundle['use_scaled']
FEATURES = bundle['features']

with open(META_PATH) as f:
    META = json.load(f)

# ─────────────────────────────────────────────
# CROP INFO CARDS
# ─────────────────────────────────────────────
CROP_INFO = {
    "rice": {
        "icon": "🌾", "color": "#e8b84b",
        "description": "Rice is a staple cereal crop cultivated in flooded paddy fields. It feeds more than half of the world's population and thrives in warm, humid environments with abundant water.",
        "conditions": "High humidity (80–100%), ample rainfall (150–300 mm), warm temperature (20–35°C), slightly acidic to neutral pH (5.5–7.0).",
        "benefits": "Major food crop; supports millions of farmers; suitable for waterlogged soils; multiple harvest cycles per year.",
    },
    "maize": {
        "icon": "🌽", "color": "#f5a623",
        "description": "Maize (corn) is a versatile cereal used for food, feed, and industrial purposes. It is one of the most widely grown crops globally.",
        "conditions": "Moderate rainfall (50–100 mm), warm temperature (18–27°C), well-drained loamy soil, pH 5.8–7.0.",
        "benefits": "High yield potential; multiple uses (food, biofuel, animal feed); drought-tolerant varieties available.",
    },
    "chickpea": {
        "icon": "🫘", "color": "#c8a96e",
        "description": "Chickpea is a protein-rich legume crop important for food security, especially in South Asia and the Mediterranean region.",
        "conditions": "Cool temperatures (15–29°C), low humidity, rainfall 60–90 mm, pH 6.0–7.0.",
        "benefits": "Nitrogen fixation improves soil fertility; high protein content; drought-tolerant.",
    },
    "kidneybeans": {
        "icon": "🫘", "color": "#8b2e2e",
        "description": "Kidney beans are nutritious legumes widely consumed around the world, valued for their high protein and fiber content.",
        "conditions": "Moderate temperature (18–24°C), well-distributed rainfall, well-drained soil, pH 6.0–7.0.",
        "benefits": "Rich in protein and iron; improves soil nitrogen; suitable for intercropping.",
    },
    "pigeonpeas": {
        "icon": "🟤", "color": "#a0784a",
        "description": "Pigeonpeas (tur/arhar) are drought-resistant legumes widely grown in tropical and subtropical regions for food and fodder.",
        "conditions": "Warm temperature (18–38°C), low-moderate rainfall, well-drained soils, pH 5.0–7.0.",
        "benefits": "Excellent drought tolerance; nitrogen fixation; used as food, fodder, and fuel.",
    },
    "mothbeans": {
        "icon": "🟡", "color": "#c8b560",
        "description": "Moth beans are hardy legumes grown in arid and semi-arid regions, known for their extreme drought tolerance.",
        "conditions": "Hot, dry conditions (25–35°C), low rainfall (<50 mm), sandy loam soils, pH 7.0–8.0.",
        "benefits": "Highly drought-tolerant; improves degraded soils; nutritious food for arid regions.",
    },
    "mungbean": {
        "icon": "🟢", "color": "#5a8a3c",
        "description": "Mung beans (green gram) are quick-maturing legumes popular across Asia, valued for nutrition and soil improvement.",
        "conditions": "Warm temperature (25–35°C), moderate humidity, moderate rainfall, pH 6.0–7.0.",
        "benefits": "Short growing season (60–75 days); nitrogen fixation; highly nutritious sprouts and seeds.",
    },
    "blackgram": {
        "icon": "⚫", "color": "#3d3d3d",
        "description": "Black gram (urad dal) is an important protein-rich pulse crop widely cultivated in India and South Asia.",
        "conditions": "Warm temperature (25–35°C), moderate rainfall (60–75 cm), well-drained loamy soil, pH 6.0–7.5.",
        "benefits": "High protein and iron; improves soil health; used in traditional cuisines.",
    },
    "lentil": {
        "icon": "🟠", "color": "#c87941",
        "description": "Lentils are nutrient-dense legumes grown worldwide, especially in cool, dry climates. They are a key protein source in vegetarian diets.",
        "conditions": "Cool temperature (15–25°C), low rainfall, well-drained loamy soil, pH 6.0–8.0.",
        "benefits": "High in protein and fiber; improves soil nitrogen; drought-tolerant; fast-cooking crop.",
    },
    "pomegranate": {
        "icon": "🍎", "color": "#c0392b",
        "description": "Pomegranate is a fruit crop known for its antioxidant-rich seeds. It thrives in hot, dry climates and is commercially valuable.",
        "conditions": "Hot, dry summer (25–35°C), low humidity, moderate rainfall, pH 5.5–7.2.",
        "benefits": "High market value; drought-tolerant; rich in antioxidants; long productive lifespan (15–20 years).",
    },
    "banana": {
        "icon": "🍌", "color": "#f1c40f",
        "description": "Banana is a tropical fruit crop that provides nutrition and income for millions of smallholder farmers in tropical regions.",
        "conditions": "High temperature (26–30°C), high humidity (75–85%), high rainfall (150–300 cm), pH 6.0–7.5.",
        "benefits": "Year-round production; high demand; rich in potassium and vitamins; multiple commercial uses.",
    },
    "mango": {
        "icon": "🥭", "color": "#f39c12",
        "description": "Mango is the 'king of fruits' — a tropical fruit crop with high commercial value and nutritional benefits, widely cultivated in Asia.",
        "conditions": "Dry season needed for flowering (24–27°C), moderate rainfall, well-drained deep soils, pH 5.5–7.5.",
        "benefits": "High export value; rich in vitamins A and C; long productive tree life (40+ years).",
    },
    "grapes": {
        "icon": "🍇", "color": "#8e44ad",
        "description": "Grapes are versatile fruits grown for fresh consumption, juice, and wine production. They thrive in Mediterranean-type climates.",
        "conditions": "Warm to hot temperature (15–35°C), low humidity, moderate rainfall, well-drained soil, pH 6.0–7.0.",
        "benefits": "High commercial value; versatile uses (table fruit, wine, raisins); long-lived perennial crop.",
    },
    "watermelon": {
        "icon": "🍉", "color": "#e74c3c",
        "description": "Watermelon is a warm-season fruit crop prized for its hydrating qualities and sweet flavor, widely grown in tropical regions.",
        "conditions": "Hot temperature (24–35°C), low to moderate humidity, moderate rainfall, sandy loam soil, pH 6.0–7.0.",
        "benefits": "Fast-growing (80–100 days); high water content; popular fresh market crop; drought-tolerant once established.",
    },
    "muskmelon": {
        "icon": "🍈", "color": "#f0c040",
        "description": "Muskmelon (cantaloupe) is a sweet aromatic fruit crop grown in warm, dry climates with well-drained soils.",
        "conditions": "Hot, dry temperature (24–30°C), low humidity, well-drained sandy loam, pH 6.0–7.0.",
        "benefits": "High vitamin A content; fast-maturing crop; good fresh market value.",
    },
    "apple": {
        "icon": "🍎", "color": "#e74c3c",
        "description": "Apple is a temperate fruit crop requiring cold winters for dormancy. It is one of the most widely cultivated fruits globally.",
        "conditions": "Cool temperature (10–25°C), chilling requirements, moderate rainfall, well-drained soil, pH 5.5–6.5.",
        "benefits": "High economic value; long shelf life; rich in fiber; requires cold stratification.",
    },
    "orange": {
        "icon": "🍊", "color": "#e67e22",
        "description": "Orange is a popular citrus fruit rich in vitamin C, cultivated in subtropical and tropical climates worldwide.",
        "conditions": "Warm temperature (15–30°C), moderate humidity, moderate rainfall, well-drained soil, pH 6.0–7.5.",
        "benefits": "Rich in vitamin C; high market demand; long-lived perennial tree; multiple varieties available.",
    },
    "papaya": {
        "icon": "🍑", "color": "#e8a020",
        "description": "Papaya is a fast-growing tropical fruit rich in vitamins and enzymes. It is one of the quickest fruit trees to bear.",
        "conditions": "High temperature (22–36°C), high humidity, moderate to high rainfall (100–200 cm), pH 6.0–7.0.",
        "benefits": "Bears fruit within 9–12 months of planting; rich in papain enzyme; year-round production.",
    },
    "coconut": {
        "icon": "🥥", "color": "#8B6914",
        "description": "Coconut is a tropical palm crop that provides food, oil, fiber, and timber. It is vital to tropical coastal economies.",
        "conditions": "High temperature (25–35°C), high humidity, high rainfall (150–250 cm), sandy coastal soils, pH 5.5–8.0.",
        "benefits": "Multiple uses (food, oil, coir, timber); long productive life (60–80 years); resilient to coastal conditions.",
    },
    "cotton": {
        "icon": "☁️", "color": "#bdc3c7",
        "description": "Cotton is the world's most important natural textile fiber crop, grown in warm subtropical and tropical regions.",
        "conditions": "Hot temperature (21–35°C), low humidity at harvest, moderate rainfall (50–100 cm), pH 6.0–7.0.",
        "benefits": "Major industrial fiber crop; high global demand; drought-tolerant varieties available.",
    },
    "jute": {
        "icon": "🌿", "color": "#27ae60",
        "description": "Jute is a natural fiber crop grown in warm, humid river delta areas. It is the second most important plant fiber after cotton.",
        "conditions": "High temperature (24–37°C), high humidity (70–90%), high rainfall (150–200 cm), alluvial soil, pH 6.0–7.5.",
        "benefits": "Biodegradable natural fiber; improves soil organic matter; important for packaging and textiles.",
    },
    "coffee": {
        "icon": "☕", "color": "#6F4E37",
        "description": "Coffee is one of the world's most valuable crops, grown in tropical highlands. It is the second most-traded commodity globally.",
        "conditions": "Mild temperature (15–28°C), high humidity, high rainfall (150–250 cm), well-drained soil, pH 6.0–6.5.",
        "benefits": "Extremely high commercial value; long-lived perennial (20–30 years); shade-grown varieties support biodiversity.",
    },
    "groundnuts": {
        "icon": "🥜", "color": "#c8a96e",
        "description": "Groundnuts (peanuts) are a vital oilseed and food crop widely grown in tropical and subtropical regions.",
        "conditions": "Warm temperature (20–35°C), moderate rainfall (50–100 cm), light sandy loam soil, pH 5.5–7.0.",
        "benefits": "High oil and protein content; nitrogen fixation; drought-tolerant; important for food security.",
    },
}


# ─────────────────────────────────────────────
# HELPER: PREDICT
# ─────────────────────────────────────────────
def make_prediction(inputs: dict):
    """
    Run inference and return crop label + confidence scores.
    """
    x = np.array([[
        inputs['N'], inputs['P'], inputs['K'],
        inputs['temperature'], inputs['humidity'],
        inputs['ph'], inputs['rainfall']
    ]], dtype=float)

    if USE_SC:
        x = SCALER.transform(x)

    start    = time.time()
    pred_idx = MODEL.predict(x)[0]
    elapsed  = round((time.time() - start) * 1000, 2)   # ms

    crop_name = LE.inverse_transform([pred_idx])[0]

    # Confidence
    if hasattr(MODEL, 'predict_proba'):
        proba   = MODEL.predict_proba(x)[0]
        conf    = round(float(proba[pred_idx]) * 100, 2)
        top5_idx = np.argsort(proba)[::-1][:5]
        top5     = [
            {"crop": LE.inverse_transform([i])[0],
             "confidence": round(float(proba[i]) * 100, 2)}
            for i in top5_idx
        ]
    else:
        conf = 100.0
        top5 = [{"crop": crop_name, "confidence": 100.0}]

    return {
        "crop":       crop_name,
        "confidence": conf,
        "top5":       top5,
        "elapsed_ms": elapsed,
        "timestamp":  datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
    }


# ─────────────────────────────────────────────
# ROUTES
# ─────────────────────────────────────────────

@app.route('/')
def index():
    return render_template('index.html', meta=META, crop_info=CROP_INFO)


@app.route('/predict', methods=['GET', 'POST'])
def predict():
    if request.method == 'POST':
        errors = {}

        def get_float(key, lo, hi):
            try:
                val = float(request.form[key])
                if val < lo or val > hi:
                    errors[key] = f"Must be between {lo} and {hi}."
                return val
            except (KeyError, ValueError):
                errors[key] = "Invalid numeric value."
                return None

        inputs = {
            'N':           get_float('N',           0,   150),
            'P':           get_float('P',           0,   150),
            'K':           get_float('K',           0,   210),
            'temperature': get_float('temperature', 0,    50),
            'humidity':    get_float('humidity',    0,   110),
            'ph':          get_float('ph',          3,    11),
            'rainfall':    get_float('rainfall',    0,   310),
        }

        if errors:
            return render_template('predict.html', errors=errors,
                                   form_values=request.form, meta=META)

        result = make_prediction(inputs)
        result['inputs'] = inputs
        result['crop_info'] = CROP_INFO.get(result['crop'], {})

        # Append to session history (last 10)
        history = session.get('history', [])
        history.insert(0, {
            "timestamp":  result['timestamp'],
            "crop":       result['crop'],
            "confidence": result['confidence'],
            "inputs":     inputs,
        })
        session['history'] = history[:10]

        return render_template('result.html', result=result, meta=META)

    return render_template('predict.html', errors={}, form_values={}, meta=META)


@app.route('/dashboard')
def dashboard():
    return render_template('dashboard.html', meta=META,
                           meta_json=json.dumps(META))


@app.route('/about')
def about():
    return render_template('about.html', meta=META)


@app.route('/dataset')
def dataset():
    return render_template('dataset.html', meta=META,
                           meta_json=json.dumps(META))


@app.route('/crops')
def crops():
    return render_template('crops.html', crop_info=CROP_INFO, meta=META)


@app.route('/history')
def history():
    hist = session.get('history', [])
    return render_template('history.html', history=hist, meta=META)


@app.route('/clear_history', methods=['POST'])
def clear_history():
    session.pop('history', None)
    return redirect(url_for('history'))


# API endpoint
@app.route('/api/predict', methods=['POST'])
def api_predict():
    data = request.get_json(force=True)
    try:
        inputs = {k: float(data[k]) for k in
                  ['N','P','K','temperature','humidity','ph','rainfall']}
        result = make_prediction(inputs)
        return jsonify({"status": "success", "result": result})
    except Exception as e:
        return jsonify({"status": "error", "message": str(e)}), 400


if __name__ == '__main__':
    app.run(debug=True, port=5000)
