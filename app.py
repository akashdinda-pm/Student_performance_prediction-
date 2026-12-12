from flask import Flask, request, jsonify, render_template_string
import pandas as pd
import joblib

app = Flask(__name__)

saved_data = joblib.load("model/student_model.pkl")
model = saved_data["model"]
features = saved_data["features"]
defaults = saved_data["defaults"]

HTML = """
<!DOCTYPE html>
<html>
<head>
    <title>Student Performance Prediction</title>
    <style>
        * { box-sizing: border-box; font-family: 'Segoe UI', Arial, sans-serif; }
        body { margin: 0; padding: 30px 15px; min-height: 100vh; background: #0f172a;
            background-image: radial-gradient(circle at 20% 20%, #1e3a8a 0%, transparent 40%),
                              radial-gradient(circle at 80% 80%, #0e7490 0%, transparent 40%);
            display: flex; justify-content: center; align-items: flex-start; }
        .container { width: 100%; max-width: 560px; background: #1e293b; padding: 32px 28px; border-radius: 18px; border: 1px solid #334155; box-shadow: 0 25px 50px rgba(0,0,0,0.5); }
        .badge { display: inline-block; background: #0ea5e9; color: white; padding: 5px 12px; border-radius: 20px; font-size: 12px; font-weight: bold; }
        .top { text-align: center; margin-bottom: 20px; }
        h1 { color: white; margin: 12px 0 5px 0; font-size: 25px; }
        .subtitle { color: #94a3b8; font-size: 14px; margin: 0; }
        label { display: block; margin-top: 16px; font-weight: 600; color: #e2e8f0; font-size: 13px; text-transform: uppercase; }
        input { width: 100%; padding: 12px 14px; margin-top: 6px; border: 1px solid #475569; border-radius: 10px; font-size: 15px; outline: none; background: #0f172a; color: white; }
        input:focus { border-color: #22d3ee; box-shadow: 0 0 0 3px rgba(34,211,238,0.2); }
        button { width: 100%; padding: 14px; margin-top: 28px; background: #22d3ee; color: #0f172a; border: none; border-radius: 10px; cursor: pointer; font-size: 16px; font-weight: 800; }
        button:hover { background: #06b6d4; }
        .result { margin-top: 25px; padding: 18px; background: #052e16; border: 1px solid #22c55e; text-align: center; border-radius: 12px; }
        .result h2 { margin: 0 0 8px 0; color: #4ade80; font-size: 17px; }
        .result h3 { margin: 4px 0; color: white; }
    </style>
</head>
<body>
<div class="container">
    <div class="top"><span class="badge">AI PREDICTION</span><h1>Student Performance</h1><p class="subtitle">Fill details & get your predicted exam score</p></div>
    <form action="/predict" method="POST">
        {% for feature in features %}
            <label>{{ feature }}</label>
            <input type="text" name="{{ feature }}" value="{{ defaults[feature] }}" required>
        {% endfor %}
        <button type="submit">Predict Now →</button>
    </form>
    {% if prediction is not none %}
    <div class="result"><h2>✓ Prediction Result</h2><h3>Exam Score: {{ prediction }}</h3><h3>Performance: {{ performance }}</h3></div>
    {% endif %}
</div>
</body>
</html>
"""

# --- STANDARD LOGICAL RULE ---
def apply_standard_rules(student, prediction):
    prediction = float(prediction)

    hours = float(student.get("Hours_Studied", 0))
    attendance = float(student.get("Attendance", 0))
    prev_score = float(student.get("Previous_Scores", 0))
    sleep = float(student.get("Sleep_Hours", 0))
    papers = float(student.get("Previous_Papers_Practiced", 0))
    extra = float(student.get("Extracurricular_Activities", 0))

    # 1. Hours Studied
    if hours == 0:
        prediction -= 30
    elif hours < 2:
        prediction -= 15
    elif hours < 4:
        prediction -= 5
    elif hours >= 6 and hours <= 8:
        prediction += 5
    elif hours > 10:
        prediction -= 3  # besi porle tired

    # 2. Attendance
    if attendance < 30:
        prediction = min(prediction, 40)
        prediction -= 10
    elif attendance < 60:
        prediction -= 8
    elif attendance >= 90:
        prediction += 5
    elif attendance >= 75:
        prediction += 2

    # 3. Sleep Hours - sob theke important
    if sleep < 4:
        prediction -= 15
    elif sleep < 6:
        prediction -= 5
    elif sleep >= 6 and sleep <= 8:
        prediction += 5
    elif sleep > 10:
        prediction -= 10  # besi ghum = lazy

    # 4. Previous Papers Practiced
    if papers == 0:
        prediction -= 10
    elif papers < 3:
        prediction -= 5
    elif papers >= 10:
        prediction += 8
    elif papers >= 5:
        prediction += 4

    # 5. Previous Scores
    if prev_score < 30:
        prediction = min(prediction, 50)
    elif prev_score >= 85:
        prediction += 3

    # 6. Extracurricular - besi hole poray effect
    if extra == 1 and hours < 2:
        prediction -= 5

    # 7. Final limit 0-100
    prediction = max(0, min(100, prediction))
    return prediction

@app.route("/")
def home():
    return render_template_string(HTML, features=features, defaults=defaults, prediction=None, performance=None)

@app.route("/predict", methods=["POST"])
def predict():
    try:
        student = {}
        for feature in features:
            value = request.form[feature]
            if pd.api.types.is_numeric_dtype(pd.Series([defaults[feature]])):
                value = float(value)
            student[feature] = value

        student_data = pd.DataFrame([student])
        prediction = model.predict(student_data)[0]

        # Ekhane standard rule apply hobe
        prediction = apply_standard_rules(student, prediction)

        if prediction >= 80:
            performance = "Excellent"
        elif prediction >= 60:
            performance = "Good"
        elif prediction >= 40:
            performance = "Average"
        else:
            performance = "Needs Improvement"

        return render_template_string(HTML, features=features, defaults=student, prediction=round(float(prediction), 2), performance=performance)
    except Exception as e:
        return f"Error: {str(e)}", 400

@app.route("/api/predict", methods=["POST"])
def api_predict():
    try:
        data = request.get_json()
        student_data = pd.DataFrame([data])
        prediction = model.predict(student_data)[0]
        prediction = apply_standard_rules(data, prediction)
        return jsonify({"predicted_score": round(float(prediction), 2)})
    except Exception as e:
        return jsonify({"error": str(e)}), 400

if __name__ == "__main__":
    app.run(debug=True, host="127.0.0.1", port=5000)