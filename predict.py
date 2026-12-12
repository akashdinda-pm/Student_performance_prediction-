import pandas as pd
import joblib

# Load trained model
saved_data = joblib.load("model/student_model.pkl")

model = saved_data["model"]
features = saved_data["features"]
defaults = saved_data["defaults"]

# Student details
student = defaults.copy()

# Change student details
student["Hours Studied"] = 6
student["Attendance"] = 90
student["Previous Scores"] = 80
student["Sleep Hours"] = 8
student["Extracurricular Activities"] = "Yes"
student["Sample Question Papers Practiced"] = 5

# Create DataFrame using exact training columns
student_data = pd.DataFrame([student], columns=features)

# Predict
prediction = model.predict(student_data)[0]

# Display result
print("\n================================")
print(" STUDENT PERFORMANCE PREDICTION")
print("================================")

print("Predicted Exam Score:", round(float(prediction), 2))

if prediction >= 80:
    print("Performance: Excellent")

elif prediction >= 60:
    print("Performance: Good")

elif prediction >= 40:
    print("Performance: Average")

else:
    print("Performance: Needs Improvement")

print("================================")