# 🎓 Student Dropout Predictor

An end-to-end machine learning web application that predicts a student's risk of dropping out based on academic performance, attendance, lifestyle, and demographic factors. Built with a focus on **explainability** — every prediction comes with a visual breakdown of which factors influenced it.

🔗 **Live Demo:** [student-dropout-predictor-built-by-shahzain.streamlit.app](https://student-dropout-predictor-built-by-shahzain.streamlit.app/)

---

## 📌 Overview

Student dropout is a major challenge in higher education. This project simulates a realistic academic environment (10,000 students) and trains a machine learning model to flag at-risk students early, so institutions can intervene before it's too late.

The app takes in details like GPA, attendance rate, stress level, financial background, and more, then returns:
- A **dropout risk prediction** (Low Risk / High Risk)
- A **confidence score** (probability)
- An **interactive chart** explaining exactly which factors pushed the prediction in that direction

---

## 🧠 Model Selection

During experimentation, three algorithms were trained and compared on the same preprocessed dataset to identify the best fit:

| Model | Accuracy | ROC-AUC |
|---|---|---|
| **Logistic Regression** ✅ | **81.20%** | **0.8206** |
| Random Forest | 80.65% | 0.8089 |
| Decision Tree | 78.35% | 0.7515 |

**Logistic Regression was ultimately chosen for the deployed application** — it achieved the highest ROC-AUC while also being the most interpretable, which is essential for an app meant to explain *why* a prediction was made rather than act as a black box. The other two models were only used for comparison and are not part of the final deployed pipeline.

---

## ⚙️ Tech Stack

- **Python** — core language
- **Pandas / NumPy** — data preprocessing
- **Scikit-learn** — model training (Logistic Regression, StandardScaler, LabelEncoder)
- **Streamlit** — interactive web UI
- **Plotly** — interactive explainability charts
- **Joblib** — model serialization

---

## 📊 Dataset

- **10,000** student records, **19** features
- Target: `Dropout` (0 = Retained, 1 = Dropped Out) — 23.5% dropout rate
- Mix of academic (GPA, CGPA, Semester GPA, Attendance), behavioral (Study Hours, Stress Index, Assignment Delay), and demographic (Age, Gender, Family Income, Parental Education) features
- Realistic missing values (~5%) handled via median/mode imputation

---

## ✨ App Features

- Clean, card-based UI with gradient styling
- Organized into collapsible sections: Personal Info, Academic Info, Behavior & Lifestyle, Other Factors
- Descriptive dropdowns and sliders instead of raw unlabeled inputs
- Hover tooltips explaining what each field means and why it matters
- Fully responsive — works on both desktop and mobile
- Interactive Plotly chart showing per-student feature contributions (red = increases risk, green = decreases risk)

---

## 🖼️ Screenshots

_[Add screenshots of the app here — input form and prediction result]_

---

## 📂 Project Structure

```
student-dropout-predictor/
│
├── app.py                  # Streamlit application
├── best_model.pkl           # Trained Logistic Regression model
├── scaler.pkl                # StandardScaler used during training
├── encoders.pkl              # LabelEncoders for categorical features
├── requirements.txt           # Python dependencies
├── .gitignore
├── README.md
│
├── data/
│   └── student_dropout_dataset_v3.csv
│
└── notebooks/
    └── Student_Dropdown.ipynb   # Model training & comparison notebook
```

---

## 🚀 Running Locally

1. Clone the repository:
```bash
git clone https://github.com/<your-username>/student-dropout-predictor.git
cd student-dropout-predictor
```

2. Install dependencies:
```bash
python -m pip install -r requirements.txt
```

3. Run the app:
```bash
python -m streamlit run app.py
```

4. Open the local URL shown in the terminal (usually `http://localhost:8501`).

---

## 📈 Future Improvements

- Add SHAP-based explainability for more rigorous feature attribution
- Deploy a FastAPI backend for scalable inference
- Add a batch-upload mode for predicting on an entire class/cohort at once

---

## 👤 Author

**Shah Zain**
Built as part of a machine learning portfolio project.

If you found this useful, feel free to ⭐ the repo!
