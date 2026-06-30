# ❤️ Heart Disease Prediction

A machine learning project that predicts the risk of heart disease using various classification algorithms, with an interactive **Streamlit** web application for real-time predictions.

---

## 🚀 Project Overview

This project uses the **Heart Failure Prediction Dataset** to build and compare multiple ML classifiers. The best-performing model (KNN) is deployed as a Streamlit web app where users can input health parameters and get an instant prediction.

---

## 📂 Project Structure

```
Heart disease/
├── heart.csv              # Dataset
├── main.py                # Model training & evaluation script
├── app.py                 # Streamlit web application
├── KNN_heart.pkl          # Trained KNN model (saved)
├── scaler.pkl             # Fitted StandardScaler (saved)
├── columns.pkl            # Feature column names (saved)
└── requirements.txt       # Python dependencies
```

---

## 🧠 Models Compared

| Model                | Description                        |
|---------------------|------------------------------------|
| Logistic Regression  | Linear classification baseline     |
| KNN                  | K-Nearest Neighbours ✅ (deployed) |
| Naive Bayes          | Probabilistic classifier           |
| Decision Tree        | Tree-based classifier              |
| SVM (RBF Kernel)     | Support Vector Machine             |

---

## ⚙️ Features Used

- Age, Sex, Chest Pain Type
- Resting Blood Pressure, Cholesterol
- Fasting Blood Sugar, Resting ECG
- Max Heart Rate, Exercise-Induced Angina
- Oldpeak (ST Depression), ST Slope

---

## 🛠️ Setup & Run

### 1. Clone the repository
```bash
git clone https://github.com/<your-username>/heart-disease-prediction.git
cd heart-disease-prediction
```

### 2. Install dependencies
```bash
pip install -r requirements.txt
```

### 3. Train the model (optional — pkl files already included)
```bash
python main.py
```

### 4. Run the Streamlit app
```bash
streamlit run app.py
```

---

## 📊 Dataset

- **Source**: [Heart Failure Prediction Dataset – Kaggle](https://www.kaggle.com/datasets/fedesoriano/heart-failure-prediction)
- **Records**: 918 patients
- **Target**: `HeartDisease` (0 = No, 1 = Yes)

---

## 🤝 Contributing

Pull requests are welcome! Feel free to open an issue for suggestions or bugs.

---

## 📄 License

This project is open-source and available under the [MIT License](LICENSE).
