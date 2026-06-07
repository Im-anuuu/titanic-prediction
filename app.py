from flask import Flask, render_template, request
import pickle
import numpy as np

app = Flask(__name__)

# Load saved models
ohe_sex      = pickle.load(open('models/ohe_sex.pkl', 'rb'))
ohe_embarked = pickle.load(open('models/ohe_embarked.pkl', 'rb'))
clf          = pickle.load(open('models/clf.pkl', 'rb'))

@app.route('/')
def home():
    return render_template('index.html', result=None)

@app.route('/predict', methods=['POST'])
def predict():
    # ── Get form values ──────────────────────────────────────────
    pclass   = int(request.form['pclass'])
    sex      = request.form['sex']            # 'male' or 'female'
    age      = float(request.form['age'])
    sibsp    = int(request.form['sibsp'])
    parch    = int(request.form['parch'])
    fare     = float(request.form['fare'])
    embarked = request.form['embarked']       # 'S', 'C', or 'Q'

    # ── Encode categorical columns (same as notebook) ────────────
    sex_encoded      = ohe_sex.transform([[sex]])           # shape (1, 2)
    embarked_encoded = ohe_embarked.transform([[embarked]]) # shape (1, 3)

    # ── Combine features in EXACT same order as notebook ─────────
    # Order: X_train_rem (Pclass, SibSp, Parch, Fare) + Age + Sex(2) + Embarked(3)
    rem = np.array([[pclass, sibsp, parch, fare]])          # shape (1, 4)
    age_arr = np.array([[age]])                              # shape (1, 1)

    features = np.concatenate(
        (rem, age_arr, sex_encoded, embarked_encoded), axis=1
    )  # final shape: (1, 9)

    # ── Predict ──────────────────────────────────────────────────
    prediction = clf.predict(features)[0]
    result = "survived" if prediction == 1 else "not_survived"

    return render_template('index.html', result=result)

if __name__ == '__main__':
    app.run(debug=True)
