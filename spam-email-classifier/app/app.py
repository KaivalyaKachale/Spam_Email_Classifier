import os
import pickle
import pandas as pd
from flask import Flask, render_template, request, redirect, url_for, flash, send_file

app = Flask(__name__)
app.secret_key = "supersecretkey"  # Needed for flashing messages

# --- Path setup ---
BASE_DIR = os.path.dirname(os.path.abspath(__file__))  # .../spam-email-classifier/app
ROOT_DIR = os.path.dirname(BASE_DIR)                  # .../spam-email-classifier
MODEL_DIR = os.path.join(ROOT_DIR, "model")
HISTORY_FILE = os.path.join(ROOT_DIR, "history.csv")

# --- Load model and vectorizer ---
model = pickle.load(open(os.path.join(MODEL_DIR, "spam_classifier.pkl"), "rb"))
vectorizer = pickle.load(open(os.path.join(MODEL_DIR, "tfidf_vectorizer.pkl"), "rb"))

# --- Helper to append history ---
def save_history(message, prediction, confidence):
    if os.path.exists(HISTORY_FILE):
        history = pd.read_csv(HISTORY_FILE)
    else:
        history = pd.DataFrame(columns=["Message", "Prediction", "Confidence", "Time"])
    
    from datetime import datetime
    new_entry = {
        "Message": message,
        "Prediction": prediction,
        "Confidence": confidence,
        "Time": datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    }
    history = pd.concat([history, pd.DataFrame([new_entry])], ignore_index=True)
    history.to_csv(HISTORY_FILE, index=False)

# --- Routes ---
@app.route("/", methods=["GET", "POST"])
def index():
    if request.method == "POST":
        message = request.form["message"]
        if not message.strip():
            flash("Please enter a message before submitting!", "error")
            return redirect(url_for("index"))

        # Vectorize and predict
        X = vectorizer.transform([message])
        prediction = model.predict(X)[0]
        confidence = model.predict_proba(X).max()

        label = "Spam" if prediction == 1 else "Not Spam"

        save_history(message, label, round(confidence * 100, 2))

        flash(f"Prediction: {label} (Confidence: {confidence:.2%})", "success")
        return redirect(url_for("index"))

    return render_template("index.html")


@app.route("/history")
def history():
    page = request.args.get("page", 1, type=int)
    per_page = 5

    if os.path.exists(HISTORY_FILE):
        history = pd.read_csv(HISTORY_FILE)
    else:
        history = pd.DataFrame(columns=["Message", "Prediction", "Confidence", "Time"])

    total = len(history)
    pages = (total // per_page) + (1 if total % per_page else 0)
    start = (page - 1) * per_page
    end = start + per_page

    history_page = history.iloc[start:end]

    return render_template(
        "history.html",
        history=history_page.to_dict(orient="records"),
        page=page,
        pages=pages,
    )


@app.route("/clear_history", methods=["POST"])
def clear_history():
    if os.path.exists(HISTORY_FILE):
        os.remove(HISTORY_FILE)
    flash("History cleared successfully!", "success")
    return redirect(url_for("history"))


@app.route("/download_history")
def download_history():
    if os.path.exists(HISTORY_FILE):
        return send_file(HISTORY_FILE, as_attachment=True)
    else:
        flash("No history to download!", "error")
        return redirect(url_for("history"))


if __name__ == "__main__":
    app.run(debug=True)
