from fastapi import FastAPI, UploadFile, Form
from fastapi.middleware.cors import CORSMiddleware
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, roc_curve
from fastapi.responses import JSONResponse
import io
import base64
import matplotlib.pyplot as plt

app = FastAPI()

# CORS middleware add kiya taki frontend se request allow ho
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)
# POST endpoint create kiya /predict/ ke liye
@app.post("/predict/")
async def predict(file: UploadFile, model_choice: str = Form(...)):

    # Read CSV
    contents = await file.read()
    df = pd.read_csv(io.StringIO(contents.decode('utf-8')))

    if 'deadlock' not in df.columns:
        return JSONResponse(content={"error":"CSV must have 'deadlock' column."}, status_code=400)
    # Features aur target alag kiye
    X = pd.get_dummies(df.drop(columns=['deadlock']))
    y = df['deadlock']
 
    # Train/Test Split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.3, random_state=42, stratify=y
    )

    #  Model select karna user ke choice ke according
    if model_choice == "decision_tree":
        model = DecisionTreeClassifier(
            criterion='entropy', max_depth=6, random_state=42, class_weight='balanced'
        )
    elif model_choice == "random_forest":
        model = RandomForestClassifier(
            n_estimators=100, criterion='entropy', max_depth=10, random_state=42
        )
    elif model_choice == "logistic_regression":
        model = LogisticRegression(max_iter=1000, solver='liblinear')
    else:
        return JSONResponse(content={"error":"Invalid model choice"}, status_code=400)

    # Train model
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)                # Test data ke predictions
    y_prob = model.predict_proba(X_test)[:,1]  # works for all models (Probability predictions (ROC curve ke liye)

    # Metrics
    acc = round(accuracy_score(y_test, y_pred)*100,2)
    prec = round(precision_score(y_test, y_pred, zero_division=0)*100,2)
    rec = round(recall_score(y_test, y_pred, zero_division=0)*100,2)
    f1 = round(f1_score(y_test, y_pred, zero_division=0)*100,2)
    roc_auc = round(roc_auc_score(y_test, y_prob)*100,2)

    # ROC Curve plot karna 
    fig, ax = plt.subplots(figsize=(5,4))
    fpr, tpr, _ = roc_curve(y_test, y_prob)              # fpr = false positive rate, tpr = true positive rate
    ax.plot(fpr, tpr, color='blue', label=f'ROC Curve (AUC={roc_auc}%)')          # ROC curve plot
    ax.plot([0,1],[0,1], color='red', linestyle='--')               # diagonal line for reference
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.legend()
    ax.set_title("ROC Curve")

    # ROC curve ko base64 image me convert kiya taaki frontend me show ho sake
    buf = io.BytesIO()
    plt.savefig(buf, format='png', bbox_inches='tight')
    buf.seek(0)
    img_base64 = base64.b64encode(buf.getvalue()).decode('utf-8')
    plt.close()

    # final Prediction
    prediction = "Deadlock Detected" if np.mean(y_pred) > 0.5 else "No Deadlock"

    # JSON response return karna metrics ke saath
    return {
        "prediction": prediction,
        "accuracy": acc,
        "precision": prec,
        "recall": rec,
        "f1": f1,
        "roc_curve": f"data:image/png;base64,{img_base64}"
    }