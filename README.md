LockSense — ML-Based Deadlock Prediction System
LockSense is a machine learning powered web application that predicts whether a given system state will lead to a DEADLOCK or not. It uses the Banker's Algorithm logic combined with trained ML models (Decision Tree, Random Forest, Logistic Regression) to analyze process-resource allocation data and deliver real-time predictions through a clean browser interface.


->Preview : Upload a CSV → Choose a Model → Get Prediction + ROC Curve



->Features

- Upload any `.csv` file containing system resource allocation data
- Choose from three ML models: Decision Tree, Random Forest, or Logistic Regression
- Get instant metrics: Accuracy, Precision, Recall, F1 Score
- Visual ROC Curve displayed right in the browser
- Banker's Algorithm verification script included
- Synthetic dataset generator included for testing


->Project Structure
LockSense/
│
├── index.html                          # Frontend UI (single-page app)
├── main.py                             # FastAPI backend (prediction endpoint)
├── decision_tree.py                    # Decision Tree training & evaluation
├── random_forest_and_logistic_regression.py   # RandomForest + LogisticRegression training & evaluation
├── bankers.py                          # Banker's Algorithm verification
├── Data_ready.py                       # Synthetic dataset generator
├── dataset.csv                         # Training dataset 
├── check_data_deadlock.csv             # Sample test/check dataset
└── roc_curve.png                       # Sample ROC Curve output



->Models Used
| Model | Description |
| Decision Tree | Entropy-based split, max depth 6, class-weight balanced |
| Random Forest | 100 estimators, entropy criterion, max depth 10 |
| Logistic Regression | liblinear solver, max 1000 iterations |
All models are trained on an 70/30 train-test split with stratification.



->Dataset
Each row in the dataset represents one process within a system state. Features include:

- System_ID — Identifies the system state
- Process — Process name (P1 to P5)
- Allocated_R1 to Allocated_R5 — Resources currently allocated
- Request_R1 to Request_R5 — Additional resources requested
- MaxNeed_R1 to MaxNeed_R5 — Maximum resource need
- Available_R1 to Available_R5 — Resources currently available
- deadlock — Target label (1 = Deadlock, 0 = Safe)

The dataset was synthetically generated using `Data_ready.py`, which uses the Banker's Algorithm to label each system state correctly.



->Tech Stack
- Frontend — HTML, CSS, JavaScript (vanilla)
- Backend — Python, FastAPI
- ML — scikit-learn
- Data — pandas, numpy
- Visualization — matplotlib, seaborn
