LockSense — ML-Based Deadlock Prediction System
LockSense is a machine learning powered web application that predicts whether a given system state will lead to a DEADLOCK or not. It uses the Banker's Algorithm logic combined with trained ML models (Decision Tree, Random Forest, Logistic Regression) to analyze process-resource allocation data and deliver real-time predictions through a clean browser interface.


->Preview : Upload a CSV → Choose a Model → Get Prediction + ROC Curve



->Features
1. Upload any `.csv` file containing system resource allocation data
2. Choose from three ML models: Decision Tree, Random Forest, or Logistic Regression
3. Get instant metrics: Accuracy, Precision, Recall, F1 Score
4. Visual ROC Curve displayed right in the browser
5. Banker's Algorithm verification script included
6. Synthetic dataset generator included for testing



->Project Structure
LockSense:: 
1. index.html                          # Frontend UI (single-page app)
2. main.py                             # FastAPI backend (prediction endpoint)
3. decision_tree.py                    # Decision Tree training & evaluation
4. random_forest_and_logistic_regression.py   # RandomForest + LogisticRegression training & evaluation
5. bankers.py                          # Banker's Algorithm verification
6. Data_ready.py                       # Synthetic dataset generator
7. dataset.csv                         # Training dataset
8. check_data_deadlock.csv             # Sample test/check dataset
9. roc_curve.png                       # Sample ROC Curve output


->Machine Leaning Models Used

1. Decision Tree : Entropy-based split, max depth 6, class-weight balanced
2. Random Forest : 100 estimators, entropy criterion, max depth 10
3. Logistic Regression : liblinear solver, max 1000 iterations
All models are trained on an 70/30 train-test split with stratification.



->Dataset
Each row in the dataset represents one process within a system state. Features include:

1. System_ID — Identifies the system state
2. Process — Process name (P1 to P5)
3. Allocated_R1 to Allocated_R5 — Resources currently allocated
4. Request_R1 to Request_R5 — Additional resources requested
5. MaxNeed_R1 to MaxNeed_R5 — Maximum resource need
6. Available_R1 to Available_R5 — Resources currently available
7. deadlock — Target label (1 = Deadlock, 0 = Safe)

The dataset was synthetically generated using `Data_ready.py`, which uses the Banker's Algorithm to label each system state correctly.



->Tech Stack
1. Frontend — HTML, CSS, JavaScript (vanilla)
2. Backend — Python, FastAPI
3. ML — scikit-learn
4. Data — pandas, numpy
5. Visualization — matplotlib, seaborn
