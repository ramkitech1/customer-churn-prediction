import joblib
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from preprocessing import load_and_preprocess
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = BASE_DIR / "dataset" / "customer_churn.csv"
MODEL_PATH = BASE_DIR / "model" / "churn_model.pkl"



X, y = load_and_preprocess(DATA_PATH)


X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)


models = {
    "Logistic Regression": LogisticRegression(max_iter=1000),
    "Random Forest": RandomForestClassifier()
}

best_model = None
best_accuracy = 0
best_model_name = ""


for name, model in models.items():

    print(f"\nTraining {name}...\n")

    model.fit(X_train, y_train)
    predictions = model.predict(X_test)

    acc = accuracy_score(y_test, predictions)

    print(f"{name} Accuracy:", acc)
    print("Confusion Matrix:\n", confusion_matrix(y_test, predictions))
    print("Classification Report:\n", classification_report(y_test, predictions))

    
    if acc > best_accuracy:
        best_accuracy = acc
        best_model = model
        best_model_name = name



joblib.dump(best_model, MODEL_PATH)

print("\nBest Model:", best_model_name)
print("Best Accuracy:", best_accuracy)
print("Best model saved to:", MODEL_PATH)