import argparse
import joblib
import numpy as np
from sklearn.model_selection import train_test_split, RandomizedSearchCV
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from imblearn.pipeline import Pipeline
from imblearn.over_sampling import SMOTE
from sklearn.metrics import classification_report, average_precision_score, precision_recall_curve, auc

from src.preprocessing import load_and_preprocess_data

def main(data_path, out_path):
    # Load
    X, y, preprocessor = load_and_preprocess_data(data_path)

    # Train/Val/Test split (60/20/20)
    X_train, X_temp, y_train, y_temp = train_test_split(
        X, y, test_size=0.4, stratify=y, random_state=42
    )
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp, test_size=0.5, stratify=y_temp, random_state=42
    )

    models = {
        "logreg": LogisticRegression(max_iter=1000, class_weight="balanced", solver="saga"),
        "rf": RandomForestClassifier(class_weight="balanced", n_estimators=200, random_state=42),
        "xgb": XGBClassifier(use_label_encoder=False, eval_metric="logloss", scale_pos_weight=10, random_state=42)
    }

    param_grids = {
        "logreg": {
            "model__C": np.logspace(-2, 2, 5),
            "model__penalty": ["l1", "l2"]
        },
        "rf": {
            "model__n_estimators": [100, 200, 300],
            "model__max_depth": [5, 10, None]
        },
        "xgb": {
            "model__n_estimators": [100, 200],
            "model__max_depth": [3, 5, 7],
            "model__learning_rate": [0.01, 0.1, 0.3]
        }
    }

    best_model = None
    best_score = -1

    for name, model in models.items():
        pipe = Pipeline(steps=[
            ("preprocessor", preprocessor),
            ("smote", SMOTE(sampling_strategy=0.5, random_state=42)),
            ("model", model)
        ])

        search = RandomizedSearchCV(
            pipe,
            param_distributions=param_grids[name],
            n_iter=5,
            scoring="average_precision",
            cv=3,
            n_jobs=-1,
            random_state=42
        )

        search.fit(X_train, y_train)
        y_pred = search.predict(X_val)
        y_proba = search.predict_proba(X_val)[:, 1]

        pr, rc, _ = precision_recall_curve(y_val, y_proba)
        pr_auc = auc(rc, pr)

        print(f"=== {name} ===")
        print(classification_report(y_val, y_pred))
        print("PR AUC:", pr_auc)

        if pr_auc > best_score:
            best_score = pr_auc
            best_model = search.best_estimator_

    # Final evaluation on Test set
    y_pred_test = best_model.predict(X_test)
    y_proba_test = best_model.predict_proba(X_test)[:, 1]
    pr, rc, _ = precision_recall_curve(y_test, y_proba_test)
    pr_auc = auc(rc, pr)
    print("\n=== FINAL BEST MODEL ON TEST ===")
    print(classification_report(y_test, y_pred_test))
    print("Test PR AUC:", pr_auc)

    # Save pipeline
    joblib.dump(best_model, out_path)
    print(f"✅ Best model saved to {out_path}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=str, required=True, help="Path to transactions.csv")
    parser.add_argument("--out", type=str, default="models/fraud_model.pkl", help="Output model file")
    args = parser.parse_args()
    main(args.data, args.out)