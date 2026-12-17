from sklearn.model_selection import cross_val_predict
from imblearn.over_sampling import SMOTE

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score
)
import time

from sklearn.ensemble import (
    RandomForestClassifier,
    GradientBoostingClassifier
)
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
import numpy as np

from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
import json
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split


# Paths
INPUT_FILE = Path("outputs/subscriber_features.csv")
OUTPUT_DIR = Path("outputs")
OUTPUT_DIR.mkdir(exist_ok=True)


# Candidate features
NUMERIC_FEATURES = [
    "tenure_months",
    "monthly_charges_inr",
    "support_calls_30d",
    "autopay",
    "tickets_90d",
    "avg_resolution_hours",
    "high_priority_tickets",
    "usage_change_pct",
    "usage_3m_avg_gb",
]

CATEGORICAL_FEATURES = ["line", "contract"]

CANDIDATE_FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES
TARGET = "churned"


def prepare_data():
    df = pd.read_csv(INPUT_FILE)

    # Fill missing ticket counts before other processing
    df[["tickets_90d", "high_priority_tickets"]] = (
        df[["tickets_90d", "high_priority_tickets"]].fillna(0)
    )

    # Encode categorical features before splitting
    X = pd.get_dummies(
        df[CANDIDATE_FEATURES],
        columns=CATEGORICAL_FEATURES,
        drop_first=True
    ).astype(float)

    y = df[TARGET]

    # Stratified train-test split
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )

    return df, X, y, X_train, X_test, y_train, y_test


def task_1_split_baseline():
    (
        df, X, y,
        X_train, X_test,
        y_train, y_test
    ) = prepare_data()

    # Lazy model: predicts no churn for everyone
    lazy_predictions = [0] * len(y_test)

    lazy_accuracy = sum(
        actual == predicted
        for actual, predicted in zip(y_test, lazy_predictions)
    ) / len(y_test)

    lazy_recall = 0.0

    results = {
        "train_rows": int(len(X_train)),
        "test_rows": int(len(X_test)),
        "train_churners": int(y_train.sum()),
        "test_churners": int(y_test.sum()),
        "lazy_accuracy": round(float(lazy_accuracy), 4),
        "lazy_recall": lazy_recall,
    }

    output_file = OUTPUT_DIR / "split_and_baseline.json"

    with open(output_file, "w") as file:
        json.dump(results, file, indent=4)

    print("Task 1 completed!")
    print(json.dumps(results, indent=4))
    print(f"\nSaved to: {output_file}")


def task_2_leakage_detection():
    (
        df, X, y,
        X_train, X_test,
        y_train, y_test
    ) = prepare_data()

    # Create the cancellation reason indicator
    cancellation_indicator = (
        df["cancellation_reason"].notna()
        & (df["cancellation_reason"].astype(str).str.strip() != "")
    ).astype(int)

    # Features used for the leakage scan
    scan_data = df[NUMERIC_FEATURES].copy()

    # Fill missing ticket counts with zero
    scan_data[["tickets_90d", "high_priority_tickets"]] = (
        scan_data[["tickets_90d", "high_priority_tickets"]].fillna(0)
    )

    # Fill avg_resolution_hours with its median for the scan
    scan_data["avg_resolution_hours"] = (
        scan_data["avg_resolution_hours"].fillna(
            scan_data["avg_resolution_hours"].median()
        )
    )

    scan_data["retention_offer_declined"] = (
        df["retention_offer_declined"]
    )

    scan_data["cancellation_reason"] = cancellation_indicator

    # Calculate direction-free single-feature ROC-AUC
    leakage_results = []

    for feature in scan_data.columns:
        auc = roc_auc_score(y, scan_data[feature])
        direction_free_auc = max(auc, 1 - auc)

        leakage_results.append({
            "feature": feature,
            "single_feature_auc": direction_free_auc,
            "flagged": direction_free_auc >= 0.90
        })

    leakage_df = pd.DataFrame(leakage_results)
    leakage_df.to_csv(
        OUTPUT_DIR / "leakage_scan.csv",
        index=False
    )

    # Add the two leakage candidates to the encoded clean features
    X_with_leaks = X.copy()
    X_with_leaks["retention_offer_declined"] = (
        df["retention_offer_declined"]
    )
    X_with_leaks["cancellation_reason"] = cancellation_indicator

    # Compare clean and leakage-containing logistic regression
    comparison_results = []

    for variant, features in [
        ("clean", X),
        ("with_leaks", X_with_leaks)
    ]:
        X_train_variant = features.loc[X_train.index]
        X_test_variant = features.loc[X_test.index]

        model = make_pipeline(
            SimpleImputer(strategy="median"),
            StandardScaler(),
            LogisticRegression(max_iter=1000)
        )

        model.fit(X_train_variant, y_train)

        probabilities = model.predict_proba(X_test_variant)[:, 1]
        test_auc = roc_auc_score(y_test, probabilities)

        coefficients = model.named_steps[
            "logisticregression"
        ].coef_[0]

        absolute_coefficients = np.abs(coefficients)
        largest_abs_coefficient = absolute_coefficients.max()

        other_coefficients = absolute_coefficients[
            absolute_coefficients != largest_abs_coefficient
        ]

        median_abs_other = np.median(other_coefficients)

        comparison_results.append({
            "variant": variant,
            "test_auc": test_auc,
            "largest_abs_coefficient": largest_abs_coefficient,
            "median_abs_other_coefficients": median_abs_other
        })

    comparison_df = pd.DataFrame(comparison_results)
    comparison_df.to_csv(
        OUTPUT_DIR / "leakage_model_comparison.csv",
        index=False
    )

    print("\nTask 2 completed!")

    print("\nLeakage scan:")
    print(leakage_df.to_string(index=False))

    print("\nLeakage model comparison:")
    print(comparison_df.to_string(index=False))


def task_3_model_comparison():
    (
        df, X, y,
        X_train, X_test,
        y_train, y_test
    ) = prepare_data()

    cv = StratifiedKFold(
        n_splits=5,
        shuffle=True,
        random_state=42
    )

    models = {
        "lr": LogisticRegression(max_iter=1000),

        "knn_k3": KNeighborsClassifier(n_neighbors=3),
        "knn_k5": KNeighborsClassifier(n_neighbors=5),
        "knn_k7": KNeighborsClassifier(n_neighbors=7),
        "knn_k9": KNeighborsClassifier(n_neighbors=9),
        "knn_k11": KNeighborsClassifier(n_neighbors=11),
        "knn_k7_manhattan": KNeighborsClassifier(
            n_neighbors=7,
            p=1
        ),

        "dt_entropy": DecisionTreeClassifier(
            criterion="entropy",
            random_state=42
        ),
        "dt_gini": DecisionTreeClassifier(
            criterion="gini",
            random_state=42
        ),
        "dt_entropy_d4": DecisionTreeClassifier(
            criterion="entropy",
            max_depth=4,
            random_state=42
        ),

        "rf_10": RandomForestClassifier(
            n_estimators=10,
            random_state=42
        ),
        "rf_20": RandomForestClassifier(
            n_estimators=20,
            random_state=42
        ),
        "rf_50": RandomForestClassifier(
            n_estimators=50,
            random_state=42
        ),
        "rf_100": RandomForestClassifier(
            n_estimators=100,
            random_state=42
        ),

        "gb_lr0.1": GradientBoostingClassifier(
            learning_rate=0.1,
            max_depth=3,
            n_estimators=100,
            random_state=42
        ),
        "gb_lr0.5": GradientBoostingClassifier(
            learning_rate=0.5,
            max_depth=3,
            n_estimators=100,
            random_state=42
        )
    }

    scoring = ["f1", "roc_auc", "accuracy"]

    results = []

    for name, model in models.items():

        pipeline = make_pipeline(
            SimpleImputer(strategy="median"),
            StandardScaler(),
            model
        )

        start_time = time.perf_counter()

        scores = cross_validate(
            pipeline,
            X_train,
            y_train,
            cv=cv,
            scoring=scoring,
            return_train_score=True,
            n_jobs=-1
        )

        fit_seconds = time.perf_counter() - start_time

        auc_mean = scores["test_roc_auc"].mean()
        auc_std = scores["test_roc_auc"].std(ddof=1)

        results.append({
            "model": name,
            "cv_f1_mean": scores["test_f1"].mean(),
            "cv_f1_std": scores["test_f1"].std(ddof=1),
            "cv_auc_mean": auc_mean,
            "cv_auc_std": auc_std,
            "cv_auc_low": auc_mean - 2 * auc_std,
            "cv_auc_high": auc_mean + 2 * auc_std,
            "cv_accuracy_mean": scores["test_accuracy"].mean(),
            "train_accuracy_mean": scores["train_accuracy"].mean(),
            "fit_seconds_mean": fit_seconds / 5
        })

        print(f"Completed: {name}")

    results_df = pd.DataFrame(results)

    results_df.to_csv(
        OUTPUT_DIR / "model_comparison.csv",
        index=False
    )

    print("\nTask 3 completed!")
    print(results_df.to_string(index=False))


def task_4_imbalance_comparison():
    (
        df, X, y,
        X_train, X_test,
        y_train, y_test
    ) = prepare_data()

    results = []

    # Strategy 1: No correction
    models = {
        "none": LogisticRegression(max_iter=1000),
        "class_weight_balanced": LogisticRegression(
            max_iter=1000,
            class_weight="balanced"
        )
    }

    for strategy, model in models.items():

        pipeline = make_pipeline(
            SimpleImputer(strategy="median"),
            StandardScaler(),
            model
        )

        pipeline.fit(X_train, y_train)

        predictions = pipeline.predict(X_test)
        probabilities = pipeline.predict_proba(X_test)[:, 1]

        results.append({
            "strategy": strategy,
            "accuracy": accuracy_score(y_test, predictions),
            "precision": precision_score(y_test, predictions, zero_division=0),
            "recall": recall_score(y_test, predictions, zero_division=0),
            "f1": f1_score(y_test, predictions, zero_division=0),
            "roc_auc": roc_auc_score(y_test, probabilities)
        })

    # Strategy 3: SMOTE
    imputer = SimpleImputer(strategy="median")
    scaler = StandardScaler()

    X_train_imputed = imputer.fit_transform(X_train)
    X_test_imputed = imputer.transform(X_test)

    X_train_scaled = scaler.fit_transform(X_train_imputed)
    X_test_scaled = scaler.transform(X_test_imputed)

    smote = SMOTE(random_state=42)

    X_train_smote, y_train_smote = smote.fit_resample(
        X_train_scaled,
        y_train
    )

    smote_model = LogisticRegression(max_iter=1000)

    smote_model.fit(X_train_smote, y_train_smote)

    smote_predictions = smote_model.predict(X_test_scaled)
    smote_probabilities = smote_model.predict_proba(X_test_scaled)[:, 1]

    results.append({
        "strategy": "smote",
        "accuracy": accuracy_score(y_test, smote_predictions),
        "precision": precision_score(
            y_test, smote_predictions, zero_division=0
        ),
        "recall": recall_score(
            y_test, smote_predictions, zero_division=0
        ),
        "f1": f1_score(y_test, smote_predictions, zero_division=0),
        "roc_auc": roc_auc_score(y_test, smote_probabilities)
    })

    # Save the comparison
    results_df = pd.DataFrame(results)

    results_df.to_csv(
        OUTPUT_DIR / "imbalance_comparison.csv",
        index=False
    )

    # Update split and baseline JSON with SMOTE counts
    baseline_file = OUTPUT_DIR / "split_and_baseline.json"

    with open(baseline_file, "r") as file:
        baseline = json.load(file)

    baseline["smote_train_rows"] = int(len(y_train_smote))
    baseline["smote_train_churners"] = int(y_train_smote.sum())

    with open(baseline_file, "w") as file:
        json.dump(baseline, file, indent=4)

    print("\nTask 4 completed!")

    print("\nImbalance comparison:")
    print(results_df.to_string(index=False))

    print("\nSMOTE training rows:", len(y_train_smote))
    print("SMOTE training churners:", int(y_train_smote.sum()))



def task_5_threshold_optimisation():
    (
        df, X, y,
        X_train, X_test,
        y_train, y_test
    ) = prepare_data()

    # Plain logistic regression
    pipeline = make_pipeline(
        SimpleImputer(strategy="median"),
        StandardScaler(),
        LogisticRegression(max_iter=1000)
    )

    pipeline.fit(X_train, y_train)

    # Churn probabilities on test data
    probabilities = pipeline.predict_proba(X_test)[:, 1]

    thresholds = np.round(np.arange(0.10, 0.701, 0.05), 2)

    results = []

    for threshold in thresholds:

        predictions = (probabilities >= threshold).astype(int)

        tp = int(((predictions == 1) & (y_test.to_numpy() == 1)).sum())
        fp = int(((predictions == 1) & (y_test.to_numpy() == 0)).sum())
        fn = int(((predictions == 0) & (y_test.to_numpy() == 1)).sum())

        precision = tp / (tp + fp) if (tp + fp) else 0
        recall = tp / (tp + fn) if (tp + fn) else 0

        f1 = (
            2 * precision * recall / (precision + recall)
            if (precision + recall) else 0
        )

        net_value = tp * 0.35 * 4800 - (tp + fp) * 500

        results.append({
            "threshold": float(threshold),
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "net_value_inr": net_value
        })

    results_df = pd.DataFrame(results)

    results_df.to_csv(
        OUTPUT_DIR / "threshold_table.csv",
        index=False
    )

    # Threshold that maximises net value
    net_best_index = results_df["net_value_inr"].idxmax()
    net_best = results_df.loc[net_best_index]

    # F1 maximum; idxmax selects the first (lowest) threshold on ties
    f1_best_index = results_df["f1"].idxmax()
    f1_best = results_df.loc[f1_best_index]

    chosen = {
        "threshold": float(net_best["threshold"]),
        "net_value_inr": float(net_best["net_value_inr"]),
        "f1_optimal_threshold": float(f1_best["threshold"]),
        "net_value_at_f1_optimal_inr": float(
            f1_best["net_value_inr"]
        )
    }

    with open(OUTPUT_DIR / "chosen_threshold.json", "w") as file:
        json.dump(chosen, file, indent=4)

    print("\nTask 5 completed!")

    print("\nThreshold comparison:")
    print(results_df.to_string(index=False))

    print("\nChosen thresholds:")
    print(json.dumps(chosen, indent=4))


def task_6_coefficients_and_churn_scores():
    (
        df, X, y,
        X_train, X_test,
        y_train, y_test
    ) = prepare_data()

    # Plain logistic regression pipeline
    pipeline = make_pipeline(
        SimpleImputer(strategy="median"),
        StandardScaler(),
        LogisticRegression(max_iter=1000)
    )

    # Fit on training data for coefficients
    pipeline.fit(X_train, y_train)

    logistic_model = pipeline.named_steps["logisticregression"]

    coefficients_df = pd.DataFrame({
        "feature": X.columns,
        "coefficient": logistic_model.coef_[0]
    })

    coefficients_df.to_csv(
        OUTPUT_DIR / "lr_coefficients.csv",
        index=False
    )

    # Out-of-fold probabilities for all subscribers
    cv = StratifiedKFold(
        n_splits=5,
        shuffle=True,
        random_state=42
    )

    oof_probabilities = cross_val_predict(
        pipeline,
        X,
        y,
        cv=cv,
        method="predict_proba"
    )[:, 1]

    # Load the selected threshold from Task 5
    with open(OUTPUT_DIR / "chosen_threshold.json", "r") as file:
        chosen = json.load(file)

    threshold = chosen["threshold"]

    # Assign risk bands
    risk_bands = np.where(
        oof_probabilities >= threshold,
        "High",
        np.where(
            oof_probabilities >= threshold / 2,
            "Medium",
            "Low"
        )
    )

    churn_scores = pd.DataFrame({
        "subscriber_id": df["subscriber_id"],
        "churn_probability": np.round(oof_probabilities, 4),
        "risk_band": risk_bands
    })

    churn_scores.to_csv(
        OUTPUT_DIR / "churn_scores.csv",
        index=False
    )

    # Calculate OOF ROC-AUC
    oof_auc = roc_auc_score(y, oof_probabilities)

    # Risk-band summary
    summary = {
        "oof_roc_auc": float(oof_auc),
        "threshold": float(threshold),
        "rows_per_band": {},
        "churn_rate_per_band": {}
    }

    for band in ["High", "Medium", "Low"]:
        mask = churn_scores["risk_band"] == band

        summary["rows_per_band"][band] = int(mask.sum())

        summary["churn_rate_per_band"][band] = float(
            y[mask].mean()
        )

    with open(
        OUTPUT_DIR / "churn_scores_summary.json",
        "w"
    ) as file:
        json.dump(summary, file, indent=4)

    print("\nTask 6 completed!")

    print("\nLogistic regression coefficients:")
    print(coefficients_df.to_string(index=False))

    print("\nOut-of-fold ROC-AUC:", round(oof_auc, 4))

    print("\nChurn score summary:")
    print(json.dumps(summary, indent=4))

    print("\nTotal subscribers scored:", len(churn_scores))

if __name__ == "__main__":
    task_1_split_baseline()
    task_2_leakage_detection()
    task_3_model_comparison()
    task_4_imbalance_comparison()
    task_5_threshold_optimisation()
    task_6_coefficients_and_churn_scores()