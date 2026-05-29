import json
import os
from datetime import datetime, timezone

import matplotlib.pyplot as plt
import pandas as pd
from joblib import dump
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

DATA_PATH = os.path.join("data", "arxiv_dataset.csv")
ARTIFACTS_DIR = os.path.join("app", "ml", "artifacts")
METRICS_DIR = os.path.join("app", "ml", "metrics")


def main() -> None:
    if not os.path.exists(DATA_PATH):
        raise FileNotFoundError(f"Dataset not found: {DATA_PATH}")

    df = pd.read_csv(DATA_PATH)
    required_columns = {"title", "abstract", "category"}
    missing = required_columns - set(df.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")

    df = df.dropna(subset=["abstract", "category"]).copy()
    df["abstract"] = df["abstract"].astype(str)
    df["category"] = df["category"].astype(str)

    texts = df["abstract"].tolist()
    labels = df["category"].tolist()

    label_encoder = LabelEncoder()
    y = label_encoder.fit_transform(labels)

    X_train, X_test, y_train, y_test = train_test_split(
        texts,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y,
    )

    vectorizer = TfidfVectorizer(
        max_features=50000,
        ngram_range=(1, 2),
        stop_words="english",
    )
    X_train_vec = vectorizer.fit_transform(X_train)
    X_test_vec = vectorizer.transform(X_test)

    model_candidates = {
        "LogisticRegression": LogisticRegression(max_iter=1000, class_weight="balanced"),
        "LinearSVC": LinearSVC(class_weight="balanced", random_state=42),
        "MultinomialNB": MultinomialNB(),
    }

    model_comparison = {}
    best_model_name = None
    best_classifier = None
    best_metrics = None
    best_predictions = None

    for name, model in model_candidates.items():
        model.fit(X_train_vec, y_train)
        predictions = model.predict(X_test_vec)
        accuracy = accuracy_score(y_test, predictions)
        precision, recall, f1, _ = precision_recall_fscore_support(
            y_test,
            predictions,
            average="macro",
            zero_division=0,
        )
        model_comparison[name] = {
            "accuracy": accuracy,
            "precision_macro": precision,
            "recall_macro": recall,
            "f1_macro": f1,
        }

        if best_metrics is None or f1 > best_metrics["f1_macro"]:
            best_model_name = name
            best_classifier = model
            best_metrics = model_comparison[name]
            best_predictions = predictions

    report_text = classification_report(
        y_test,
        best_predictions,
        target_names=label_encoder.classes_.tolist(),
        zero_division=0,
    )

    report_dict = classification_report(
        y_test,
        best_predictions,
        target_names=label_encoder.classes_.tolist(),
        zero_division=0,
        output_dict=True,
    )

    matrix = confusion_matrix(y_test, best_predictions)

    os.makedirs(ARTIFACTS_DIR, exist_ok=True)
    os.makedirs(METRICS_DIR, exist_ok=True)

    model_version = datetime.now(timezone.utc).strftime("%Y%m%d%H%M%S")

    dump(best_classifier, os.path.join(ARTIFACTS_DIR, "category_classifier.joblib"))
    dump(vectorizer, os.path.join(ARTIFACTS_DIR, "keyword_vectorizer.joblib"))
    dump(label_encoder, os.path.join(ARTIFACTS_DIR, "label_encoder.joblib"))

    metrics_path = os.path.join(METRICS_DIR, "metrics.json")
    metrics_payload = {
        "dataset_size": len(df),
        "train_size": len(X_train),
        "test_size": len(X_test),
        "class_names": label_encoder.classes_.tolist(),
        "best_model": best_model_name,
        "model_comparison": model_comparison,
        "accuracy": best_metrics["accuracy"],
        "precision_macro": best_metrics["precision_macro"],
        "recall_macro": best_metrics["recall_macro"],
        "f1_macro": best_metrics["f1_macro"],
        "classification_report": report_dict,
        "classification_report_text": report_text,
        "model_version": model_version,
    }

    with open(metrics_path, "w", encoding="utf-8") as metrics_file:
        json.dump(metrics_payload, metrics_file, ensure_ascii=False, indent=2)

    fig, ax = plt.subplots(figsize=(8, 6))
    image = ax.imshow(matrix, interpolation="nearest", cmap="Blues")
    ax.figure.colorbar(image, ax=ax)
    ax.set(
        xticks=range(len(label_encoder.classes_)),
        yticks=range(len(label_encoder.classes_)),
        xticklabels=label_encoder.classes_,
        yticklabels=label_encoder.classes_,
        ylabel="True label",
        xlabel="Predicted label",
        title="Confusion Matrix",
    )
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right", rotation_mode="anchor")

    fmt = "d"
    thresh = matrix.max() / 2.0 if matrix.size else 0
    for i in range(matrix.shape[0]):
        for j in range(matrix.shape[1]):
            ax.text(
                j,
                i,
                format(matrix[i, j], fmt),
                ha="center",
                va="center",
                color="white" if matrix[i, j] > thresh else "black",
            )

    fig.tight_layout()
    cm_path = os.path.join(METRICS_DIR, "confusion_matrix.png")
    fig.savefig(cm_path, dpi=150)
    plt.close(fig)

    class_distribution = pd.Series(labels).value_counts().to_dict()

    print(f"Dataset size: {len(df)}")
    print(f"Train size: {len(X_train)}")
    print(f"Test size: {len(X_test)}")
    print("Class distribution:")
    for key, value in class_distribution.items():
        print(f"  {key}: {value}")
    print(f"Best model: {best_model_name}")
    print(f"Accuracy: {best_metrics['accuracy']:.4f}")
    print(f"Macro F1: {best_metrics['f1_macro']:.4f}")
    print(f"Saved classifier: {os.path.join(ARTIFACTS_DIR, 'category_classifier.joblib')}")
    print(f"Saved vectorizer: {os.path.join(ARTIFACTS_DIR, 'keyword_vectorizer.joblib')}")
    print(f"Saved label encoder: {os.path.join(ARTIFACTS_DIR, 'label_encoder.joblib')}")
    print(f"Saved metrics: {metrics_path}")
    print(f"Saved confusion matrix: {cm_path}")


if __name__ == "__main__":
    main()
