import json
import os
from typing import Any

from joblib import load
from sklearn.metrics.pairwise import cosine_similarity
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.enums import ArticleStatus
from app.models import Article, Category

ARTIFACTS_DIR = os.path.join("app", "ml", "artifacts")
METRICS_PATH = os.path.join("app", "ml", "metrics", "metrics.json")

_ARTIFACT_CACHE: dict[str, Any] = {}


def _load_artifacts() -> dict[str, Any]:
    if _ARTIFACT_CACHE:
        return _ARTIFACT_CACHE

    classifier_path = os.path.join(ARTIFACTS_DIR, "category_classifier.joblib")
    vectorizer_path = os.path.join(ARTIFACTS_DIR, "keyword_vectorizer.joblib")
    encoder_path = os.path.join(ARTIFACTS_DIR, "label_encoder.joblib")

    missing = [
        path
        for path in [classifier_path, vectorizer_path, encoder_path]
        if not os.path.exists(path)
    ]
    if missing:
        raise RuntimeError(
            "ML artifacts are missing. Run 'python scripts/train_ml_model.py' first."
        )

    _ARTIFACT_CACHE["classifier"] = load(classifier_path)
    _ARTIFACT_CACHE["vectorizer"] = load(vectorizer_path)
    _ARTIFACT_CACHE["label_encoder"] = load(encoder_path)

    if os.path.exists(METRICS_PATH):
        with open(METRICS_PATH, "r", encoding="utf-8") as metrics_file:
            _ARTIFACT_CACHE["metrics"] = json.load(metrics_file)

    return _ARTIFACT_CACHE


def _get_model_version() -> str | None:
    metrics = _load_artifacts().get("metrics")
    if isinstance(metrics, dict):
        return metrics.get("model_version")
    return None


def _normalize_text(value: str) -> str:
    return " ".join((value or "").split())


def predict_category(abstract: str) -> str | None:
    abstract = _normalize_text(abstract)
    if not abstract:
        return None

    artifacts = _load_artifacts()
    vectorizer = artifacts["vectorizer"]
    classifier = artifacts["classifier"]
    label_encoder = artifacts["label_encoder"]

    vector = vectorizer.transform([abstract])
    prediction = classifier.predict(vector)
    category_name = label_encoder.inverse_transform(prediction)
    return str(category_name[0]) if category_name.size else None


def recommend_keywords(abstract: str, top_n: int = 8) -> list[str]:
    abstract = _normalize_text(abstract)
    if not abstract:
        return []

    artifacts = _load_artifacts()
    vectorizer = artifacts["vectorizer"]
    vector = vectorizer.transform([abstract])
    scores = vector.toarray().flatten()
    if scores.size == 0:
        return []

    terms = vectorizer.get_feature_names_out()
    ranked_indices = scores.argsort()[::-1]
    stop_terms = {
        "paper",
        "papers",
        "article",
        "study",
        "method",
        "methods",
        "result",
        "results",
        "proposed",
        "approach",
        "system",
        "systems",
        "thematic",
    }

    selected: list[str] = []
    selected_phrases: list[str] = []
    selected_tokens: set[str] = set()

    for idx in ranked_indices:
        if scores[idx] <= 0:
            break

        term = str(terms[idx]).strip().lower()
        if len(term) < 4 or term.isnumeric():
            continue
        if term in stop_terms:
            continue

        tokens = [token for token in term.split() if token]
        if not tokens:
            continue
        if len(tokens) == 1 and tokens[0] in stop_terms:
            continue

        if any(term in phrase for phrase in selected_phrases):
            continue

        if len(tokens) == 1 and tokens[0] in selected_tokens:
            continue
        if len(tokens) == 1 and any(tokens[0] in phrase.split() for phrase in selected_phrases):
            continue

        selected.append(term)
        if len(tokens) >= 2:
            selected_phrases.append(term)
        selected_tokens.update(tokens)

        if len(selected) >= top_n:
            break

    return [str(term) for term in selected]


def find_similar_articles(
    db: Session,
    abstract: str,
    exclude_article_id: int | None = None,
    limit: int = 5,
) -> list[dict[str, Any]]:
    abstract = _normalize_text(abstract)
    if not abstract:
        return []

    query = select(Article.id, Article.title, Article.abstract).where(
        Article.status == ArticleStatus.PUBLISHED
    )
    if exclude_article_id is not None:
        query = query.where(Article.id != exclude_article_id)

    rows = db.execute(query).all()
    if not rows:
        return []

    published = [(int(row.id), str(row.title), row.abstract or "") for row in rows]
    published = [(pid, title, _normalize_text(text)) for pid, title, text in published]
    published = [(pid, title, text) for pid, title, text in published if text]

    if not published:
        return []

    artifacts = _load_artifacts()
    vectorizer = artifacts["vectorizer"]

    candidate_texts = [item[2] for item in published]
    vectors = vectorizer.transform([abstract] + candidate_texts)
    similarities = cosine_similarity(vectors[0], vectors[1:]).flatten()

    scored = list(zip(published, similarities))
    scored.sort(key=lambda item: item[1], reverse=True)

    results = []
    for (article_id, title, _), similarity in scored[:limit]:
        results.append(
            {
                "article_id": int(article_id),
                "title": str(title),
                "similarity": float(similarity),
            }
        )

    return results


def get_category_by_name(db: Session, name: str | None) -> Category | None:
    if not name:
        return None
    return db.execute(select(Category).where(Category.name == name)).scalar_one_or_none()


def analyze_abstract(
    abstract: str,
    db: Session,
    exclude_article_id: int | None = None,
) -> dict[str, Any]:
    predicted_name = predict_category(abstract)
    category = get_category_by_name(db, predicted_name)

    return {
        "predicted_category_id": category.id if category else None,
        "predicted_category_name": predicted_name,
        "suggested_tags": recommend_keywords(abstract),
        "similar_articles": find_similar_articles(
            db,
            abstract,
            exclude_article_id=exclude_article_id,
        ),
        "model_version": _get_model_version(),
    }
