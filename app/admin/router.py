import json
import os

from fastapi import APIRouter, Depends, HTTPException, Request, status
from fastapi.responses import FileResponse, HTMLResponse
from fastapi.templating import Jinja2Templates
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.auth.dependencies import require_admin
from app.database import get_db
from app.models import Article, Category

router = APIRouter(prefix="/admin", tags=["admin"])
templates = Jinja2Templates(directory="app/templates")

METRICS_DIR = os.path.join("app", "ml", "metrics")
METRICS_JSON_PATH = os.path.join(METRICS_DIR, "metrics.json")
CONFUSION_MATRIX_PATH = os.path.join(METRICS_DIR, "confusion_matrix.png")


@router.get("/ml-metrics", response_class=HTMLResponse)
def ml_metrics(
    request: Request,
    current_user=Depends(require_admin),
) -> HTMLResponse:
    metrics = None
    metrics_error = None
    confusion_matrix_available = os.path.exists(CONFUSION_MATRIX_PATH)
    model_comparison_rows: list[dict[str, object]] = []
    if os.path.exists(METRICS_JSON_PATH):
        try:
            with open(METRICS_JSON_PATH, "r", encoding="utf-8") as metrics_file:
                metrics = json.load(metrics_file)
        except (OSError, json.JSONDecodeError):
            metrics_error = "Не вдалося зчитати метрики ML-моделі."

    if isinstance(metrics, dict):
        raw_comparison = metrics.get("model_comparison")
        if isinstance(raw_comparison, dict):
            for model_name, values in raw_comparison.items():
                if not isinstance(values, dict):
                    continue
                row = {"model": model_name}
                row.update(values)
                model_comparison_rows.append(row)
        elif isinstance(raw_comparison, list):
            for row in raw_comparison:
                if not isinstance(row, dict):
                    continue
                if "model" not in row:
                    model_name = row.get("name") or row.get("model_name")
                    if model_name:
                        row = {**row, "model": model_name}
                model_comparison_rows.append(row)

    return templates.TemplateResponse(
        request=request,
        name="admin/ml_metrics.html",
        context={
            "request": request,
            "current_user": current_user,
            "metrics": metrics,
            "metrics_error": metrics_error,
            "confusion_matrix_available": confusion_matrix_available,
            "model_comparison_rows": model_comparison_rows,
        },
    )


@router.get("/ml-metrics/confusion-matrix")
def confusion_matrix(
    current_user=Depends(require_admin),
):
    if not os.path.exists(CONFUSION_MATRIX_PATH):
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="File not found")

    return FileResponse(
        CONFUSION_MATRIX_PATH,
        filename="confusion_matrix.png",
        media_type="image/png",
    )


@router.get("/categories", response_class=HTMLResponse)
def categories_list(
    request: Request,
    current_user=Depends(require_admin),
    db: Session = Depends(get_db),
) -> HTMLResponse:
    result = db.execute(
        select(Category, func.count(Article.id))
        .outerjoin(Article, Article.category_id == Category.id)
        .group_by(Category.id)
        .order_by(Category.id.asc())
    )
    categories = [
        {"category": category, "article_count": article_count}
        for category, article_count in result.all()
    ]

    return templates.TemplateResponse(
        request=request,
        name="admin/categories.html",
        context={
            "request": request,
            "current_user": current_user,
            "categories": categories,
        },
    )
