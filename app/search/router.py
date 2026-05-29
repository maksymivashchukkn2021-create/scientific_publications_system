import os

from fastapi import APIRouter, Depends, HTTPException, Query, Request, status
from fastapi.responses import HTMLResponse
from fastapi.templating import Jinja2Templates
from sqlalchemy import func, or_, select
from sqlalchemy.orm import Session, selectinload

from app.auth.dependencies import get_optional_current_user
from app.config import UPLOAD_DIR
from app.database import get_db
from app.enums import ArticleStatus
from app.models import Article, Category, Tag

router = APIRouter(prefix="/publications", tags=["search"])
templates = Jinja2Templates(directory="app/templates")


def _resolve_pdf_path(stored_path: str | None) -> str | None:
    if not stored_path:
        return None
    base_dir = os.path.abspath(UPLOAD_DIR)
    raw_path = stored_path if os.path.isabs(stored_path) else os.path.join(os.getcwd(), stored_path)
    file_path = os.path.abspath(raw_path)
    try:
        if os.path.commonpath([file_path, base_dir]) != base_dir:
            return None
    except ValueError:
        return None
    return file_path


@router.get("", response_class=HTMLResponse)
def list_publications(
    request: Request,
    q: str | None = Query(default=None),
    category_id: str | None = Query(default=None),
    tags: str | None = Query(default=None),
    current_user=Depends(get_optional_current_user),
    db: Session = Depends(get_db),
) -> HTMLResponse:
    def _parse_optional_int(raw_value: str | None) -> int | None:
        if raw_value is None:
            return None
        cleaned = raw_value.strip()
        if not cleaned:
            return None
        try:
            return int(cleaned)
        except ValueError:
            return None

    def _normalize_tags(raw_value: str | None) -> list[str]:
        if not raw_value:
            return []
        items = [item.strip().lower() for item in raw_value.split(",")]
        filtered = [item for item in items if item]
        unique: list[str] = []
        seen: set[str] = set()
        for item in filtered:
            if item in seen:
                continue
            seen.add(item)
            unique.append(item)
        return unique

    order_expr = func.coalesce(Article.updated_at, Article.created_at).desc()
    search_value = q.strip() if q else ""
    category_id_value = _parse_optional_int(category_id)
    tags_value = _normalize_tags(tags)

    base_query = select(Article).where(Article.status == ArticleStatus.PUBLISHED)
    if search_value:
        search_pattern = f"%{search_value}%"
        base_query = base_query.where(
            or_(
                Article.title.ilike(search_pattern),
                Article.authors_text.ilike(search_pattern),
                Article.abstract.ilike(search_pattern),
            )
        )
    if category_id_value:
        base_query = base_query.where(Article.category_id == category_id_value)
    for tag_term in tags_value:
        pattern = f"%{tag_term}%"
        base_query = base_query.where(Article.tags.any(Tag.name.ilike(pattern)))

    result = db.execute(
        base_query.options(selectinload(Article.category), selectinload(Article.tags))
        .order_by(order_expr)
    )
    publications = list(result.scalars().all())

    published_total = db.execute(
        select(func.count(Article.id)).where(Article.status == ArticleStatus.PUBLISHED)
    ).scalar_one()

    categories = list(
        db.execute(
            select(Category)
            .join(Article, Article.category_id == Category.id)
            .where(Article.status == ArticleStatus.PUBLISHED)
            .distinct()
            .order_by(Category.name)
        ).scalars()
    )
    tags_input = ", ".join(tags_value)

    return templates.TemplateResponse(
        request=request,
        name="search/index.html",
        context={
            "request": request,
            "current_user": current_user,
            "publications": publications,
            "published_total": published_total,
            "categories": categories,
            "tags_input": tags_input,
            "q": search_value,
            "selected_category_id": category_id_value,
            "has_filters": bool(search_value or category_id_value or tags_value),
        },
    )


@router.get("/{article_id}", response_class=HTMLResponse)
def publication_detail(
    request: Request,
    article_id: int,
    current_user=Depends(get_optional_current_user),
    db: Session = Depends(get_db),
) -> HTMLResponse:
    article = (
        db.execute(
            select(Article)
            .where(Article.id == article_id, Article.status == ArticleStatus.PUBLISHED)
            .options(selectinload(Article.category), selectinload(Article.tags))
        )
        .scalars()
        .first()
    )
    if not article:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Article not found")

    file_path = _resolve_pdf_path(article.pdf_path)
    pdf_available = bool(file_path and os.path.exists(file_path))
    pdf_filename = os.path.basename(file_path) if pdf_available else None

    return templates.TemplateResponse(
        request=request,
        name="search/detail.html",
        context={
            "request": request,
            "current_user": current_user,
            "article": article,
            "pdf_available": pdf_available,
            "pdf_filename": pdf_filename,
        },
    )
