import os
import shutil
import uuid

from fastapi import APIRouter, Depends, File, Form, HTTPException, Request, UploadFile, status
from fastapi.responses import FileResponse, HTMLResponse, RedirectResponse
from fastapi.templating import Jinja2Templates
from sqlalchemy import delete, select
from sqlalchemy.orm import Session

from app.auth.dependencies import get_current_user, get_optional_current_user, require_author
from app.config import UPLOAD_DIR
from app.enums import ArticleStatus
from app.ml.service import analyze_abstract
from app.models import (
    Article,
    ArticleStatusHistory,
    ArticleTag,
    Category,
    MLAnalysisResult,
    ModerationComment,
    Tag,
)
from app.database import get_db

router = APIRouter(prefix="/articles", tags=["articles"])
templates = Jinja2Templates(directory="app/templates")

EDITABLE_STATUSES = {ArticleStatus.DRAFT, ArticleStatus.NEEDS_REVISION}
STATUS_BADGES = {
    ArticleStatus.DRAFT.value: "secondary",
    ArticleStatus.UNDER_REVIEW.value: "warning",
    ArticleStatus.NEEDS_REVISION.value: "info",
    ArticleStatus.REJECTED.value: "danger",
    ArticleStatus.PUBLISHED.value: "success",
}


def _parse_category_id(raw_value: str | None) -> int | None:
    if not raw_value:
        return None
    try:
        return int(raw_value)
    except ValueError:
        return None


def _save_pdf(upload: UploadFile) -> str:
    os.makedirs(UPLOAD_DIR, exist_ok=True)
    safe_name = os.path.basename(upload.filename or "")
    unique_name = f"{uuid.uuid4().hex}_{safe_name}"
    file_path = os.path.join(UPLOAD_DIR, unique_name)
    with open(file_path, "wb") as output_file:
        upload.file.seek(0)
        shutil.copyfileobj(upload.file, output_file)
    project_root = os.path.abspath(os.getcwd())
    return os.path.relpath(os.path.abspath(file_path), project_root)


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


def _build_pdf_context(article: Article | None) -> dict[str, object]:
    if not article or not article.pdf_path:
        return {
            "pdf_file_exists": False,
            "pdf_file_missing": False,
            "pdf_filename": None,
        }

    file_path = _resolve_pdf_path(article.pdf_path)
    if not file_path:
        return {
            "pdf_file_exists": False,
            "pdf_file_missing": True,
            "pdf_filename": os.path.basename(article.pdf_path),
        }

    exists = os.path.exists(file_path)
    return {
        "pdf_file_exists": exists,
        "pdf_file_missing": not exists,
        "pdf_filename": os.path.basename(file_path),
    }


def _load_categories(db: Session) -> list[Category]:
    result = db.execute(select(Category).order_by(Category.name))
    return list(result.scalars().all())


def _get_latest_ml_result(db: Session, article_id: int) -> MLAnalysisResult | None:
    result = db.execute(
        select(MLAnalysisResult)
        .where(MLAnalysisResult.article_id == article_id)
        .order_by(MLAnalysisResult.created_at.desc(), MLAnalysisResult.id.desc())
    )
    return result.scalars().first()


def _get_predicted_category_name(db: Session, result: MLAnalysisResult | None) -> str | None:
    if not result or not result.predicted_category_id:
        return None
    category = db.execute(
        select(Category).where(Category.id == result.predicted_category_id)
    ).scalar_one_or_none()
    return category.name if category else None


def _normalize_tags(tags_text: str) -> list[str]:
    raw_items = [item.strip().lower() for item in tags_text.split(",")]
    filtered = [item for item in raw_items if item]
    unique: list[str] = []
    seen: set[str] = set()
    for item in filtered:
        if item in seen:
            continue
        seen.add(item)
        unique.append(item)
    return unique


def _normalize_tag_list(tags: list[str] | None) -> list[str]:
    if not tags:
        return []
    return _normalize_tags(",".join(str(tag) for tag in tags))


def _build_ml_form_context(article: Article, ml_result: MLAnalysisResult | None) -> dict[str, object]:
    confirmed_tags = [tag.name for tag in article.tags] if article.tags else []
    suggested_tags = ml_result.suggested_tags if ml_result and ml_result.suggested_tags else []
    initial_tags = confirmed_tags if confirmed_tags else [str(tag) for tag in suggested_tags]
    tags_text = ", ".join(str(tag) for tag in initial_tags)
    category_id = ml_result.predicted_category_id if ml_result else article.category_id
    return {
        "ml_form_category_id": category_id,
        "ml_form_tags": tags_text,
        "confirmed_tags": confirmed_tags,
    }


def _load_moderation_comments(db: Session, article_id: int) -> list[ModerationComment]:
    return list(
        db.execute(
            select(ModerationComment)
            .where(ModerationComment.article_id == article_id)
            .order_by(ModerationComment.created_at.desc())
        ).scalars().all()
    )


@router.get("/my", response_class=HTMLResponse)
def my_articles(
    request: Request,
    current_user=Depends(require_author),
    db: Session = Depends(get_db),
) -> HTMLResponse:
    result = db.execute(
        select(Article).where(Article.created_by == current_user.id).order_by(Article.created_at.desc())
    )
    articles = list(result.scalars().all())
    return templates.TemplateResponse(
        request=request,
        name="articles/my.html",
        context={
            "request": request,
            "current_user": current_user,
            "articles": articles,
            "status_badges": STATUS_BADGES,
            "editable_statuses": {status.value for status in EDITABLE_STATUSES},
        },
    )


@router.get("/create", response_class=HTMLResponse)
def create_article_form(
    request: Request,
    current_user=Depends(require_author),
    db: Session = Depends(get_db),
) -> HTMLResponse:
    categories = _load_categories(db)
    return templates.TemplateResponse(
        request=request,
        name="articles/form.html",
        context={
            "request": request,
            "current_user": current_user,
            "categories": categories,
            "has_categories": bool(categories),
            "article": None,
            "form_data": {},
            "editable": True,
            "ml_result": None,
            "predicted_category_name": None,
            "ml_form_category_id": None,
            "ml_form_tags": "",
            "confirmed_tags": [],
            "moderation_comments": [],
        },
    )


@router.post("/create")
def create_article(
    request: Request,
    title: str = Form(...),
    authors_text: str = Form(...),
    abstract: str = Form(...),
    category_id: str | None = Form(default=None),
    pdf_file: UploadFile | None = File(default=None),
    current_user=Depends(require_author),
    db: Session = Depends(get_db),
):
    categories = _load_categories(db)
    selected_category_id = _parse_category_id(category_id)

    if pdf_file and pdf_file.filename:
        is_pdf = pdf_file.filename.lower().endswith(".pdf") or pdf_file.content_type == "application/pdf"
        if not is_pdf:
            return templates.TemplateResponse(
                request=request,
                name="articles/form.html",
                context={
                    "request": request,
                    "current_user": current_user,
                    "categories": categories,
                    "has_categories": bool(categories),
                    "article": None,
                    "form_data": {
                        "title": title,
                        "authors_text": authors_text,
                        "abstract": abstract,
                        "category_id": selected_category_id,
                    },
                    "editable": True,
                    "error": "Файл має бути у форматі PDF.",
                },
            )

    pdf_path = None
    if pdf_file and pdf_file.filename:
        pdf_path = _save_pdf(pdf_file)

    article = Article(
        title=title,
        authors_text=authors_text,
        abstract=abstract,
        category_id=selected_category_id,
        created_by=current_user.id,
        status=ArticleStatus.DRAFT,
        pdf_path=pdf_path,
    )
    db.add(article)
    db.commit()
    db.refresh(article)

    return RedirectResponse(url=f"/articles/{article.id}/edit", status_code=303)


@router.get("/{article_id}/edit", response_class=HTMLResponse)
def edit_article_form(
    request: Request,
    article_id: int,
    current_user=Depends(require_author),
    db: Session = Depends(get_db),
) -> HTMLResponse:
    article = db.execute(
        select(Article).where(Article.id == article_id, Article.created_by == current_user.id)
    ).scalar_one_or_none()
    if not article:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Article not found")

    categories = _load_categories(db)
    editable = article.status in EDITABLE_STATUSES
    ml_result = _get_latest_ml_result(db, article.id)
    predicted_category_name = _get_predicted_category_name(db, ml_result)
    ml_form_context = _build_ml_form_context(article, ml_result)
    moderation_comments = _load_moderation_comments(db, article.id)

    return templates.TemplateResponse(
        request=request,
        name="articles/form.html",
        context={
            "request": request,
            "current_user": current_user,
            "categories": categories,
            "has_categories": bool(categories),
            "article": article,
            "form_data": {},
            "editable": editable,
            "error": None if editable else "Редагування доступне лише для статусів чернетка або потребує доопрацювання.",
            "ml_result": ml_result,
            "predicted_category_name": predicted_category_name,
            "moderation_comments": moderation_comments,
            **ml_form_context,
            **_build_pdf_context(article),
        },
    )


@router.post("/{article_id}/edit")
def edit_article(
    request: Request,
    article_id: int,
    title: str = Form(...),
    authors_text: str = Form(...),
    abstract: str = Form(...),
    category_id: str | None = Form(default=None),
    current_user=Depends(require_author),
    db: Session = Depends(get_db),
):
    article = db.execute(
        select(Article).where(Article.id == article_id, Article.created_by == current_user.id)
    ).scalar_one_or_none()
    if not article:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Article not found")

    if article.status not in EDITABLE_STATUSES:
        categories = _load_categories(db)
        ml_result = _get_latest_ml_result(db, article.id)
        ml_form_context = _build_ml_form_context(article, ml_result)
        moderation_comments = _load_moderation_comments(db, article.id)
        return templates.TemplateResponse(
            request=request,
            name="articles/form.html",
            context={
                "request": request,
                "current_user": current_user,
                "categories": categories,
                "has_categories": bool(categories),
                "article": article,
                "form_data": {},
                "editable": False,
                "error": "Редагування доступне лише для статусів чернетка або потребує доопрацювання.",
                "ml_result": ml_result,
                "predicted_category_name": _get_predicted_category_name(db, ml_result),
                "moderation_comments": moderation_comments,
                **ml_form_context,
                **_build_pdf_context(article),
            },
        )

    article.title = title
    article.authors_text = authors_text
    article.abstract = abstract
    article.category_id = _parse_category_id(category_id)

    db.commit()

    return RedirectResponse(url="/articles/my", status_code=303)


@router.post("/{article_id}/pdf")
def upload_pdf(
    request: Request,
    article_id: int,
    pdf_file: UploadFile | None = File(default=None),
    current_user=Depends(require_author),
    db: Session = Depends(get_db),
):
    article = db.execute(
        select(Article).where(Article.id == article_id, Article.created_by == current_user.id)
    ).scalar_one_or_none()
    if not article:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Article not found")

    if article.status not in EDITABLE_STATUSES:
        categories = _load_categories(db)
        ml_result = _get_latest_ml_result(db, article.id)
        ml_form_context = _build_ml_form_context(article, ml_result)
        moderation_comments = _load_moderation_comments(db, article.id)
        return templates.TemplateResponse(
            request=request,
            name="articles/form.html",
            context={
                "request": request,
                "current_user": current_user,
                "categories": categories,
                "has_categories": bool(categories),
                "article": article,
                "form_data": {},
                "editable": False,
                "error": "Завантаження PDF доступне лише для статусів чернетка або потребує доопрацювання.",
                "ml_result": ml_result,
                "predicted_category_name": _get_predicted_category_name(db, ml_result),
                "moderation_comments": moderation_comments,
                **ml_form_context,
                **_build_pdf_context(article),
            },
            status_code=status.HTTP_403_FORBIDDEN,
        )

    if not pdf_file or not pdf_file.filename:
        categories = _load_categories(db)
        ml_result = _get_latest_ml_result(db, article.id)
        ml_form_context = _build_ml_form_context(article, ml_result)
        moderation_comments = _load_moderation_comments(db, article.id)
        return templates.TemplateResponse(
            request=request,
            name="articles/form.html",
            context={
                "request": request,
                "current_user": current_user,
                "categories": categories,
                "has_categories": bool(categories),
                "article": article,
                "form_data": {},
                "editable": True,
                "error": "Оберіть PDF-файл для завантаження.",
                "ml_result": ml_result,
                "predicted_category_name": _get_predicted_category_name(db, ml_result),
                "moderation_comments": moderation_comments,
                **ml_form_context,
                **_build_pdf_context(article),
            },
        )

    is_pdf = pdf_file.filename.lower().endswith(".pdf") or pdf_file.content_type == "application/pdf"
    if not is_pdf:
        categories = _load_categories(db)
        ml_result = _get_latest_ml_result(db, article.id)
        ml_form_context = _build_ml_form_context(article, ml_result)
        moderation_comments = _load_moderation_comments(db, article.id)
        return templates.TemplateResponse(
            request=request,
            name="articles/form.html",
            context={
                "request": request,
                "current_user": current_user,
                "categories": categories,
                "has_categories": bool(categories),
                "article": article,
                "form_data": {},
                "editable": True,
                "error": "Файл має бути у форматі PDF.",
                "ml_result": ml_result,
                "predicted_category_name": _get_predicted_category_name(db, ml_result),
                "moderation_comments": moderation_comments,
                **ml_form_context,
                **_build_pdf_context(article),
            },
        )

    old_file_path = _resolve_pdf_path(article.pdf_path)
    new_relative_path = _save_pdf(pdf_file)
    article.pdf_path = new_relative_path
    db.commit()

    new_file_path = _resolve_pdf_path(article.pdf_path)
    if old_file_path and new_file_path and old_file_path != new_file_path:
        if os.path.exists(old_file_path):
            try:
                os.remove(old_file_path)
            except OSError:
                pass

    return RedirectResponse(url=f"/articles/{article.id}/edit", status_code=303)


@router.get("/{article_id}/pdf")
def download_pdf(
    article_id: int,
    current_user=Depends(get_optional_current_user),
    db: Session = Depends(get_db),
):
    article = db.execute(select(Article).where(Article.id == article_id)).scalar_one_or_none()
    if not article or not article.pdf_path:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="PDF not found")

    if article.status != ArticleStatus.PUBLISHED:
        if not current_user:
            raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="Access denied")
        role = current_user.role.value if current_user and current_user.role else None
        if article.created_by != current_user.id and role not in {"moderator", "admin"}:
            raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="Access denied")

    file_path = _resolve_pdf_path(article.pdf_path)
    if not file_path or not os.path.exists(file_path):
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="PDF not found")

    return FileResponse(
        file_path,
        filename=os.path.basename(file_path),
        media_type="application/pdf",
    )


@router.post("/{article_id}/ml-analyze")
def run_ml_analysis(
    request: Request,
    article_id: int,
    current_user=Depends(require_author),
    db: Session = Depends(get_db),
):
    article = db.execute(
        select(Article).where(Article.id == article_id, Article.created_by == current_user.id)
    ).scalar_one_or_none()
    if not article:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Article not found")

    if article.status not in EDITABLE_STATUSES:
        categories = _load_categories(db)
        ml_result = _get_latest_ml_result(db, article.id)
        ml_form_context = _build_ml_form_context(article, ml_result)
        moderation_comments = _load_moderation_comments(db, article.id)
        return templates.TemplateResponse(
            request=request,
            name="articles/form.html",
            context={
                "request": request,
                "current_user": current_user,
                "categories": categories,
                "has_categories": bool(categories),
                "article": article,
                "form_data": {},
                "editable": False,
                "error": "ML-аналіз доступний лише для статусів чернетка або потребує доопрацювання.",
                "ml_result": ml_result,
                "predicted_category_name": _get_predicted_category_name(db, ml_result),
                "moderation_comments": moderation_comments,
                **ml_form_context,
                **_build_pdf_context(article),
            },
        )

    analysis = analyze_abstract(article.abstract, db, exclude_article_id=article.id)
    ml_result = MLAnalysisResult(
        article_id=article.id,
        predicted_category_id=analysis.get("predicted_category_id"),
        suggested_tags=analysis.get("suggested_tags"),
        similar_articles=analysis.get("similar_articles"),
        model_version=analysis.get("model_version"),
        user_decision="pending",
    )
    db.add(ml_result)
    db.commit()

    return RedirectResponse(url=f"/articles/{article.id}/edit", status_code=303)


@router.post("/{article_id}/submit")
def submit_article(
    request: Request,
    article_id: int,
    category_id: str | None = Form(default=None),
    tags_text: str = Form(default=""),
    current_user=Depends(require_author),
    db: Session = Depends(get_db),
):
    article = db.execute(
        select(Article).where(Article.id == article_id, Article.created_by == current_user.id)
    ).scalar_one_or_none()
    if not article:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Article not found")

    if article.status not in EDITABLE_STATUSES:
        categories = _load_categories(db)
        ml_result = _get_latest_ml_result(db, article.id)
        ml_form_context = _build_ml_form_context(article, ml_result)
        moderation_comments = _load_moderation_comments(db, article.id)
        return templates.TemplateResponse(
            request=request,
            name="articles/form.html",
            context={
                "request": request,
                "current_user": current_user,
                "categories": categories,
                "has_categories": bool(categories),
                "article": article,
                "form_data": {},
                "editable": False,
                "error": "Подання можливе лише для статусів чернетка або потребує доопрацювання.",
                "ml_result": ml_result,
                "predicted_category_name": _get_predicted_category_name(db, ml_result),
                "moderation_comments": moderation_comments,
                **ml_form_context,
                **_build_pdf_context(article),
            },
        )

    latest_result = _get_latest_ml_result(db, article.id)
    if not latest_result:
        categories = _load_categories(db)
        moderation_comments = _load_moderation_comments(db, article.id)
        return templates.TemplateResponse(
            request=request,
            name="articles/form.html",
            context={
                "request": request,
                "current_user": current_user,
                "categories": categories,
                "has_categories": bool(categories),
                "article": article,
                "form_data": {},
                "editable": True,
                "error": "Перед поданням потрібно виконати ML-аналіз анотації та переглянути рекомендації.",
                "ml_result": None,
                "predicted_category_name": None,
                "ml_form_category_id": _parse_category_id(category_id),
                "ml_form_tags": tags_text,
                "confirmed_tags": [tag.name for tag in article.tags] if article.tags else [],
                "moderation_comments": moderation_comments,
                **_build_pdf_context(article),
            },
        )

    selected_category_id = _parse_category_id(category_id)
    normalized_tags = _normalize_tags(tags_text)

    article.category_id = selected_category_id

    db.execute(delete(ArticleTag).where(ArticleTag.article_id == article.id))
    for tag_name in normalized_tags:
        existing_tag = db.execute(select(Tag).where(Tag.name == tag_name)).scalar_one_or_none()
        if not existing_tag:
            existing_tag = Tag(name=tag_name)
            db.add(existing_tag)
            db.flush()

        db.add(ArticleTag(article_id=article.id, tag_id=existing_tag.id))

    suggested_normalized = _normalize_tag_list(latest_result.suggested_tags)
    if selected_category_id == latest_result.predicted_category_id and sorted(
        suggested_normalized
    ) == sorted(normalized_tags):
        latest_result.user_decision = "accepted"
    else:
        latest_result.user_decision = "corrected"

    missing_fields = []
    if not article.title:
        missing_fields.append("назва")
    if not article.authors_text:
        missing_fields.append("автори")
    if not article.abstract:
        missing_fields.append("анотація")
    if not article.category_id:
        missing_fields.append("категорія")

    if not normalized_tags:
        missing_fields.append("ключові слова")

    if not latest_result:
        missing_fields.append("ML-аналіз")

    if missing_fields:
        categories = _load_categories(db)
        moderation_comments = _load_moderation_comments(db, article.id)
        message = "Для подання потрібно заповнити: " + ", ".join(missing_fields) + "."
        db.commit()
        return templates.TemplateResponse(
            request=request,
            name="articles/form.html",
            context={
                "request": request,
                "current_user": current_user,
                "categories": categories,
                "has_categories": bool(categories),
                "article": article,
                "form_data": {},
                "editable": True,
                "error": message,
                "ml_result": latest_result,
                "predicted_category_name": _get_predicted_category_name(db, latest_result),
                "ml_form_category_id": selected_category_id,
                "ml_form_tags": ", ".join(normalized_tags),
                "confirmed_tags": normalized_tags,
                "moderation_comments": moderation_comments,
                **_build_pdf_context(article),
            },
        )

    previous_status = article.status
    article.status = ArticleStatus.UNDER_REVIEW
    db.add(
        ArticleStatusHistory(
            article_id=article.id,
            old_status=previous_status,
            new_status=ArticleStatus.UNDER_REVIEW,
            changed_by=current_user.id,
            comment="Автор подав публікацію на модерацію",
        )
    )
    db.commit()

    return RedirectResponse(url="/articles/my", status_code=303)


@router.post("/{article_id}/withdraw")
def withdraw_article(
    request: Request,
    article_id: int,
    current_user=Depends(require_author),
    db: Session = Depends(get_db),
):
    article = db.execute(
        select(Article).where(Article.id == article_id, Article.created_by == current_user.id)
    ).scalar_one_or_none()
    if not article:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Article not found")

    if article.status != ArticleStatus.UNDER_REVIEW:
        return RedirectResponse(url=f"/articles/{article.id}/edit", status_code=303)

    article.status = ArticleStatus.DRAFT
    db.add(
        ArticleStatusHistory(
            article_id=article.id,
            old_status=ArticleStatus.UNDER_REVIEW,
            new_status=ArticleStatus.DRAFT,
            changed_by=current_user.id,
            comment="Автор відкликав публікацію з модерації",
        )
    )
    db.commit()

    return RedirectResponse(url=f"/articles/{article.id}/edit", status_code=303)


@router.post("/{article_id}/delete")
def delete_draft(
    request: Request,
    article_id: int,
    current_user=Depends(require_author),
    db: Session = Depends(get_db),
):
    article = db.execute(
        select(Article).where(Article.id == article_id, Article.created_by == current_user.id)
    ).scalar_one_or_none()
    if not article:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Article not found")

    if article.status != ArticleStatus.DRAFT:
        categories = _load_categories(db)
        ml_result = _get_latest_ml_result(db, article.id)
        ml_form_context = _build_ml_form_context(article, ml_result)
        moderation_comments = _load_moderation_comments(db, article.id)
        return templates.TemplateResponse(
            request=request,
            name="articles/form.html",
            context={
                "request": request,
                "current_user": current_user,
                "categories": categories,
                "has_categories": bool(categories),
                "article": article,
                "form_data": {},
                "editable": article.status in EDITABLE_STATUSES,
                "error": "Видаляти можна лише чернетки.",
                "ml_result": ml_result,
                "predicted_category_name": _get_predicted_category_name(db, ml_result),
                "moderation_comments": moderation_comments,
                **ml_form_context,
                **_build_pdf_context(article),
            },
            status_code=status.HTTP_403_FORBIDDEN,
        )

    file_path = _resolve_pdf_path(article.pdf_path)
    if file_path and os.path.exists(file_path):
        try:
            os.remove(file_path)
        except OSError:
            pass

    db.execute(delete(ArticleTag).where(ArticleTag.article_id == article.id))
    db.execute(delete(MLAnalysisResult).where(MLAnalysisResult.article_id == article.id))
    db.execute(delete(ModerationComment).where(ModerationComment.article_id == article.id))
    db.execute(delete(ArticleStatusHistory).where(ArticleStatusHistory.article_id == article.id))
    db.delete(article)
    db.commit()

    return RedirectResponse(url="/articles/my", status_code=303)


@router.post("/{article_id}/ml-confirm")
def confirm_ml_recommendations(
    request: Request,
    article_id: int,
    category_id: str | None = Form(default=None),
    tags_text: str = Form(default=""),
    current_user=Depends(require_author),
    db: Session = Depends(get_db),
):
    article = db.execute(
        select(Article).where(Article.id == article_id, Article.created_by == current_user.id)
    ).scalar_one_or_none()
    if not article:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Article not found")

    if article.status not in EDITABLE_STATUSES:
        categories = _load_categories(db)
        ml_result = _get_latest_ml_result(db, article.id)
        ml_form_context = _build_ml_form_context(article, ml_result)
        moderation_comments = _load_moderation_comments(db, article.id)
        return templates.TemplateResponse(
            request=request,
            name="articles/form.html",
            context={
                "request": request,
                "current_user": current_user,
                "categories": categories,
                "has_categories": bool(categories),
                "article": article,
                "form_data": {},
                "editable": False,
                "error": "Підтвердження доступне лише для статусів чернетка або потребує доопрацювання.",
                "ml_result": ml_result,
                "predicted_category_name": _get_predicted_category_name(db, ml_result),
                "moderation_comments": moderation_comments,
                **ml_form_context,
                **_build_pdf_context(article),
            },
        )

    latest_result = _get_latest_ml_result(db, article.id)
    if not latest_result:
        categories = _load_categories(db)
        moderation_comments = _load_moderation_comments(db, article.id)
        return templates.TemplateResponse(
            request=request,
            name="articles/form.html",
            context={
                "request": request,
                "current_user": current_user,
                "categories": categories,
                "has_categories": bool(categories),
                "article": article,
                "form_data": {},
                "editable": True,
                "error": "Немає результатів ML-аналізу для підтвердження.",
                "ml_result": None,
                "predicted_category_name": None,
                "ml_form_category_id": _parse_category_id(category_id),
                "ml_form_tags": tags_text,
                "confirmed_tags": [tag.name for tag in article.tags] if article.tags else [],
                "moderation_comments": moderation_comments,
                **_build_pdf_context(article),
            },
        )

    selected_category_id = _parse_category_id(category_id)
    normalized_tags = _normalize_tags(tags_text)

    article.category_id = selected_category_id

    db.execute(delete(ArticleTag).where(ArticleTag.article_id == article.id))
    for tag_name in normalized_tags:
        existing_tag = db.execute(select(Tag).where(Tag.name == tag_name)).scalar_one_or_none()
        if not existing_tag:
            existing_tag = Tag(name=tag_name)
            db.add(existing_tag)
            db.flush()

        db.add(ArticleTag(article_id=article.id, tag_id=existing_tag.id))

    suggested_normalized = _normalize_tag_list(latest_result.suggested_tags)
    if selected_category_id == latest_result.predicted_category_id and sorted(
        suggested_normalized
    ) == sorted(normalized_tags):
        latest_result.user_decision = "accepted"
    else:
        latest_result.user_decision = "corrected"

    db.commit()

    return RedirectResponse(url=f"/articles/{article.id}/edit", status_code=303)
