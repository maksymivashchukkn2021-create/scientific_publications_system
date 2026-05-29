from datetime import datetime

from fastapi import APIRouter, Depends, Form, HTTPException, Request, status
from fastapi.responses import HTMLResponse, RedirectResponse
from fastapi.templating import Jinja2Templates
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.auth.dependencies import require_moderator
from app.database import get_db
from app.enums import ArticleStatus
from app.models import (
    Article,
    ArticleStatusHistory,
    Category,
    MLAnalysisResult,
    ModerationComment,
    Tag,
)

router = APIRouter(prefix="/moderation", tags=["moderation"])
templates = Jinja2Templates(directory="app/templates")

STATUS_BADGES = {
    ArticleStatus.UNDER_REVIEW.value: "warning",
    ArticleStatus.PUBLISHED.value: "success",
    ArticleStatus.NEEDS_REVISION.value: "info",
    ArticleStatus.REJECTED.value: "danger",
}

STATUS_LABELS = {
    ArticleStatus.UNDER_REVIEW.value: "На модерації",
    ArticleStatus.PUBLISHED.value: "Опубліковано",
    ArticleStatus.NEEDS_REVISION.value: "Потребує доопрацювання",
    ArticleStatus.REJECTED.value: "Відхилено",
}

DECISION_MAP = {
    "publish": ArticleStatus.PUBLISHED,
    "needs_revision": ArticleStatus.NEEDS_REVISION,
    "reject": ArticleStatus.REJECTED,
}


def _load_latest_ml_result(db: Session, article_id: int) -> MLAnalysisResult | None:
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


@router.get("/queue", response_class=HTMLResponse)
def moderation_queue(
    request: Request,
    current_user=Depends(require_moderator),
    db: Session = Depends(get_db),
) -> HTMLResponse:
    result = db.execute(
        select(Article)
        .where(Article.status == ArticleStatus.UNDER_REVIEW)
        .order_by(Article.updated_at.desc())
    )
    articles = list(result.scalars().all())

    return templates.TemplateResponse(
        request=request,
        name="moderation/queue.html",
        context={
            "request": request,
            "current_user": current_user,
            "articles": articles,
            "status_badges": STATUS_BADGES,
            "status_labels": STATUS_LABELS,
        },
    )


@router.get("/articles/{article_id}", response_class=HTMLResponse)
def moderation_detail(
    request: Request,
    article_id: int,
    current_user=Depends(require_moderator),
    db: Session = Depends(get_db),
) -> HTMLResponse:
    article = db.execute(
        select(Article).where(
            Article.id == article_id,
            Article.status == ArticleStatus.UNDER_REVIEW,
        )
    ).scalar_one_or_none()
    if not article:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Article not found")

    ml_result = _load_latest_ml_result(db, article.id)
    predicted_category_name = _get_predicted_category_name(db, ml_result)

    comments = db.execute(
        select(ModerationComment)
        .where(ModerationComment.article_id == article.id)
        .order_by(ModerationComment.created_at.desc())
    ).scalars().all()

    return templates.TemplateResponse(
        request=request,
        name="moderation/detail.html",
        context={
            "request": request,
            "current_user": current_user,
            "article": article,
            "ml_result": ml_result,
            "predicted_category_name": predicted_category_name,
            "comments": comments,
            "status_badges": STATUS_BADGES,
            "status_labels": STATUS_LABELS,
            "error": None,
        },
    )


@router.post("/articles/{article_id}/decision")
def moderation_decision(
    request: Request,
    article_id: int,
    decision: str = Form(...),
    comment: str = Form(default=""),
    current_user=Depends(require_moderator),
    db: Session = Depends(get_db),
):
    article = db.execute(
        select(Article).where(
            Article.id == article_id,
            Article.status == ArticleStatus.UNDER_REVIEW,
        )
    ).scalar_one_or_none()
    if not article:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Article not found")

    decision = decision.strip()
    next_status = DECISION_MAP.get(decision)
    if not next_status:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Invalid decision")

    comment = comment.strip()
    if next_status in {ArticleStatus.NEEDS_REVISION, ArticleStatus.REJECTED} and not comment:
        ml_result = _load_latest_ml_result(db, article.id)
        predicted_category_name = _get_predicted_category_name(db, ml_result)
        comments = db.execute(
            select(ModerationComment)
            .where(ModerationComment.article_id == article.id)
            .order_by(ModerationComment.created_at.desc())
        ).scalars().all()
        return templates.TemplateResponse(
            request=request,
            name="moderation/detail.html",
            context={
                "request": request,
                "current_user": current_user,
                "article": article,
                "ml_result": ml_result,
                "predicted_category_name": predicted_category_name,
                "comments": comments,
                "status_badges": STATUS_BADGES,
                "status_labels": STATUS_LABELS,
                "error": "Для цього рішення потрібен коментар.",
            },
        )

    if next_status == ArticleStatus.PUBLISHED and not comment:
        comment = "Публікацію схвалено до опублікування."

    moderation_comment = ModerationComment(
        article_id=article.id,
        moderator_id=current_user.id,
        comment=comment or "",
        decision=decision,
    )
    db.add(moderation_comment)

    history_comment = comment or f"Модераторське рішення: {decision}"
    db.add(
        ArticleStatusHistory(
            article_id=article.id,
            old_status=article.status,
            new_status=next_status,
            changed_by=current_user.id,
            comment=history_comment,
        )
    )

    article.status = next_status
    db.commit()

    return RedirectResponse(url="/moderation/queue", status_code=303)
