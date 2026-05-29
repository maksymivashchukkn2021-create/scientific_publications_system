from fastapi import APIRouter, Depends, Form, Request
from fastapi.responses import HTMLResponse, RedirectResponse
from fastapi.templating import Jinja2Templates
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.auth.service import TOKEN_COOKIE_NAME, create_access_token, hash_password, verify_password
from app.database import get_db
from app.enums import UserRole
from app.models import User

router = APIRouter(prefix="/auth", tags=["auth"])
templates = Jinja2Templates(directory="app/templates")


@router.get("/register", response_class=HTMLResponse)
def register_form(request: Request) -> HTMLResponse:
    return templates.TemplateResponse(
        request=request,
        name="auth/register.html",
        context={"request": request, "current_user": None},
    )


@router.post("/register", response_class=HTMLResponse)
def register(
    request: Request,
    email: str = Form(...),
    password: str = Form(...),
    password_confirm: str = Form(...),
    db: Session = Depends(get_db),
) -> HTMLResponse:
    normalized_email = email.strip().lower()

    if password != password_confirm:
        return templates.TemplateResponse(
            request=request,
            name="auth/register.html",
            context={
                "request": request,
                "current_user": None,
                "error": "Паролі не збігаються.",
                "email": normalized_email,
            },
        )

    existing = db.execute(select(User).where(User.email == normalized_email)).scalar_one_or_none()
    if existing:
        return templates.TemplateResponse(
            request=request,
            name="auth/register.html",
            context={
                "request": request,
                "current_user": None,
                "error": "Користувач з такою електронною адресою вже існує.",
                "email": normalized_email,
            },
        )

    user = User(
        email=normalized_email,
        password_hash=hash_password(password),
        role=UserRole.AUTHOR,
    )
    db.add(user)
    db.commit()

    return templates.TemplateResponse(
        request=request,
        name="auth/login.html",
        context={
            "request": request,
            "current_user": None,
            "success": "Реєстрація успішна. Увійдіть у систему.",
            "email": normalized_email,
        },
    )


@router.get("/login", response_class=HTMLResponse)
def login_form(request: Request) -> HTMLResponse:
    return templates.TemplateResponse(
        request=request,
        name="auth/login.html",
        context={"request": request, "current_user": None},
    )


@router.post("/login")
def login(
    request: Request,
    email: str = Form(...),
    password: str = Form(...),
    db: Session = Depends(get_db),
):
    normalized_email = email.strip().lower()
    user = db.execute(select(User).where(User.email == normalized_email)).scalar_one_or_none()

    if not user or not verify_password(password, user.password_hash):
        return templates.TemplateResponse(
            request=request,
            name="auth/login.html",
            context={
                "request": request,
                "current_user": None,
                "error": "Невірна електронна адреса або пароль.",
                "email": normalized_email,
            },
        )

    token = create_access_token(subject=str(user.id))
    response = RedirectResponse(url="/", status_code=303)
    response.set_cookie(
        key=TOKEN_COOKIE_NAME,
        value=token,
        httponly=True,
        samesite="lax",
    )
    return response


@router.get("/logout")
def logout() -> RedirectResponse:
    response = RedirectResponse(url="/", status_code=303)
    response.delete_cookie(TOKEN_COOKIE_NAME)
    return response
