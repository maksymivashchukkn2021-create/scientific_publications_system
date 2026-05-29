from fastapi import Depends, FastAPI, Request
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates

from app.auth.dependencies import get_optional_current_user
from app.auth.router import router as auth_router
from app.admin.router import router as admin_router
from app.articles.router import router as articles_router
from app.moderation.router import router as moderation_router
from app.search.router import router as search_router

app = FastAPI(title="Scientific Publications System")

app.mount("/static", StaticFiles(directory="app/static"), name="static")

templates = Jinja2Templates(directory="app/templates")

app.include_router(auth_router)
app.include_router(admin_router)
app.include_router(articles_router)
app.include_router(moderation_router)
app.include_router(search_router)


@app.get("/", response_class=HTMLResponse)
def read_root(
    request: Request,
    current_user=Depends(get_optional_current_user),
) -> HTMLResponse:
    return templates.TemplateResponse(
        request=request,
        name="base.html",
        context={"request": request, "current_user": current_user},
    )
