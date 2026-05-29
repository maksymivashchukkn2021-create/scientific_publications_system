from sqlalchemy import DateTime, Enum, ForeignKey, Integer, String, Text
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import Mapped, mapped_column, relationship
from sqlalchemy.sql import func

from app.database import Base
from app.enums import ArticleStatus, UserRole


def _enum_values(enum_cls):
    return [member.value for member in enum_cls]


class User(Base):
    __tablename__ = "users"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    email: Mapped[str] = mapped_column(String(255), unique=True, nullable=False)
    password_hash: Mapped[str] = mapped_column(String(255), nullable=False)
    role: Mapped[UserRole] = mapped_column(
        Enum(UserRole, name="user_role", values_callable=_enum_values),
        nullable=False,
    )
    created_at: Mapped[DateTime] = mapped_column(DateTime(timezone=True), server_default=func.now())

    articles: Mapped[list["Article"]] = relationship(back_populates="author")
    moderation_comments: Mapped[list["ModerationComment"]] = relationship(back_populates="moderator")
    status_changes: Mapped[list["ArticleStatusHistory"]] = relationship(back_populates="changed_by_user")


class Category(Base):
    __tablename__ = "categories"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    name: Mapped[str] = mapped_column(String(255), unique=True, nullable=False)
    description: Mapped[str | None] = mapped_column(Text)

    articles: Mapped[list["Article"]] = relationship(back_populates="category")
    ml_results: Mapped[list["MLAnalysisResult"]] = relationship(back_populates="predicted_category")


class Article(Base):
    __tablename__ = "articles"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    title: Mapped[str] = mapped_column(String(500), nullable=False)
    authors_text: Mapped[str] = mapped_column(String(500), nullable=False)
    abstract: Mapped[str] = mapped_column(Text, nullable=False)
    status: Mapped[ArticleStatus] = mapped_column(
        Enum(ArticleStatus, name="article_status", values_callable=_enum_values),
        default=ArticleStatus.DRAFT,
        nullable=False,
    )
    category_id: Mapped[int | None] = mapped_column(ForeignKey("categories.id"))
    created_by: Mapped[int] = mapped_column(ForeignKey("users.id"), nullable=False)
    pdf_path: Mapped[str | None] = mapped_column(String(500))
    created_at: Mapped[DateTime] = mapped_column(DateTime(timezone=True), server_default=func.now())
    updated_at: Mapped[DateTime] = mapped_column(
        DateTime(timezone=True),
        server_default=func.now(),
        onupdate=func.now(),
    )

    category: Mapped[Category | None] = relationship(back_populates="articles")
    author: Mapped[User] = relationship(back_populates="articles")
    article_tags: Mapped[list["ArticleTag"]] = relationship(
        back_populates="article",
        overlaps="tags,articles",
    )
    tags: Mapped[list["Tag"]] = relationship(
        secondary="article_tags",
        back_populates="articles",
        overlaps="article_tags,tag,articles",
    )
    ml_results: Mapped[list["MLAnalysisResult"]] = relationship(back_populates="article")
    moderation_comments: Mapped[list["ModerationComment"]] = relationship(back_populates="article")
    status_history: Mapped[list["ArticleStatusHistory"]] = relationship(back_populates="article")


class Tag(Base):
    __tablename__ = "tags"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    name: Mapped[str] = mapped_column(String(255), unique=True, nullable=False)

    article_tags: Mapped[list["ArticleTag"]] = relationship(
        back_populates="tag",
        overlaps="articles,tags",
    )
    articles: Mapped[list[Article]] = relationship(
        secondary="article_tags",
        back_populates="tags",
        overlaps="article_tags,article,tags",
    )


class ArticleTag(Base):
    __tablename__ = "article_tags"

    article_id: Mapped[int] = mapped_column(ForeignKey("articles.id"), primary_key=True)
    tag_id: Mapped[int] = mapped_column(ForeignKey("tags.id"), primary_key=True)

    article: Mapped[Article] = relationship(
        back_populates="article_tags",
        overlaps="articles,tags",
    )
    tag: Mapped[Tag] = relationship(
        back_populates="article_tags",
        overlaps="articles,tags",
    )


class MLAnalysisResult(Base):
    __tablename__ = "ml_analysis_results"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    article_id: Mapped[int] = mapped_column(ForeignKey("articles.id"), nullable=False)
    predicted_category_id: Mapped[int | None] = mapped_column(ForeignKey("categories.id"))
    suggested_tags: Mapped[list[str] | None] = mapped_column(JSONB)
    similar_articles: Mapped[list[dict[str, object]] | None] = mapped_column(JSONB)
    model_version: Mapped[str | None] = mapped_column(String(100))
    user_decision: Mapped[str | None] = mapped_column(String(100))
    created_at: Mapped[DateTime] = mapped_column(DateTime(timezone=True), server_default=func.now())

    article: Mapped[Article] = relationship(back_populates="ml_results")
    predicted_category: Mapped[Category | None] = relationship(back_populates="ml_results")


class ModerationComment(Base):
    __tablename__ = "moderation_comments"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    article_id: Mapped[int] = mapped_column(ForeignKey("articles.id"), nullable=False)
    moderator_id: Mapped[int] = mapped_column(ForeignKey("users.id"), nullable=False)
    comment: Mapped[str] = mapped_column(Text, nullable=False)
    decision: Mapped[str | None] = mapped_column(String(100))
    created_at: Mapped[DateTime] = mapped_column(DateTime(timezone=True), server_default=func.now())

    article: Mapped[Article] = relationship(back_populates="moderation_comments")
    moderator: Mapped[User] = relationship(back_populates="moderation_comments")


class ArticleStatusHistory(Base):
    __tablename__ = "article_status_history"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    article_id: Mapped[int] = mapped_column(ForeignKey("articles.id"), nullable=False)
    old_status: Mapped[ArticleStatus | None] = mapped_column(
        Enum(ArticleStatus, name="article_status", values_callable=_enum_values),
    )
    new_status: Mapped[ArticleStatus] = mapped_column(
        Enum(ArticleStatus, name="article_status", values_callable=_enum_values),
        nullable=False,
    )
    changed_by: Mapped[int | None] = mapped_column(ForeignKey("users.id"))
    comment: Mapped[str | None] = mapped_column(Text)
    created_at: Mapped[DateTime] = mapped_column(DateTime(timezone=True), server_default=func.now())

    article: Mapped[Article] = relationship(back_populates="status_history")
    changed_by_user: Mapped[User | None] = relationship(back_populates="status_changes")
