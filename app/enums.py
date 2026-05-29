from enum import Enum


class UserRole(str, Enum):
    AUTHOR = "author"
    MODERATOR = "moderator"
    ADMIN = "admin"


class ArticleStatus(str, Enum):
    DRAFT = "draft"
    UNDER_REVIEW = "under_review"
    NEEDS_REVISION = "needs_revision"
    REJECTED = "rejected"
    PUBLISHED = "published"
