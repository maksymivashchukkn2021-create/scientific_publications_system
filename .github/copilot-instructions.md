# Copilot Instructions

This is a bachelor thesis project: an information system for managing scientific publications with ML assistance.

Follow the thesis design decisions strictly. Do not redesign the architecture unless explicitly requested.

## Architecture

Use:
- Python 3.11+
- FastAPI
- PostgreSQL
- synchronous SQLAlchemy ORM
- Alembic
- Jinja2 templates
- Bootstrap 5
- scikit-learn
- pandas
- numpy
- joblib
- matplotlib

The system is a modular monolith. Implement one FastAPI application with logical modules.

## Prohibited

Do not use:
- React, Vue, Angular
- SPA architecture
- microservices
- Redis
- Celery
- Kubernetes
- Docker as a required component
- PDF parsing
- external AI APIs
- neural networks
- plagiarism detection
- full peer review workflow
- async SQLAlchemy
- asyncpg
- SQLModel
- Flask
- Django
- OAuth
- localStorage token storage
- server-side session storage
- SQLite as the main database

## Database

Use PostgreSQL with synchronous SQLAlchemy and psycopg2-binary.

Use Alembic migrations.

Required tables:
- users
- categories
- articles
- tags
- article_tags
- ml_analysis_results
- moderation_comments
- article_status_history

## Authentication

Use JWT stored in HTTP-only cookies.

Use:
- passlib[bcrypt] for password hashing
- python-jose for JWT

Implement role-based access control.

Roles:
- author
- moderator
- admin
- public reader / guest

## Modules

Required modules:
- auth
- articles
- moderation
- search
- admin
- ml

## Publication statuses

Use exactly:
- draft
- under_review
- needs_revision
- rejected
- published

Rules:
- new article status is draft
- author submits draft or needs_revision to under_review
- moderator changes under_review to published, needs_revision, or rejected
- published and rejected are final for the current record
- every status change must be written to article_status_history
- ML must never change publication status

## ML component

ML works only with article abstract text.

Use:
- TF-IDF
- offline training script
- local saved artifacts
- runtime inference from saved artifacts

Do not parse PDF files.

ML outputs:
- predicted_category_id
- suggested_tags JSONB
- similar_articles JSONB

Store ML results in ml_analysis_results.

ML is human-in-the-loop:
- author confirms or corrects recommendations
- moderator sees recommendations
- moderator makes final publication decision

## Dataset

Use local CSV file:

- data/arxiv_dataset.csv

Required columns:
- title
- abstract
- category

Dataset contains English scientific abstracts. ML recommendations are expected to work mainly for English abstracts.

Do not download datasets automatically inside the application.

## UI

Use Jinja2 and Bootstrap 5.

Use Ukrainian labels where practical.

Add hint near abstract field:
"ML-рекомендації найкраще працюють для англомовних анотацій."

## UI quality

Use Bootstrap 5 components properly. Do not create plain unstyled HTML.

Pages should look clean and professional enough for a bachelor thesis demo.

Use:
- responsive navbar
- Bootstrap cards
- tables
- forms
- badges for statuses
- alerts for success/error messages
- consistent spacing and page titles

Keep the design simple, academic, and readable. Do not add complex frontend frameworks or animations.

## Implementation style

Keep code simple and understandable.

Do not overengineer.

Do not add features not described in the thesis context.

After each implementation step, explain which files were created or modified.

If unsure, ask before changing architecture.