# Bachelor Thesis Project Context

This project is a bachelor thesis implementation: an information system for managing scientific publications with ML assistance.

The system must be implemented strictly according to the thesis design decisions. Do not redesign the architecture unless explicitly requested.

## Project goal

The system is intended to manage scientific publications through a controlled publication workflow. It supports authors, moderators, administrators, and public readers. The ML component assists users by analyzing article abstracts and generating recommendations, but it never makes final decisions automatically.

## Architecture

Use the following architecture:

- Modular monolith
- FastAPI web application
- Server-rendered HTML pages
- PostgreSQL database
- SQLAlchemy ORM
- Alembic migrations
- Jinja2 templates
- Bootstrap 5 UI
- scikit-learn ML module

The system must be implemented as one FastAPI application with logical modules. Do not split it into microservices.

## Technology stack

Use the following stack:

- Python 3.11+
- FastAPI
- Uvicorn
- PostgreSQL
- SQLAlchemy synchronous ORM
- Alembic
- psycopg2-binary
- Jinja2
- Bootstrap 5
- python-multipart
- python-dotenv
- passlib[bcrypt]
- python-jose
- scikit-learn
- pandas
- numpy
- joblib
- matplotlib

## Prohibited technologies and approaches

Do not use:

- React
- Vue
- Angular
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

SQLite may only be used for temporary local experiments if explicitly requested. The main database must be PostgreSQL.

## Database access

Use synchronous SQLAlchemy only.

Rules:

- Use synchronous SQLAlchemy sessions.
- Do not use AsyncSession.
- Do not use asyncpg.
- Use psycopg2-binary as the PostgreSQL driver.
- Use Alembic for schema migrations.
- Keep database logic simple and understandable.

## Authentication

Use JWT authentication stored in HTTP-only cookies.

Rules:

- Use passlib[bcrypt] for password hashing.
- Use python-jose for JWT creation and verification.
- Store JWT only in HTTP-only cookies.
- Do not store tokens in localStorage.
- Do not use OAuth.
- Do not use server-side session storage.
- Implement role-based access control for author, moderator, and admin.

## Main modules

The application must contain the following logical modules:

- auth
- articles
- moderation
- search
- admin
- ml

Module responsibilities:

- auth: registration, login, logout, password hashing, JWT cookies, current user detection, role checks.
- articles: article creation, editing, PDF upload, ML analysis request, recommendation confirmation/correction, submission for moderation, author status tracking.
- moderation: moderation queue, publication card review, ML recommendation review, moderator decision, comments to author.
- search: public catalog, publication search, publication detail page, PDF download.
- admin: category management, user management, ML model metrics view.
- ml: offline model training, artifact loading, inference, category prediction, keyword recommendation, similar publication search.

## User roles

The system supports these roles:

- public reader / guest
- author
- moderator
- admin

Role behavior:

- Public reader / guest can browse the catalog, search published publications, open a publication page, and download PDF files.
- Author can create and edit own publications, upload PDF files, run ML analysis, confirm or correct ML recommendations, submit publications for moderation, and view status and moderator comments.
- Moderator can view the moderation queue, open submitted publication cards, view metadata, abstract, PDF link, ML recommendations, author decisions, leave comments, and make publication decisions.
- Admin can manage users, manage categories, and view ML model metrics.

## Publication statuses

Use exactly these publication statuses:

- draft
- under_review
- needs_revision
- rejected
- published

Status rules:

- New publications are created with status draft.
- Author can submit draft or needs_revision publication to moderation.
- Submission changes status to under_review.
- Moderator can change under_review to published, needs_revision, or rejected.
- needs_revision allows the author to edit and resubmit the publication.
- published is a final successful status.
- rejected is a final status for the current publication record.
- ML component must not change publication status.
- Every status change must be recorded in article_status_history.

## Database tables

Implement the following tables:

- users
- categories
- articles
- tags
- article_tags
- ml_analysis_results
- moderation_comments
- article_status_history

## Required fields

### users

Fields:

- id
- email
- password_hash
- role
- created_at

Rules:

- email must be unique.
- role must support author, moderator, admin.

### categories

Fields:

- id
- name
- description

Rules:

- name must be unique.

### articles

Fields:

- id
- title
- authors_text
- abstract
- status
- category_id
- created_by
- pdf_path
- created_at
- updated_at

Rules:

- category_id references categories.
- created_by references users.
- pdf_path stores the path to the uploaded PDF file.
- PDF is stored as a file and must not be parsed.

### tags

Fields:

- id
- name

Rules:

- name must be unique.

### article_tags

Fields:

- article_id
- tag_id

Rules:

- article_id references articles.
- tag_id references tags.
- Use a composite primary key: article_id + tag_id.
- This table stores final confirmed article keywords.

### ml_analysis_results

Fields:

- id
- article_id
- predicted_category_id
- suggested_tags
- similar_articles
- model_version
- user_decision
- created_at

Rules:

- article_id references articles.
- predicted_category_id references categories.
- suggested_tags must be JSONB.
- similar_articles must be JSONB.
- suggested_tags stores ML-recommended keywords, not final confirmed tags.
- similar_articles stores recommended similar publications and similarity scores.
- user_decision stores the author decision about recommendations.
- ML results must be stored here, not directly in articles.

### moderation_comments

Fields:

- id
- article_id
- moderator_id
- comment
- decision
- created_at

Rules:

- article_id references articles.
- moderator_id references users.
- This table stores moderator comments and decisions for the author.

### article_status_history

Fields:

- id
- article_id
- old_status
- new_status
- changed_by
- comment
- created_at

Rules:

- article_id references articles.
- changed_by references users.
- Every status transition must be recorded here.

## ML component

The ML component must work only with article abstract text.

Rules:

- Do not parse PDF files.
- Use TF-IDF vectorization.
- Train the model offline using a script.
- Load saved artifacts during application runtime.
- Do not train the model during normal web requests.
- Do not use neural networks.
- Do not use external AI APIs.
- Do not add automatic translation.
- Do not add multilingual embeddings.
- Do not add language detection unless explicitly requested.

ML functions:

1. Category classification

- Input: article abstract.
- Output: predicted category.
- Store result as predicted_category_id in ml_analysis_results.

2. Keyword recommendation

- Input: article abstract.
- Output: recommended keywords.
- Store result as suggested_tags JSONB in ml_analysis_results.
- Final confirmed keywords must be stored separately through tags and article_tags.

3. Similar publication search

- Input: article abstract.
- Output: list of thematically similar published articles.
- Use cosine similarity over TF-IDF vectors.
- Store result as similar_articles JSONB in ml_analysis_results.
- This is not plagiarism detection.

Human-in-the-loop rules:

- ML only provides recommendations.
- Author confirms or corrects recommendations.
- Moderator sees ML recommendations and author decision.
- Moderator makes the final publication decision.
- ML must not automatically change article metadata without explicit user action.
- ML must not change publication status.

## ML artifacts

Use local artifacts saved by the training script.

Expected artifacts:

- category_classifier.joblib
- keyword_vectorizer.joblib
- label_encoder.joblib
- metrics.json
- confusion_matrix.png

Artifacts should be stored in a clear local directory, for example:

- app/ml/artifacts/
- app/ml/metrics/

## Dataset

Use an arXiv abstracts dataset for ML training.

Preferred local file path:

- data/arxiv_dataset.csv

Required columns:

- title
- abstract
- category

Dataset rules:

- The dataset contains English-language scientific abstracts.
- ML recommendations are expected to work correctly mainly for English abstracts.
- If the dataset is too large, use a manageable sample.
- The implementation must still run if only a small training dataset is available.
- Do not download the dataset automatically from the web inside the application.
- The dataset must be treated as a local CSV file.

UI hint:

Add a short hint near the abstract field:

"ML-рекомендації найкраще працюють для англомовних анотацій."

## PDF handling

Rules:

- PDF files are uploaded by the author.
- PDF files are stored locally in uploads/pdf/.
- Store only the file path in the database.
- Do not parse PDF files.
- Do not extract text from PDF files.
- Public readers can download PDF files only for published publications.
- Moderators can access PDF files for submitted publications.

## Public catalog and search

Rules:

- Public catalog must show only articles with status published.
- Public search must search only published articles.
- Search should support title, abstract, category, and tags where practical.
- Draft, under_review, needs_revision, and rejected publications must not appear in the public catalog.

## UI

Use Jinja2 templates and Bootstrap 5.

Rules:

- Use server-rendered HTML pages.
- Use Ukrainian labels in the web interface where practical.
- Keep UI simple and readable.
- Do not create SPA frontend.
- Do not add React, Vue, or Angular.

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

## Implementation priorities

Implement the project in this order:

1. Base FastAPI project structure.
2. Configuration, database connection, and environment variables.
3. SQLAlchemy models.
4. Alembic migrations.
5. Authentication and role-based access.
6. Article creation and editing.
7. PDF upload.
8. ML training and inference.
9. Saving ML results in ml_analysis_results.
10. Author confirmation or correction of ML recommendations.
11. Submission for moderation.
12. Moderation queue and moderator decisions.
13. Public catalog and search.
14. Admin category/user management and ML metrics page.
15. Basic testing and final cleanup.

## Coding style

Rules:

- Keep code simple.
- Prefer understandable service functions over overengineered abstractions.
- Do not introduce unnecessary layers.
- Do not add unrelated features.
- Do not change the planned architecture.
- Do not rename core modules, tables, or statuses without explicit request.
- After each implementation step, explain which files were created or modified.
- If an instruction conflicts with the thesis context, follow the thesis context.