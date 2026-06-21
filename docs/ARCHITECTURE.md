# HailMary Architecture

## Repository layout

```text
.
├── backend/                 # FastAPI routes, services, SQLAlchemy models, runtime data
├── frontend/                # Flutter application for Android, iOS, desktop, and web
├── mltb-main/
│   ├── mltb_modules/        # ML modules used by the backend orchestrator
│   └── *.py                 # Standalone research and prototype scripts
├── docs/                    # Architecture and presentation assets
├── docker-compose.yml       # Local PostgreSQL service
└── README.md                # Project overview and setup guide
```

## Runtime boundaries

- The Flutter client collects patient-entered symptoms, uploads files, records camera signal samples, and renders monitoring views.
- FastAPI validates requests and delegates work to service modules.
- The monitoring service coordinates persistence, trend generation, adherence calculations, alerts, and TPS snapshots.
- The ML orchestrator isolates chest X-ray, PDF, and composite-score modules from HTTP concerns.
- SQLAlchemy stores structured patient monitoring records in PostgreSQL.
- Uploaded files and generated visualizations are local runtime artifacts and are intentionally excluded from version control.

## Production hardening priorities

1. Add identity, role-based access control, and per-patient authorization.
2. Move file objects to encrypted object storage and add malware/type validation.
3. Introduce migrations with Alembic and remove prototype schema compatibility code.
4. Add asynchronous jobs for model inference and report parsing.
5. Add model/version registries, calibration studies, and dataset provenance.
6. Add observability, audit events, rate limiting, and retention policies.

