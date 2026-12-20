# SmartAttendanceAI

**AI-assisted employee attendance and workforce-management prototype.**

SmartAttendanceAI is a local-first prototype exploring face-based employee verification, anti-spoofing (PAD), active liveness challenges, person tracking, gate-crossing logic, attendance rules, and an administrative API/dashboard.

> **Project status: research / prototype. Not production-ready.**
> Recognition thresholds and PAD/liveness behavior are provisional. The system has not been independently validated for demographic performance, spoof resistance, operational reliability, or legal compliance. Do not use its output as the sole basis for payroll, discipline, or employment decisions.

## Current capabilities

- Employee and attendance data models using SQLAlchemy and SQLite.
- FastAPI application and administrative/authentication components.
- Encrypted face-template storage design using Fernet with Windows DPAPI-protected key material.
- YuNet face detection and SFace feature matching (model files are not included).
- MiniFASNetV2 PAD integration and MediaPipe-based active liveness challenge (model/task files are not included).
- Person detection adapter, tracking, gate-crossing logic, and upper-body-circle association experiments.
- Unit tests for attendance rules, authentication, scheduling/finalization, tracking, association, and gate logic.

## Important limitations

- Camera-based attendance is experimental. Do not enable automatic attendance acceptance in a real workplace.
- A passing unit test is not evidence of real-world recognition accuracy or spoof resistance.
- The camera tests and diagnostic scripts are development tools, not production monitoring services.
- Biometric data is sensitive. Obtain informed consent, define retention/deletion policies, restrict access, and complete a jurisdiction-specific legal/privacy review before any real deployment.
- The included source archive intentionally excludes local databases, biometric templates, encryption keys, recordings, and model weights.
- The `config/` directory was not present in the supplied archive. Review and add sanitized example configuration before relying on gate-camera features.

## Interface

The local dashboard and sign-in screen use a light, responsive Arabic-first interface with RTL layout, a sidebar navigation, status-colored attendance indicators, and inline SVG icons. The UI refresh changes presentation only; existing API routes, role checks, attendance calculations, and face-verification logic remain unchanged.

## Requirements

- Windows is required for the current DPAPI key-protection implementation.
- Python 3.11 is the recommended development runtime for this codebase.
- Install dependencies:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Some model files are intentionally not included. Review `src/download_models.py` and the original model publishers' terms before downloading or redistributing any weights. Do not assume that source-code licensing also licenses model weights.

## Run

The FastAPI entry point in this source snapshot is `src.api:app`:

```powershell
.\.venv\Scripts\python.exe -m uvicorn src.api:app --host 127.0.0.1 --port 8000
```

Then open `http://127.0.0.1:8000/` (and the dashboard route provided by the app).

The application creates its local SQLite database under `data/` on first initialization. Keep that directory out of version control.

## Tests

```powershell
.\.venv\Scripts\python.exe -m pytest -q
```

Camera and model-dependent tests require the relevant model assets and a supported camera.

## Security and publication policy

Never commit:
- `data/` or any SQLite database;
- `secrets/`, DPAPI files, API tokens, passwords, or `.env` files;
- face images, embeddings, biometric templates, or employee records;
- camera captures, video recordings, or attendance exports;
- downloaded model weights unless their licenses and redistribution terms have been checked.

Use synthetic test data only.

## License

No open-source license is included in this repository at this stage. All rights are reserved by the copyright holder unless a separate license is added. Do not assume permission to reuse, modify, or redistribute this project.

## Database and HR data model

SmartAttendanceAI uses a local SQLite database at `data/attendance.db` by default. The schema is initialized automatically when the API starts, or explicitly with:

```powershell
python -m src.database_tools init
```

The schema keeps the existing attendance/authentication tables and adds related tables for:

- Companies, branches, departments, employee HR profiles, and attendance devices.
- Leave types, annual balances, leave requests, public/company holidays, overtime requests, and attendance corrections.
- Payroll periods, salary components, effective-dated employee salaries, payroll records, and payroll line items.
- Applied schema revision tracking.

The first schema expansion is additive: missing tables are created, and existing tables/rows are not dropped. Existing columns are not silently altered; future column changes require an explicit migration revision. Do not treat `create_all` as a replacement for a migration when changing existing columns.

### Database operations

For an existing installation with a database file, back it up **before** applying the additive schema update. For a brand-new installation, skip the backup command until the database has been created.

```powershell
# Existing database only: create a consistent online backup first
python -m src.database_tools backup

# Create missing tables and register the schema revision
python -m src.database_tools init

# Check SQLite integrity and foreign-key consistency
python -m src.database_tools status

# Optional: create synthetic organization/HR reference data for a demo
python -m src.seed_demo_data
```

The demo seed is optional and idempotent. It creates a synthetic demo organization, branch, department, employee (`DEMO-001`), leave types, and salary component definitions. It does not create an administrator, salary amount, face template, or real person's data.

### Important limits and privacy

- Payroll tables are a persistence schema only. Payroll calculation, approval workflows, payslips, tax/social-insurance rules, and local legal compliance are not implemented by adding tables alone.
- Leave, overtime, and correction tables define storage structures; their end-user workflows and API permissions still require implementation and tests.
- Face templates remain encrypted and separate from ordinary HR information. Raw face images, DPAPI keys, live database files, backups, employee contact details, and payroll records must never be committed to GitHub.
- SQLite is suitable for the current single-site/local-first stage. A multi-site deployment with concurrent writes and central reporting should be designed and tested before migrating to PostgreSQL.
- The database backup command is for local operations. Keep backups encrypted and access-controlled; test restoration procedures before relying on them for disaster recovery.
