# SmartAttendanceAI

**AI-assisted employee attendance and workforce operations — a local-first engineering prototype.**

SmartAttendanceAI explores a practical attendance workflow that combines employee records, shift-aware attendance processing, an administrative dashboard, and experimental computer-vision components for face verification and gate-crossing analysis. The project is designed around local deployment first, with Arabic/RTL interface support and Yemen-oriented defaults such as `Asia/Aden` and `YER`.

[العربية — README بالعربية](README.ar.md)

> **Project stage: prototype / research engineering. Not production-ready.**
> Biometric recognition, presentation-attack detection (PAD), and liveness components have not been independently validated for accuracy, demographic performance, spoof resistance, or workplace reliability. Do not use automated outputs as the sole basis for payroll, discipline, hiring, or other employment decisions.

---

## 1. Product overview

Many workplaces need a reliable way to maintain employee records, apply work schedules consistently, review attendance events, and understand daily attendance status. SmartAttendanceAI is being developed as a local-first platform that brings these pieces together while researching camera-assisted identity verification.

The current codebase contains working authentication and administration components, employee and attendance APIs, shift-aware attendance rules, database maintenance utilities, and experimental face/person tracking modules.

It is an engineering prototype, not a finished HR/payroll suite or a validated biometric access-control product.

## 2. Features and implementation status

The status labels below distinguish implemented code from database structures and research components.

### Implemented in the current application

- **Arabic-first web interface:** responsive light-theme dashboard and sign-in page, right-to-left layout, status colors, and locally embedded SVG icons.
- **Authentication:** sign-in/sign-out, session handling, current-user endpoint, and failed-login throttling.
- **Employee records:** authenticated API operations to list, create, and update employee records.
- **Attendance visibility:** daily overview, attendance-day summaries, and attendance-event listing endpoints.
- **Shift-aware rules:** schedule/time-zone resolution, configured workdays, grace periods, late arrival, early departure, and worked-time calculations.
- **Administrative controls:** administrator account listing/creation, role and status changes, password reset, and audit-log retrieval.
- **Database operations:** additive schema initialization, SQLite integrity and foreign-key checks, and local database backup.

### Experimental AI and camera components

These components exist in the codebase but require model assets, camera-specific configuration, and broader real-world validation:

- YuNet face detection and SFace feature matching.
- Face-template enrollment and encrypted template storage.
- MiniFASNetV2 presentation-attack detection (PAD) integration.
- MediaPipe-based active liveness challenge experiments.
- Person detection/tracking, gate-crossing detection, and face/person association experiments.

Camera-based attendance must remain review-oriented until the complete pipeline has been validated in the intended environment. Unit tests do not establish real-world biometric accuracy or spoof resistance.

### Database structures available; workflows still to be built

The schema includes tables for:

- Companies, branches, departments, employee HR profiles, and attendance devices.
- Leave types, leave balances, leave requests, company holidays, overtime requests, and attendance corrections.
- Payroll periods, salary components, effective-dated employee salaries, payroll records, and itemized payroll entries.

**Important:** these tables are persistence structures, not complete product modules. Leave submission/approval workflows, payroll calculations, statutory deductions, payslips, payment processing, and their user interfaces/API permissions still require implementation and testing.

## 3. Technology

| Area | Technology |
|---|---|
| Application/API | Python 3.11, FastAPI |
| Data access | SQLAlchemy |
| Local database | SQLite |
| Authentication | Argon2-based password hashing and server-side sessions |
| Biometric template protection | Fernet encryption with Windows DPAPI-protected key material |
| Vision / inference | OpenCV, ONNX Runtime |
| Face / liveness components | YuNet, SFace, MediaPipe; MiniFASNetV2 integration |
| Tests | pytest |

Model weights and task files are not included in this repository. Review the source download instructions and each upstream model's license and redistribution terms before obtaining or using them.

## 4. Architecture at a glance

1. The local FastAPI application serves the dashboard and authenticated API.
2. Employee and schedule records are stored in a local SQLite database.
3. Attendance rules evaluate events against the employee's assigned schedule and its time zone.
4. Administrative actions are recorded in audit logs.
5. Camera/AI components are developed as separate verification and tracking stages; their outputs must be validated before they can be trusted for consequential attendance decisions.

The existing `employees` table remains the canonical employee identity. HR profile, leave, and payroll tables extend that data model without replacing the original attendance records.

## 5. Run locally (Windows)

### Requirements

- Windows 10/11 for the current DPAPI-based key-protection implementation.
- Python 3.11.
- Git.
- Camera and model assets only for camera-dependent experiments.

### Setup

```powershell
git clone https://github.com/LuminaXAI/SmartAttendanceAI.git
cd SmartAttendanceAI

py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### Initialize and inspect the database

For an existing local database, create a backup before initializing newly added tables:

```powershell
python -m src.database_tools backup
python -m src.database_tools init
python -m src.database_tools status
```

For a fresh installation, initialize first; do not run the backup command before a database exists.

Optional synthetic demo data:

```powershell
python -m src.seed_demo_data
```

The demo seed is designed to be repeatable and uses synthetic reference data. Review its contents before using it in a demonstration.

### Start the application

```powershell
python -m uvicorn src.api:app --host 127.0.0.1 --port 8000
```

Open [http://127.0.0.1:8000](http://127.0.0.1:8000).

### Run tests

```powershell
python -m pytest -q
```

Camera- and model-dependent checks require the relevant model files and supported hardware.

## 6. Database design and operations

The default database is `data/attendance.db`. The current schema contains 28 tables covering authentication, employees, schedules, attendance, audit records, workforce structure, leave, overtime, corrections, and payroll data structures.

The first workforce schema expansion is additive: it creates missing tables and does not drop existing tables or rows. It is not a general-purpose migration framework; changes to existing columns require explicit, versioned migrations.

Useful commands:

- `python -m src.database_tools init` — create missing tables and register the schema revision.
- `python -m src.database_tools status` — check SQLite integrity, table presence, and foreign-key consistency.
- `python -m src.database_tools backup` — create a local SQLite backup.
- `python -m src.seed_demo_data` — insert synthetic demo reference data.

Backups must be protected and kept outside source control. Test restoration before relying on backups for disaster recovery.

## 7. Security, privacy, and responsible use

Biometric and employee information is sensitive. Before any real deployment:

- Obtain appropriate, informed consent and complete a jurisdiction-specific legal/privacy review.
- Define retention, deletion, access-control, and incident-response policies.
- Restrict access to biometric templates, employee records, payroll data, and backups.
- Validate recognition and PAD independently in the target environment and across relevant user groups.
- Keep a human review path for uncertain or disputed attendance events.

Never commit:

- Local databases, SQLite files, database backups, or sidecar files.
- DPAPI key files, encryption keys, passwords, tokens, or environment secrets.
- Face images, embeddings, biometric templates, employee records, or payroll data.
- Camera captures, videos, or attendance exports.
- Model weights unless their licenses explicitly permit redistribution.

The repository's `.gitignore` excludes common local-data, secret, model, and output paths. Review every staged change before pushing.

## 8. Known gaps and development roadmap

The following work is required before positioning the project as a complete commercial workforce platform:

1. Add sanitized example configuration for cameras, gates, and deployment settings.
2. Complete service/API/UI workflows for company, branch, department, and extended employee HR management.
3. Implement and test leave balances, submissions, approvals, and policy rules.
4. Implement payroll calculation, approvals, payslips, statutory/local rules, and reconciliation only after requirements are defined.
5. Complete camera integration and end-to-end validation, including false-accept/false-reject and presentation-attack testing.
6. Add automated CI, dependency/security checks, structured operational logging, monitoring, and restore testing.
7. Define supported deployment topology, backup policy, data retention, and multi-branch synchronization before scaling beyond a local site.

## 9. Project ownership and license

Maintained under the **LuminaXAI** project identity.

**No open-source license is currently included.** All rights are reserved unless a separate license is added by the copyright holder. Do not assume permission to reuse, modify, or redistribute this repository or its model assets.

## 10. Project links

- Repository: https://github.com/LuminaXAI/SmartAttendanceAI
- Arabic documentation: [README.ar.md](README.ar.md)

