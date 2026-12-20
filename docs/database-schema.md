# SmartAttendanceAI database map

SQLite is the current local-first database. The default file is `data/attendance.db`.

## Existing attendance and access-control tables

| Table | Purpose |
|---|---|
| `employees` | Core employee identity and active status. |
| `face_templates` | Encrypted face feature vectors; no raw face photos. |
| `attendance_events` | Entry/exit observations with confidence and review status. |
| `attendance_days` | Daily attendance result per employee/date. |
| `work_schedules`, `schedule_workdays`, `employee_schedules` | Shift definitions, workdays, and effective employee assignment. |
| `admin_users`, `auth_sessions` | Argon2id admin identities and hashed session tokens. |
| `admin_audit_logs`, `attendance_closure_logs` | Administrative and attendance-finalization audit trails. |

## Added workforce and operations tables

| Table | Purpose |
|---|---|
| `companies` | Organization / tenant master data; defaults are Yemen-friendly (`YER`, `Asia/Aden`). |
| `branches` | Company branches and their timezone/contact details. |
| `departments` | Department hierarchy and optional branch association. |
| `employee_profiles` | Optional HR extension linked one-to-one to the existing `employees` row. |
| `attendance_devices` | Camera/device inventory without storing passwords or network secrets. |
| `leave_types`, `leave_balances`, `leave_requests` | Leave policy definitions, annual balances, and request lifecycle. |
| `company_holidays` | Public, company, and branch holidays. |
| `overtime_requests` | Requested and approved overtime minutes. |
| `attendance_correction_requests` | Auditable requests to correct check-in/check-out events. |
| `payroll_periods` | Monthly/company payroll cycles. |
| `salary_components` | Earning and deduction definitions. |
| `employee_salaries` | Effective-dated base salary records. |
| `payroll_records`, `payroll_items` | Per-employee payroll totals and itemized earnings/deductions. |
| `schema_migrations` | Records the schema revision installed by the application. |

## Relationships and safety rules

- The original `employees` table remains the canonical employee identifier. `employee_profiles.employee_id` extends it without rewriting it.
- Branches, departments, leave, and payroll data are tied to companies or employees through foreign keys.
- Unique constraints prevent duplicate company/branch codes, duplicate leave balances per year, duplicate payroll periods, and duplicate payroll records per employee/period.
- Payroll amounts use fixed-point `Numeric` columns rather than floating-point columns.
- UTC timestamps are stored consistently. Business schedules use the assigned company's/branch's timezone; the Yemen-first default is `Asia/Aden`.
- SQLite foreign-key enforcement is enabled on connections.

## What is not implemented by the schema

Database tables do not, by themselves, implement leave approval screens, payroll calculation, statutory deductions, payslips, payment execution, overtime approval, or employee self-service. Those require separately tested service/API/UI workflows and policy decisions. Do not use the payroll tables to issue real payments until the calculation and legal rules have been implemented and independently verified.

## Safe operations

For an existing installation, run `python -m src.database_tools backup` before `python -m src.database_tools init`; then run `python -m src.database_tools status`. The backup command does not initialize or modify the live database. Keep `data/`, `backups/`, biometric data, DPAPI keys, and production employee/payroll information out of source control. Test backup restoration before treating a backup as a disaster-recovery plan.
