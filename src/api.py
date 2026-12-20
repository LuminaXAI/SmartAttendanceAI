from contextlib import asynccontextmanager
from datetime import date, datetime
from zoneinfo import ZoneInfo

from fastapi import FastAPI, Depends, Query
from fastapi.responses import HTMLResponse
from sqlalchemy import func
from sqlalchemy.orm import Session

from src.database import (
    SessionLocal,
    Employee,
    AttendanceEvent,
    FaceTemplate,
    init_db,
)
from src.scheduling import (
    WorkSchedule,
    ScheduleWorkday,
    AttendanceDay,
)


@asynccontextmanager
async def lifespan(_app: FastAPI):
    """Create any missing database tables before serving API requests."""
    init_db()
    yield


app = FastAPI(
    title="SmartAttendanceAI",
    description="Local employee attendance monitoring API",
    version="0.1.0",
    lifespan=lifespan,
)


def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()


DASHBOARD_HTML = r"""
<!DOCTYPE html>
<html lang="ar" dir="rtl">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>SmartAttendanceAI | لوحة التحكم</title>

<style>
:root {
    color-scheme: light;
    --bg: #f4f7fb;
    --surface: #ffffff;
    --surface-soft: #f7f9fd;
    --surface-blue: #eef5ff;
    --border: #e5ebf3;
    --text: #17243b;
    --muted: #738198;
    --blue: #2764d8;
    --blue-dark: #1748a5;
    --teal: #0f9eaa;
    --green: #169b68;
    --red: #d94a5a;
    --orange: #d88924;
    --purple: #7862ce;
    --shadow: 0 8px 26px rgba(24, 48, 86, .055);
    --shadow-hover: 0 13px 30px rgba(24, 48, 86, .095);
}

* { box-sizing: border-box; }
html { scroll-behavior: smooth; }
body {
    margin: 0;
    min-height: 100vh;
    background: var(--bg);
    color: var(--text);
    font-family: "Segoe UI", Tahoma, Arial, sans-serif;
    line-height: 1.55;
}
button, input, select { font: inherit; }
button { transition: transform .16s ease, box-shadow .16s ease, background .16s ease; }
button:focus-visible, a:focus-visible, input:focus-visible, select:focus-visible {
    outline: 3px solid rgba(39, 100, 216, .20);
    outline-offset: 2px;
}

.icon { width: 19px; height: 19px; flex: 0 0 19px; fill: none; stroke: currentColor; stroke-width: 1.8; stroke-linecap: round; stroke-linejoin: round; }
.icon-sm { width: 16px; height: 16px; flex-basis: 16px; }
.icon-lg { width: 22px; height: 22px; flex-basis: 22px; }

header {
    position: sticky;
    top: 0;
    z-index: 20;
    min-height: 78px;
    padding: 13px clamp(18px, 4vw, 56px);
    background: rgba(255,255,255,.94);
    border-bottom: 1px solid var(--border);
    box-shadow: 0 3px 18px rgba(20, 43, 78, .035);
    backdrop-filter: blur(14px);
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 18px;
}
.header-brand { display: flex; align-items: center; gap: 13px; min-width: 0; }
.brand-mark {
    width: 46px; height: 46px; border-radius: 14px;
    display: grid; place-items: center; color: white;
    background: linear-gradient(145deg, #3478ed, #164cae);
    box-shadow: 0 7px 16px rgba(39,100,216,.22);
}
.brand { font-size: 21px; font-weight: 850; letter-spacing: -.45px; line-height: 1.15; }
.brand span { color: var(--blue); }
.subtitle { color: var(--muted); font-size: 12px; margin-top: 5px; }
.header-tools { display: flex; align-items: center; gap: 16px; }
.header-user { text-align: left; font-size: 12px; color: var(--muted); }
.header-clock { color: #53647e; font-size: 12px; font-weight: 600; margin-top: 4px; }
.header-tools form { margin: 0; }

.app-layout {
    direction: rtl;
    width: min(1480px, calc(100% - 44px));
    margin: 27px auto 0;
    display: grid;
    grid-template-columns: 242px minmax(0, 1fr);
    align-items: start;
    gap: 24px;
}
.sidebar {
    position: sticky; top: 100px;
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 18px;
    padding: 18px 13px;
    box-shadow: var(--shadow);
}
.sidebar-heading {
    color: #9aa6b8; font-size: 10px; font-weight: 800;
    letter-spacing: .8px; padding: 6px 13px 12px;
}
.nav-list { display: grid; gap: 5px; }
.nav-link {
    display: flex; align-items: center; gap: 12px;
    padding: 11px 13px; border-radius: 11px;
    color: #61718a; text-decoration: none; font-size: 13px; font-weight: 650;
    transition: color .15s ease, background .15s ease, transform .15s ease;
}
.nav-link:hover { color: var(--blue); background: #f0f5ff; transform: translateX(-2px); }
.nav-link.active { color: var(--blue); background: #eaf2ff; }
.nav-link.active .icon { color: var(--blue); }
.sidebar-note {
    margin: 22px 5px 2px; padding: 13px 12px;
    border-radius: 12px; background: #f0f8f8; color: #4d7a7c;
    font-size: 11px; line-height: 1.7;
}
.sidebar-note strong { display: flex; align-items: center; gap: 7px; color: #177e83; margin-bottom: 3px; }
main { width: 100%; min-width: 0; margin: 0 0 28px; }

.toolbar {
    display: flex; align-items: center; justify-content: space-between;
    gap: 16px; flex-wrap: wrap; margin-bottom: 20px;
    padding: 22px 24px; border-radius: 18px;
    background: linear-gradient(115deg, #ffffff 0%, #f3f7ff 100%);
    border: 1px solid #e5edf9; box-shadow: var(--shadow);
}
.page-title { display: flex; align-items: center; gap: 12px; }
.page-title-mark {
    width: 43px; height: 43px; display: grid; place-items: center;
    background: var(--surface-blue); color: var(--blue); border-radius: 13px;
}
.toolbar strong { font-size: 18px; font-weight: 800; }
.toolbar .subtitle { font-size: 12px; margin-top: 3px; }
.toolbar-controls { display: flex; align-items: center; gap: 9px; flex-wrap: wrap; }

input, select {
    border: 1px solid #dce4ef; border-radius: 10px; padding: 10px 12px;
    background: #fff; color: var(--text); font-size: 13px; min-height: 40px;
    box-shadow: 0 1px 2px rgba(22,43,74,.025);
}
input::placeholder { color: #a5afbd; }
input:focus, select:focus { border-color: #83aaf0; outline: 3px solid rgba(39,100,216,.10); }
button {
    display: inline-flex; align-items: center; justify-content: center; gap: 8px;
    min-height: 39px; padding: 9px 14px; border: 0; border-radius: 10px;
    background: var(--blue); color: white; cursor: pointer;
    font-size: 13px; font-weight: 750;
    box-shadow: 0 4px 10px rgba(39,100,216,.13);
}
button:hover { background: var(--blue-dark); transform: translateY(-1px); box-shadow: 0 7px 15px rgba(39,100,216,.17); }
button:active { transform: translateY(0); }

#message {
    display: flex; align-items: center; gap: 8px;
    color: #62728a; font-size: 12px; margin: 0 3px 17px;
}
#message::before { content: ""; width: 7px; height: 7px; border-radius: 50%; background: var(--teal); box-shadow: 0 0 0 4px rgba(15,158,170,.10); }

.grid {
    display: grid; grid-template-columns: repeat(3, minmax(0, 1fr));
    gap: 15px; margin-bottom: 22px;
}
.card, .section {
    background: var(--surface); border: 1px solid var(--border);
    border-radius: 16px; box-shadow: var(--shadow);
}
.card {
    position: relative; overflow: hidden; min-height: 126px;
    padding: 18px 19px; display: flex; align-items: flex-start; justify-content: space-between; gap: 14px;
    transition: transform .18s ease, box-shadow .18s ease;
}
.card:hover { transform: translateY(-3px); box-shadow: var(--shadow-hover); }
.card::before { content: ""; position: absolute; inset: 0 0 auto; height: 3px; background: var(--card-accent, var(--blue)); }
.card-copy { min-width: 0; }
.card-label { color: #7a879a; font-size: 12px; font-weight: 650; }
.card-value { font-size: clamp(27px, 3vw, 34px); line-height: 1.15; font-weight: 850; margin-top: 12px; color: var(--text); font-variant-numeric: tabular-nums; }
.card-icon { width: 43px; height: 43px; display: grid; place-items: center; flex: 0 0 43px; border-radius: 13px; background: var(--card-soft, #edf4ff); color: var(--card-accent, var(--blue)); }
.card:nth-child(1) { --card-accent:#3975dc; --card-soft:#edf4ff; }
.card:nth-child(2) { --card-accent:#15996b; --card-soft:#eaf8f1; }
.card:nth-child(3) { --card-accent:#d88a27; --card-soft:#fff5e8; }
.card:nth-child(4) { --card-accent:#d94e5e; --card-soft:#fff0f1; }
.card:nth-child(5) { --card-accent:#a06acb; --card-soft:#f6effb; }
.card:nth-child(6) { --card-accent:#0d9ba6; --card-soft:#eaf8f9; }
.green { color: var(--green) !important; }
.red { color: var(--red) !important; }
.orange { color: var(--orange) !important; }
.blue { color: var(--blue) !important; }

.section { padding: 21px 22px; margin-bottom: 19px; overflow: hidden; scroll-margin-top: 100px; }
.section h2 {
    display: flex; align-items: center; gap: 10px;
    font-size: 15px; font-weight: 800; color: #253650;
    margin: 0 0 17px; padding-bottom: 13px; border-bottom: 1px solid #edf1f6;
}
.section h2::before { content: ""; width: 4px; height: 19px; border-radius: 5px; background: linear-gradient(180deg, var(--blue), var(--teal)); }
.table-wrap { overflow-x: auto; border: 1px solid #edf1f6; border-radius: 12px; }
table { width: 100%; border-collapse: separate; border-spacing: 0; min-width: 650px; }
th, td { padding: 13px 12px; border-bottom: 1px solid #edf1f6; text-align: right; font-size: 12px; white-space: nowrap; }
th { color: #697991; font-weight: 750; background: #f7f9fc; }
tbody tr:last-child td { border-bottom: 0; }
tbody tr:hover td { background: #f8fbff; }
td { color: #43536b; }
.empty { color: #97a3b4 !important; text-align: center; padding: 28px !important; }
.status { display: inline-flex; align-items: center; gap: 5px; border-radius: 999px; padding: 5px 10px; font-size: 11px; font-weight: 750; background: #eef2f7; color: #62718a; }
.status.green { background: #e9f7f0; color: #158459 !important; }
.status.red { background: #fff0f1; color: #c93e50 !important; }
.status.orange { background: #fff5e8; color: #b9771d !important; }
.status.blue { background: #edf4ff; color: #2861c2 !important; }

footer { color: #94a0b0; text-align: center; font-size: 11px; padding: 20px 15px 28px; line-height: 1.8; }
.admin-form-grid, .employee-admin-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(190px, 1fr)); gap: 14px; align-items: end; }
.admin-field label, .employee-admin-field label { display: block; margin: 0 0 7px; color: #718098; font-size: 12px; font-weight: 650; }
.admin-field input, .admin-field select, .employee-admin-field input { width: 100%; min-width: 0; }
.admin-actions { display: flex; flex-wrap: wrap; gap: 7px; align-items: center; }
.admin-actions button { min-height: 32px; padding: 6px 10px; font-size: 11px; }
.admin-actions select { min-height: 32px; padding: 5px 8px; font-size: 11px; }
.admin-secondary { background: #eaf1fc; color: #315b9b; box-shadow: none; }
.admin-secondary:hover { background: #dce9fc; }
.admin-danger { background: #fff0f1; color: #c83e50; box-shadow: none; }
.admin-danger:hover { background: #ffe1e4; }
.admin-success { background: #e8f7ef; color: #137b52; box-shadow: none; }
.admin-success:hover { background: #d8f1e4; }
#adminMessage, #employeeAdminMessage { padding: 12px 14px; border-radius: 10px; background: #f2f7ff; margin-bottom: 16px; color: #61728c; font-size: 12px; }
.admin-description { color: var(--muted); font-size: 12px; margin: -5px 0 16px; }
.employee-edit-input { width: 145px; max-width: 100%; min-height: 34px; padding: 7px 9px; border-radius: 8px; }
[hidden] { display: none !important; }

@media (max-width: 1000px) {
    .app-layout { grid-template-columns: 205px minmax(0,1fr); gap: 16px; }
    .grid { grid-template-columns: repeat(2, minmax(0,1fr)); }
}
@media (max-width: 740px) {
    header { position: static; align-items: flex-start; padding: 14px 17px; }
    .header-tools { align-items: flex-end; gap: 8px; flex-direction: column; }
    .header-user { display: none; }
    .brand { font-size: 18px; }
    .app-layout { width: min(100% - 24px, 620px); display: block; margin-top: 14px; }
    .sidebar { position: static; padding: 10px; margin-bottom: 15px; }
    .sidebar-heading, .sidebar-note { display: none; }
    .nav-list { display: flex; overflow-x: auto; gap: 5px; padding-bottom: 2px; }
    .nav-link { white-space: nowrap; padding: 9px 11px; font-size: 11px; }
    .nav-link .icon { width: 16px; height: 16px; flex-basis: 16px; }
    .toolbar { padding: 17px; }
    .toolbar-controls { width: 100%; }
    .toolbar-controls input { flex: 1; min-width: 0; }
    .grid { gap: 10px; }
    .card { min-height: 110px; padding: 14px; }
    .card-icon { width: 36px; height: 36px; flex-basis: 36px; }
    .section { padding: 16px 14px; }
}
@media (max-width: 420px) {
    .grid { grid-template-columns: 1fr 1fr; }
    .card-value { font-size: 25px; }
    .card-label { font-size: 10px; }
    .toolbar strong { font-size: 16px; }
    .brand-mark { width: 39px; height: 39px; }
    .header-tools button { min-height: 34px; padding: 7px 9px; font-size: 11px; }
}
</style>
</head>

<body>
<svg xmlns="http://www.w3.org/2000/svg" style="position:absolute;width:0;height:0;overflow:hidden" aria-hidden="true">
    <symbol id="i-shield" viewBox="0 0 24 24"><path d="M12 3 20 6v5c0 5-3.4 8.4-8 10-4.6-1.6-8-5-8-10V6l8-3Z"/><path d="m8.5 12 2.2 2.2 4.8-5"/></symbol>
    <symbol id="i-dashboard" viewBox="0 0 24 24"><rect x="3" y="3" width="8" height="8" rx="2"/><rect x="13" y="3" width="8" height="5" rx="2"/><rect x="13" y="10" width="8" height="11" rx="2"/><rect x="3" y="13" width="8" height="8" rx="2"/></symbol>
    <symbol id="i-calendar" viewBox="0 0 24 24"><rect x="3" y="5" width="18" height="16" rx="2"/><path d="M16 3v4M8 3v4M3 10h18M8 14h3M8 17h6"/></symbol>
    <symbol id="i-users" viewBox="0 0 24 24"><path d="M16 21v-2a4 4 0 0 0-4-4H7a4 4 0 0 0-4 4v2M9.5 11a4 4 0 1 0 0-8 4 4 0 0 0 0 8ZM20 21v-2a4 4 0 0 0-3-3.87M16 3.13a4 4 0 0 1 0 7.75"/></symbol>
    <symbol id="i-clock" viewBox="0 0 24 24"><circle cx="12" cy="12" r="9"/><path d="M12 7v5l3 2"/></symbol>
    <symbol id="i-activity" viewBox="0 0 24 24"><path d="M3 12h4l3-8 4 16 3-8h4"/></symbol>
    <symbol id="i-list" viewBox="0 0 24 24"><path d="M9 6h12M9 12h12M9 18h12M4 6h.01M4 12h.01M4 18h.01"/></symbol>
    <symbol id="i-refresh" viewBox="0 0 24 24"><path d="M20 7v5h-5M4 17v-5h5"/><path d="M5.6 9a7 7 0 0 1 11.8-2L20 12M4 12l2.6 5a7 7 0 0 0 11.8-2"/></symbol>
    <symbol id="i-log-out" viewBox="0 0 24 24"><path d="M10 17l5-5-5-5M15 12H3M12 3h6a3 3 0 0 1 3 3v12a3 3 0 0 1-3 3h-6"/></symbol>
    <symbol id="i-check" viewBox="0 0 24 24"><path d="m5 12 4 4L19 6"/></symbol>
    <symbol id="i-alert" viewBox="0 0 24 24"><path d="M10.3 4.3 2.6 18a2 2 0 0 0 1.7 3h15.4a2 2 0 0 0 1.7-3L13.7 4.3a2 2 0 0 0-3.4 0Z"/><path d="M12 9v4M12 17h.01"/></symbol>
    <symbol id="i-user-check" viewBox="0 0 24 24"><path d="M16 21v-2a4 4 0 0 0-4-4H7a4 4 0 0 0-4 4v2M9.5 11a4 4 0 1 0 0-8 4 4 0 0 0 0 8Z"/><path d="m16 11 2 2 4-4"/></symbol>
    <symbol id="i-calendar-clock" viewBox="0 0 24 24"><rect x="3" y="4" width="18" height="17" rx="2"/><path d="M16 2v4M8 2v4M3 9h18"/><circle cx="14" cy="15" r="3"/><path d="M14 13.5v1.7l1 0.6"/></symbol>
</svg>
<header>
    <div class="header-brand">
        <div class="brand-mark"><svg class="icon icon-lg"><use href="#i-shield"></use></svg></div>
        <div>
            <div class="brand">SmartAttendance<span>AI</span></div>
            <div class="subtitle">منصة إدارة الحضور والموارد البشرية</div>
        </div>
    </div>
    <div class="header-tools">
        <div class="header-user">
            <div>لوحة المراقبة المحلية · <span id="whoami"></span></div>
            <div id="clock" class="header-clock"></div>
        </div>
        <form action="/logout" method="post">
            <button type="submit"><svg class="icon icon-sm"><use href="#i-log-out"></use></svg> تسجيل الخروج</button>
        </form>
    </div>
</header>

<div class="app-layout">
<aside class="sidebar" aria-label="التنقل الرئيسي">
    <div class="sidebar-heading">القائمة الرئيسية</div>
    <nav class="nav-list">
        <a class="nav-link active" href="#top"><svg class="icon"><use href="#i-dashboard"></use></svg> نظرة عامة</a>
        <a class="nav-link" href="#attendanceSection"><svg class="icon"><use href="#i-calendar"></use></svg> سجل الحضور</a>
        <a class="nav-link" href="#employeeSection"><svg class="icon"><use href="#i-users"></use></svg> الموظفون</a>
        <a class="nav-link" href="#eventSection"><svg class="icon"><use href="#i-activity"></use></svg> أحداث الحضور</a>
        <a class="nav-link" href="#scheduleSection"><svg class="icon"><use href="#i-clock"></use></svg> جداول الدوام</a>
        <a class="nav-link" id="employeeManagementNav" href="#employeeManagementPanel" hidden><svg class="icon"><use href="#i-user-check"></use></svg> إدارة الموظفين</a>
        <a class="nav-link" id="adminPanelNav" href="#adminPanel" hidden><svg class="icon"><use href="#i-shield"></use></svg> المستخدمون والصلاحيات</a>
    </nav>
    <div class="sidebar-note">
        <strong><svg class="icon icon-sm"><use href="#i-shield"></use></svg> حماية البيانات</strong>
        تعمل هذه اللوحة محلياً، ولا تعرض قوالب الوجه أو البيانات البيومترية.
    </div>
</aside>

<main id="top">
    <div class="toolbar">
        <div class="page-title">
            <div class="page-title-mark"><svg class="icon icon-lg"><use href="#i-dashboard"></use></svg></div>
            <div>
                <strong>ملخص الحضور اليومي</strong>
                <div class="subtitle">تابع مؤشرات الدوام وحالة الموظفين حسب التاريخ المحدد</div>
            </div>
        </div>
        <div class="toolbar-controls">
            <input id="workDate" type="date" aria-label="تاريخ الدوام">
            <button onclick="loadDashboard()"><svg class="icon icon-sm"><use href="#i-refresh"></use></svg> تحديث البيانات</button>
        </div>
    </div>

    <div id="message">جاري تحميل البيانات...</div>

    <div class="grid">
        <div class="card">
            <div class="card-copy"><div class="card-label">الموظفون النشطون</div><div class="card-value blue" id="employees">0</div></div>
            <div class="card-icon"><svg class="icon icon-lg"><use href="#i-users"></use></svg></div>
        </div>

        <div class="card">
            <div class="card-copy"><div class="card-label">الحاضرون</div><div class="card-value green" id="present">0</div></div>
            <div class="card-icon"><svg class="icon icon-lg"><use href="#i-check"></use></svg></div>
        </div>

        <div class="card">
            <div class="card-copy"><div class="card-label">المتأخرون</div><div class="card-value orange" id="late">0</div></div>
            <div class="card-icon"><svg class="icon icon-lg"><use href="#i-clock"></use></svg></div>
        </div>

        <div class="card">
            <div class="card-copy"><div class="card-label">الغائبون</div><div class="card-value red" id="absent">0</div></div>
            <div class="card-icon"><svg class="icon icon-lg"><use href="#i-alert"></use></svg></div>
        </div>

        <div class="card">
            <div class="card-copy"><div class="card-label">سجلات غير مكتملة</div><div class="card-value orange" id="incomplete">0</div></div>
            <div class="card-icon"><svg class="icon icon-lg"><use href="#i-list"></use></svg></div>
        </div>

        <div class="card">
            <div class="card-copy"><div class="card-label">تحتاج مراجعة</div><div class="card-value orange" id="review">0</div></div>
            <div class="card-icon"><svg class="icon icon-lg"><use href="#i-activity"></use></svg></div>
        </div>
    </div>

    <section class="section" id="attendanceSection">
        <h2>سجلات الدوام اليومية</h2>
        <div class="table-wrap">
            <table>
                <thead>
                    <tr>
                        <th>الرقم الوظيفي</th>
                        <th>اسم الموظف</th>
                        <th>تاريخ الدوام</th>
                        <th>وقت الحضور UTC</th>
                        <th>وقت الانصراف UTC</th>
                        <th>التأخير بالدقائق</th>
                        <th>الحالة</th>
                    </tr>
                </thead>
                <tbody id="attendanceRows">
                    <tr><td colspan="7" class="empty">لا توجد بيانات</td></tr>
                </tbody>
            </table>
        </div>
    </section>

    <section class="section" id="employeeSection">
        <h2>الموظفون المسجلون</h2>
        <div class="table-wrap">
            <table>
                <thead>
                    <tr>
                        <th>الرقم الوظيفي</th>
                        <th>الاسم</th>
                        <th>القسم</th>
                        <th>الحالة</th>
                    </tr>
                </thead>
                <tbody id="employeeRows"></tbody>
            </table>
        </div>
    </section>

    <section class="section" id="eventSection">
        <h2>أحدث أحداث الحضور والانصراف</h2>
        <div class="table-wrap">
            <table>
                <thead>
                    <tr>
                        <th>الموظف</th>
                        <th>نوع الحدث</th>
                        <th>التوقيت UTC</th>
                        <th>درجة التشابه</th>
                        <th>قرار النظام</th>
                    </tr>
                </thead>
                <tbody id="eventRows"></tbody>
            </table>
        </div>
    </section>

    <section class="section" id="scheduleSection">
        <h2>جداول الدوام</h2>
        <div class="table-wrap">
            <table>
                <thead>
                    <tr>
                        <th>اسم الجدول</th>
                        <th>المنطقة الزمنية</th>
                        <th>بداية الدوام</th>
                        <th>نهاية الدوام</th>
                        <th>السماح بالتأخير</th>
                        <th>أيام العمل</th>
                    </tr>
                </thead>
                <tbody id="scheduleRows"></tbody>
            </table>
        </div>
    </section>
<section class="section" id="employeeManagementPanel" hidden>
    <h2>إدارة الموظفين</h2>

    <p class="admin-description">
        إضافة الموظفين وتحديث بياناتهم وحالة حساباتهم.
    </p>

    <div id="employeeAdminMessage" class="admin-description">
        جاهز لإدارة الموظفين.
    </div>

    <section class="section">
        <h2>تسجيل موظف جديد</h2>

        <form id="createEmployeeForm">
            <div class="employee-admin-grid">

                <div class="employee-admin-field">
                    <label for="employeeNewCode">الرقم الوظيفي</label>
                    <input id="employeeNewCode"
                        maxlength="32"
                        placeholder="EMP-001"
                        required>
                </div>

                <div class="employee-admin-field">
                    <label for="employeeNewName">اسم الموظف</label>
                    <input id="employeeNewName"
                        maxlength="120"
                        required>
                </div>

                <div class="employee-admin-field">
                    <label for="employeeNewDepartment">القسم</label>
                    <input id="employeeNewDepartment"
                        maxlength="100">
                </div>

                <div class="employee-admin-field">
                    <button type="submit"
                        class="admin-success"
                        style="width:100%">
                        إضافة الموظف
                    </button>
                </div>

            </div>
        </form>
    </section>

    <section class="section">
        <div class="toolbar">
            <h2>قائمة الموظفين</h2>
            <button type="button"
                class="admin-secondary"
                onclick="refreshEmployeeManagement()">
                تحديث القائمة
            </button>
        </div>

        <div class="table-wrap">
            <table>
                <thead>
                    <tr>
                        <th>الرقم الوظيفي</th>
                        <th>اسم الموظف</th>
                        <th>القسم</th>
                        <th>الحالة</th>
                        <th>الإجراءات</th>
                    </tr>
                </thead>

                <tbody id="employeeManagementRows">
                    <tr>
                        <td colspan="5" class="empty">
                            جاري تحميل الموظفين...
                        </td>
                    </tr>
                </tbody>
            </table>
        </div>
    </section>

    <p class="admin-description">
        ملاحظة: تعطيل الموظف يعطل قوالب وجهه دون حذفها.
        عند إعادة تفعيله يلزم تسجيل قوالب الوجه من جديد.
    </p>
</section>
<section class="section" id="adminPanel" hidden>
    <h2>إدارة المستخدمين والصلاحيات</h2>

    <p class="admin-description">
        إدارة حسابات مديري النظام ومسؤولي الحضور ومراجعة أنشطتهم.
    </p>

    <div id="adminMessage">
        لوحة إدارة المستخدمين جاهزة.
    </div>

    <section class="section">
        <h2>إنشاء حساب جديد</h2>

        <form id="createAdminForm">
            <div class="admin-form-grid">

                <div class="admin-field">
                    <label for="newAdminUsername">اسم المستخدم</label>
                    <input
                        id="newAdminUsername"
                        maxlength="80"
                        autocomplete="off"
                        required
                    >
                </div>

                <div class="admin-field">
                    <label for="newAdminName">الاسم الكامل</label>
                    <input
                        id="newAdminName"
                        maxlength="120"
                        required
                    >
                </div>

                <div class="admin-field">
                    <label for="newAdminRole">الصلاحية</label>
                    <select id="newAdminRole">
                        <option value="company_admin">مدير الشركة</option>
                        <option value="attendance_operator">مسؤول الحضور</option>
                        <option value="auditor">مراجع السجلات</option>
                        <option value="system_admin">مدير النظام</option>
                    </select>
                </div>

                <div class="admin-field">
                    <label for="newAdminPassword">كلمة المرور</label>
                    <input
                        id="newAdminPassword"
                        type="password"
                        minlength="12"
                        maxlength="128"
                        autocomplete="new-password"
                        required
                    >
                </div>

                <div class="admin-field">
                    <label for="newAdminPasswordConfirm">تأكيد كلمة المرور</label>
                    <input
                        id="newAdminPasswordConfirm"
                        type="password"
                        minlength="12"
                        maxlength="128"
                        autocomplete="new-password"
                        required
                    >
                </div>

                <div class="admin-field">
                    <button type="submit" class="admin-success" style="width:100%">
                        إنشاء الحساب
                    </button>
                </div>
            </div>
        </form>
    </section>

    <section class="section">
        <div class="toolbar">
            <h2>الحسابات المسجلة</h2>
            <button type="button" class="admin-secondary"
                onclick="refreshAdminPanel()">
                تحديث الحسابات
            </button>
        </div>

        <div class="table-wrap">
            <table>
                <thead>
                    <tr>
                        <th>المستخدم</th>
                        <th>الصلاحية</th>
                        <th>تغيير الصلاحية</th>
                        <th>الحالة</th>
                        <th>الإجراءات</th>
                    </tr>
                </thead>
                <tbody id="adminUserRows">
                    <tr>
                        <td colspan="5" class="empty">جاري تحميل الحسابات...</td>
                    </tr>
                </tbody>
            </table>
        </div>
    </section>

    <section class="section">
        <h2>إعادة تعيين كلمة المرور</h2>

        <p class="admin-description">
            يؤدي تغيير كلمة المرور إلى إلغاء جميع جلسات الحساب المستهدف.
        </p>

        <form id="resetAdminForm">
            <div class="admin-form-grid">

                <div class="admin-field">
                    <label for="resetAdminUser">الحساب المستهدف</label>
                    <select id="resetAdminUser" required>
                        <option value="">اختر حسابًا</option>
                    </select>
                </div>

                <div class="admin-field">
                    <label for="resetAdminPassword">كلمة المرور الجديدة</label>
                    <input
                        id="resetAdminPassword"
                        type="password"
                        minlength="12"
                        maxlength="128"
                        autocomplete="new-password"
                        required
                    >
                </div>

                <div class="admin-field">
                    <label for="resetAdminPasswordConfirm">تأكيد كلمة المرور</label>
                    <input
                        id="resetAdminPasswordConfirm"
                        type="password"
                        minlength="12"
                        maxlength="128"
                        autocomplete="new-password"
                        required
                    >
                </div>

                <div class="admin-field">
                    <button type="submit" class="admin-danger" style="width:100%">
                        إعادة تعيين كلمة المرور
                    </button>
                </div>
            </div>
        </form>
    </section>

    <section class="section">
        <div class="toolbar">
            <h2>سجل نشاط المديرين</h2>
            <button type="button" class="admin-secondary"
                onclick="loadAdminAudit()">
                تحديث السجل
            </button>
        </div>

        <div class="table-wrap">
            <table>
                <thead>
                    <tr>
                        <th>المسؤول</th>
                        <th>العملية</th>
                        <th>الحساب المستهدف</th>
                        <th>التفاصيل</th>
                        <th>التوقيت UTC</th>
                    </tr>
                </thead>
                <tbody id="adminAuditRows">
                    <tr>
                        <td colspan="5" class="empty">لا توجد سجلات بعد</td>
                    </tr>
                </tbody>
            </table>
        </div>
    </section>
</section>
</main>
</div>

<footer>
    SmartAttendanceAI — نسخة التطوير المحلية
    <br>
    لا يتم عرض قوالب الوجه أو البيانات البيومترية في هذه اللوحة.
</footer>

<script>
document.querySelectorAll(".nav-link").forEach(link => {
    link.addEventListener("click", () => {
        document.querySelectorAll(".nav-link").forEach(item => {
            item.classList.remove("active");
        });
        link.classList.add("active");
    });
});

const labels = {
    pending: "قيد الانتظار",
    present: "حاضر",
    late: "متأخر",
    absent: "غائب",
    incomplete: "غير مكتمل",
    needs_review: "يحتاج مراجعة",
    accepted: "مقبول",
    check_in: "حضور",
    check_out: "انصراف"
};

function escapeHTML(value) {
    return String(value ?? "").replace(/[&<>"']/g, char => ({
        "&": "&amp;",
        "<": "&lt;",
        ">": "&gt;",
        '"': "&quot;",
        "'": "&#39;"
    })[char]);
}

function statusBadge(status) {
    const text = labels[status] || status;
    const tones = {
        present: "green", accepted: "green", check_in: "green",
        late: "orange", incomplete: "orange", needs_review: "orange",
        absent: "red", check_out: "blue"
    };
    const tone = tones[status] || "";
    return `<span class="status ${tone}">${escapeHTML(text)}</span>`;
}

function yemenDate() {
    const parts = new Intl.DateTimeFormat("en", {
        timeZone: "Asia/Aden",
        year: "numeric",
        month: "2-digit",
        day: "2-digit"
    }).formatToParts(new Date());

    const values = {};
    for (const part of parts) {
        values[part.type] = part.value;
    }

    return `${values.year}-${values.month}-${values.day}`;
}

document.getElementById("workDate").value = yemenDate();

fetch("/api/me")
    .then(response => {
        if (!response.ok) throw new Error("Authentication required");
        return response.json();
    })
    .then(user => {
        document.getElementById("whoami").textContent =
            user.full_name + " (" + user.role + ")";
    })
    .catch(() => {});

function setRows(elementId, rows, columns, render) {
    const element = document.getElementById(elementId);

    if (!rows.length) {
        element.innerHTML =
            `<tr><td colspan="${columns}" class="empty">لا توجد سجلات لهذا التاريخ</td></tr>`;
        return;
    }

    element.innerHTML = rows.map(render).join("");
}

async function fetchJSON(url) {
    const response = await fetch(url);

    if (!response.ok) {
        throw new Error(`HTTP ${response.status}`);
    }

    return response.json();
}

async function loadDashboard() {
    const date = document.getElementById("workDate").value;
    const message = document.getElementById("message");

    if (!date) {
        message.textContent = "يرجى اختيار تاريخ.";
        return;
    }

    message.textContent = "جاري تحميل البيانات...";

    try {
        const [overview, employees, days, events, schedules] =
            await Promise.all([
                fetchJSON(`/api/overview?work_date=${date}`),
                fetchJSON("/api/employees"),
                fetchJSON(`/api/attendance/days?work_date=${date}`),
                fetchJSON("/api/attendance/events?limit=50"),
                fetchJSON("/api/schedules")
            ]);

        document.getElementById("employees").textContent =
            overview.active_employees;

        document.getElementById("present").textContent =
            overview.counts.present || 0;

        document.getElementById("late").textContent =
            overview.counts.late || 0;

        document.getElementById("absent").textContent =
            overview.counts.absent || 0;

        document.getElementById("incomplete").textContent =
            overview.counts.incomplete || 0;

        document.getElementById("review").textContent =
            overview.counts.needs_review || 0;

        setRows("employeeRows", employees, 4, employee => `
            <tr>
                <td>${escapeHTML(employee.employee_code)}</td>
                <td>${escapeHTML(employee.full_name)}</td>
                <td>${escapeHTML(employee.department || "—")}</td>
                <td>${employee.is_active
                    ? '<span class="status green">نشط</span>'
                    : '<span class="status red">غير نشط</span>'}</td>
            </tr>
        `);

        setRows("attendanceRows", days, 7, day => `
            <tr>
                <td>${escapeHTML(day.employee_code)}</td>
                <td>${escapeHTML(day.full_name)}</td>
                <td>${escapeHTML(day.work_date)}</td>
                <td>${escapeHTML(day.first_check_in_utc || "—")}</td>
                <td>${escapeHTML(day.last_check_out_utc || "—")}</td>
                <td>${day.minutes_late}</td>
                <td>${statusBadge(day.status)}</td>
            </tr>
        `);

        setRows("eventRows", events, 5, event => `
            <tr>
                <td>${escapeHTML(event.employee_code)}</td>
                <td>${statusBadge(event.event_type)}</td>
                <td>${escapeHTML(event.occurred_at_utc)}</td>
                <td>${Number(event.confidence).toFixed(3)}</td>
                <td>${statusBadge(event.decision_status)}</td>
            </tr>
        `);

        setRows("scheduleRows", schedules, 6, schedule => `
            <tr>
                <td>${escapeHTML(schedule.name)}</td>
                <td>${escapeHTML(schedule.timezone)}</td>
                <td>${escapeHTML(schedule.start_time)}</td>
                <td>${escapeHTML(schedule.end_time)}</td>
                <td>${schedule.grace_minutes} دقيقة</td>
                <td>${escapeHTML(schedule.working_days.join("، "))}</td>
            </tr>
        `);

        message.textContent =
            `تم تحديث البيانات بنجاح — تاريخ الدوام: ${date}`;

    } catch (error) {
        console.error(error);
        message.textContent =
            "تعذر تحميل البيانات. تأكد من تشغيل خادم النظام.";
    }
}

document.getElementById("clock").textContent =
    new Intl.DateTimeFormat("ar", {
        dateStyle: "full",
        timeStyle: "short",
        timeZone: "Asia/Aden"
    }).format(new Date());

loadDashboard();

// ==========================================
// SMARTATTENDANCEAI ADMIN MANAGEMENT UI
// ==========================================

const ADMIN_ROLES = {
    system_admin: "مدير النظام",
    company_admin: "مدير الشركة",
    attendance_operator: "مسؤول الحضور",
    auditor: "مراجع السجلات"
};

function showAdminMessage(message, isError = false) {
    const element = document.getElementById("adminMessage");

    element.textContent = message;
    element.style.color = isError ? "#ff8585" : "var(--green)";
}

async function adminApi(url, options = {}) {
    const response = await fetch(url, {
        credentials: "same-origin",
        ...options,
        headers: {
            ...(options.headers || {})
        }
    });

    const data = await response.json().catch(() => ({}));

    if (!response.ok) {
        if (response.status === 401) {
            window.location.href = "/login";
            throw new Error("انتهت جلسة الدخول.");
        }

        throw new Error(
            data.detail || `تعذر تنفيذ الطلب: ${response.status}`
        );
    }

    return data;
}

function adminRoleOptions(selectedRole) {
    return Object.entries(ADMIN_ROLES).map(([value, label]) => `
        <option value="${value}"
            ${value === selectedRole ? "selected" : ""}>
            ${escapeHTML(label)}
        </option>
    `).join("");
}

async function refreshAdminPanel() {
    showAdminMessage("جاري تحديث الحسابات وسجل النشاط...");

    try {
        const [users, audit] = await Promise.all([
            adminApi("/api/admin/users"),
            adminApi("/api/admin/audit?limit=50")
        ]);

        const userRows = document.getElementById("adminUserRows");
        const userSelect = document.getElementById("resetAdminUser");

        userRows.innerHTML = "";
        userSelect.innerHTML = '<option value="">اختر حسابًا</option>';

        for (const user of users) {
            const row = document.createElement("tr");

            const status = user.is_active
                ? '<span class="status green">نشط</span>'
                : '<span class="status red">معطل</span>';

            const action = user.is_active
                ? `<button class="admin-danger"
                    onclick="changeAdminStatus(${user.id}, false)">تعطيل</button>`
                : `<button class="admin-success"
                    onclick="changeAdminStatus(${user.id}, true)">تفعيل</button>`;

            row.innerHTML = `
                <td>
                    <strong>${escapeHTML(user.full_name)}</strong>
                    <div class="subtitle">${escapeHTML(user.username)}</div>
                </td>

                <td>${escapeHTML(ADMIN_ROLES[user.role] || user.role)}</td>

                <td>
                    <div class="admin-actions">
                        <select id="adminRole${user.id}">
                            ${adminRoleOptions(user.role)}
                        </select>
                        <button class="admin-secondary"
                            onclick="changeAdminRole(${user.id})">
                            حفظ
                        </button>
                    </div>
                </td>

                <td>${status}</td>

                <td>
                    <div class="admin-actions">
                        ${action}
                        
                    </div>
                </td>
            `;

            userRows.appendChild(row);

            const option = document.createElement("option");
            option.value = String(user.id);
            option.textContent = `${user.username} — ${user.full_name}`;
            userSelect.appendChild(option);
        }

        if (!users.length) {
            userRows.innerHTML =
                '<tr><td colspan="5" class="empty">لا توجد حسابات</td></tr>';
        }

        renderAdminAudit(audit);

        showAdminMessage(
            `تم تحميل ${users.length} حسابًا و${audit.length} سجل نشاط.`
        );

    } catch (error) {
        showAdminMessage(error.message, true);
    }
}

function renderAdminAudit(records) {
    const element = document.getElementById("adminAuditRows");
    element.innerHTML = "";

    for (const item of records) {
        const row = document.createElement("tr");

        row.innerHTML = `
            <td>${escapeHTML(item.actor_username)}</td>
            <td>${escapeHTML(item.action)}</td>
            <td>${escapeHTML(item.target_username || "—")}</td>
            <td>${escapeHTML(item.details || "—")}</td>
            <td>${escapeHTML(item.created_at_utc)}</td>
        `;

        element.appendChild(row);
    }

    if (!records.length) {
        element.innerHTML =
            '<tr><td colspan="5" class="empty">لا توجد سجلات حتى الآن</td></tr>';
    }
}

async function loadAdminAudit() {
    try {
        const records = await adminApi("/api/admin/audit?limit=50");
        renderAdminAudit(records);
        showAdminMessage("تم تحديث سجل النشاط.");
    } catch (error) {
        showAdminMessage(error.message, true);
    }
}

async function createAdminAccount(event) {
    event.preventDefault();

    const password = document.getElementById("newAdminPassword").value;
    const confirmation =
        document.getElementById("newAdminPasswordConfirm").value;

    if (password !== confirmation) {
        showAdminMessage("كلمتا المرور غير متطابقتين.", true);
        return;
    }

    const body = {
        username: document.getElementById("newAdminUsername").value.trim(),
        full_name: document.getElementById("newAdminName").value.trim(),
        role: document.getElementById("newAdminRole").value,
        password
    };

    try {
        await adminApi("/api/admin/users", {
            method: "POST",
            headers: {"Content-Type": "application/json"},
            body: JSON.stringify(body)
        });

        document.getElementById("createAdminForm").reset();

        showAdminMessage("تم إنشاء الحساب وتسجيل العملية في سجل التدقيق.");

        await refreshAdminPanel();

    } catch (error) {
        showAdminMessage(error.message, true);
    }
}

async function changeAdminRole(userId) {
    const select = document.getElementById(`adminRole${userId}`);

    if (!select) return;

    try {
        await adminApi(`/api/admin/users/${userId}/role`, {
            method: "PATCH",
            headers: {"Content-Type": "application/json"},
            body: JSON.stringify({role: select.value})
        });

        showAdminMessage("تم تحديث صلاحية الحساب.");

        await refreshAdminPanel();

    } catch (error) {
        showAdminMessage(error.message, true);
    }
}

async function changeAdminStatus(userId, isActive) {
    const message = isActive
        ? "هل تريد إعادة تفعيل هذا الحساب؟"
        : "هل تريد تعطيل هذا الحساب وإلغاء جميع جلساته؟";

    if (!window.confirm(message)) return;

    try {
        await adminApi(`/api/admin/users/${userId}/status`, {
            method: "PATCH",
            headers: {"Content-Type": "application/json"},
            body: JSON.stringify({is_active: isActive})
        });

        showAdminMessage(
            isActive
                ? "تم تفعيل الحساب."
                : "تم تعطيل الحساب وإلغاء جلساته."
        );

        await refreshAdminPanel();

    } catch (error) {
        showAdminMessage(error.message, true);
    }
}

async function resetAdminPassword(event) {
    event.preventDefault();

    const userId = document.getElementById("resetAdminUser").value;
    const password = document.getElementById("resetAdminPassword").value;
    const confirmation =
        document.getElementById("resetAdminPasswordConfirm").value;

    if (!userId) {
        showAdminMessage("اختر الحساب المستهدف أولًا.", true);
        return;
    }

    if (password !== confirmation) {
        showAdminMessage("كلمتا المرور غير متطابقتين.", true);
        return;
    }

    if (!window.confirm(
        "سيتم تغيير كلمة المرور وإلغاء جميع جلسات الحساب. هل تريد المتابعة؟"
    )) {
        return;
    }

    try {
        await adminApi(
            `/api/admin/users/${userId}/reset-password`,
            {
                method: "POST",
                headers: {"Content-Type": "application/json"},
                body: JSON.stringify({new_password: password})
            }
        );

        document.getElementById("resetAdminForm").reset();

        showAdminMessage(
            "تم تغيير كلمة المرور وإلغاء الجلسات القديمة."
        );

        await refreshAdminPanel();

    } catch (error) {
        showAdminMessage(error.message, true);
    }
}

async function loadAdminPanel() {
    try {
        const currentUser = await adminApi("/api/me");

        if (currentUser.role !== "system_admin") {
            return;
        }

        document.getElementById("adminPanel").hidden = false;
        document.getElementById("adminPanelNav").hidden = false;

        document.getElementById("createAdminForm")
            .addEventListener("submit", createAdminAccount);

        document.getElementById("resetAdminForm")
            .addEventListener("submit", resetAdminPassword);

        await refreshAdminPanel();

    } catch (error) {
        console.error("Admin panel:", error);
    }
}

loadAdminPanel();


// ==========================================
// EMPLOYEE MANAGEMENT
// ==========================================

function showEmployeeMessage(message, isError = false) {
    const element = document.getElementById("employeeAdminMessage");
    element.textContent = message;
    element.style.color = isError ? "#ff8585" : "var(--green)";
}

async function refreshEmployeeManagement() {
    try {
        const employees = await adminApi("/api/employees");
        const tbody = document.getElementById("employeeManagementRows");

        tbody.replaceChildren();

        if (!Array.isArray(employees)) {
            throw new Error("Invalid employee response.");
        }

        for (const employee of employees) {
            const row = document.createElement("tr");

            const code = document.createElement("td");
            code.textContent = employee.employee_code;

            const nameCell = document.createElement("td");
            const nameInput = document.createElement("input");
            nameInput.className = "employee-edit-input";
            nameInput.id = `employeeName${employee.id}`;
            nameInput.maxLength = 120;
            nameInput.value = employee.full_name || "";
            nameCell.appendChild(nameInput);

            const departmentCell = document.createElement("td");
            const departmentInput = document.createElement("input");
            departmentInput.className = "employee-edit-input";
            departmentInput.id = `employeeDepartment${employee.id}`;
            departmentInput.maxLength = 100;
            departmentInput.value = employee.department || "";
            departmentCell.appendChild(departmentInput);

            const statusCell = document.createElement("td");
            const statusBadge = document.createElement("span");
            statusBadge.className = employee.is_active
                ? "status green"
                : "status red";
            statusBadge.textContent = employee.is_active ? "نشط" : "معطل";
            statusCell.appendChild(statusBadge);

            const actionsCell = document.createElement("td");
            const actions = document.createElement("div");
            actions.className = "admin-actions";

            const saveButton = document.createElement("button");
            saveButton.className = "admin-secondary";
            saveButton.textContent = "حفظ";
            saveButton.addEventListener("click", () => {
                saveEmployee(employee.id);
            });
            actions.appendChild(saveButton);

            const statusButton = document.createElement("button");
            statusButton.className = employee.is_active
                ? "admin-danger"
                : "admin-success";
            statusButton.textContent = employee.is_active
                ? "تعطيل"
                : "تفعيل";
            statusButton.addEventListener("click", () => {
                setEmployeeStatus(employee.id, !employee.is_active);
            });
            actions.appendChild(statusButton);

            if (employee.is_active && employee.face_enrolled) {
                const enrolled = document.createElement("span");
                enrolled.className = "status green";
                enrolled.textContent =
                    `الوجه مسجل (${employee.active_face_templates || 0})`;
                actions.appendChild(enrolled);

            } else if (employee.is_active) {
                const faceButton = document.createElement("button");
                faceButton.className = "admin-success";
                faceButton.textContent = "تسجيل الوجه";
                faceButton.addEventListener("click", () => {
                    enrollEmployeeFace(employee.id);
                });
                actions.appendChild(faceButton);

            } else {
                const inactive = document.createElement("span");
                inactive.className = "status";
                inactive.textContent = "الموظف معطل";
                actions.appendChild(inactive);
            }

            actionsCell.appendChild(actions);

            row.append(
                code,
                nameCell,
                departmentCell,
                statusCell,
                actionsCell
            );

            tbody.appendChild(row);
        }

        if (!employees.length) {
            tbody.innerHTML =
                '<tr><td colspan="5" class="empty">لا يوجد موظفون</td></tr>';
        }

        showEmployeeMessage(
            `تم تحميل ${employees.length} موظفًا.`
        );

    } catch (error) {
        showEmployeeMessage(error.message, true);
    }
}

async function createEmployee(event) {
    event.preventDefault();

    const body = {
        employee_code:
            document.getElementById("employeeNewCode").value.trim(),
        full_name:
            document.getElementById("employeeNewName").value.trim(),
        department:
            document.getElementById("employeeNewDepartment").value.trim() || null
    };

    try {
        await adminApi("/api/employees", {
            method: "POST",
            headers: {"Content-Type": "application/json"},
            body: JSON.stringify(body)
        });

        document.getElementById("createEmployeeForm").reset();

        showEmployeeMessage(
            "تم تسجيل الموظف وحفظ العملية في سجل التدقيق."
        );

        await refreshEmployeeManagement();

    } catch (error) {
        showEmployeeMessage(error.message, true);
    }
}

async function saveEmployee(employeeId) {
    const fullName =
        document.getElementById(`employeeName${employeeId}`).value.trim();

    const department =
        document.getElementById(`employeeDepartment${employeeId}`).value.trim();

    try {
        await adminApi(`/api/employees/${employeeId}`, {
            method: "PATCH",
            headers: {"Content-Type": "application/json"},
            body: JSON.stringify({
                full_name: fullName,
                department: department || null
            })
        });

        showEmployeeMessage("تم تحديث بيانات الموظف.");

        await refreshEmployeeManagement();

    } catch (error) {
        showEmployeeMessage(error.message, true);
    }
}

async function setEmployeeStatus(employeeId, isActive) {
    const message = isActive
        ? "إعادة تفعيل الموظف؟ ستحتاج إلى تسجيل قوالب الوجه مجددًا."
        : "تعطيل الموظف وقوالب وجهه؟ لن تُحذف سجلاته التاريخية.";

    if (!window.confirm(message)) return;

    try {
        await adminApi(`/api/employees/${employeeId}`, {
            method: "PATCH",
            headers: {"Content-Type": "application/json"},
            body: JSON.stringify({is_active: isActive})
        });

        showEmployeeMessage(
            isActive
                ? "تم تفعيل الموظف. يلزم تسجيل وجهه من جديد."
                : "تم تعطيل الموظف وقوالب وجهه."
        );

        await refreshEmployeeManagement();

    } catch (error) {
        showEmployeeMessage(error.message, true);
    }
}

async function enrollEmployeeFace(employeeId) {
    const confirmed = window.confirm(
        "تسجيل قوالب الوجه لهذا الموظف؟\n\n" +
        "تأكد قبل المتابعة من إبلاغ الموظف، " +
        "والتحقق من الأساس القانوني والتصريح اللازم للمعالجة البيومترية.\n\n" +
        "ستفتح كاميرا الجهاز لالتقاط خمس عينات."
    );

    if (!confirmed) return;

    showEmployeeMessage(
        "جارٍ فتح الكاميرا. اتبع تعليمات نافذة تسجيل الوجه واضغط S خمس مرات."
    );

    try {
        const result = await adminApi(
            `/api/employees/${employeeId}/enroll-face`,
            {
                method: "POST",
                headers: {"Content-Type": "application/json"},
                body: JSON.stringify({
                    authorization_confirmed: true
                })
            }
        );

        showEmployeeMessage(
            `نجح تسجيل الوجه للموظف ${result.employee_code}. ` +
            `تم حفظ ${result.templates_saved} قوالب مشفرة.`
        );

        await refreshEmployeeManagement();

    } catch (error) {
        showEmployeeMessage(
            "تعذر تسجيل الوجه: " + error.message,
            true
        );
    }
}
async function loadEmployeeManagement() {
    try {
        const currentUser = await adminApi("/api/me");

        if (
            currentUser.role !== "system_admin" &&
            currentUser.role !== "company_admin"
        ) {
            return;
        }

        document.getElementById("employeeManagementPanel").hidden = false;
        document.getElementById("employeeManagementNav").hidden = false;

        document.getElementById("createEmployeeForm")
            .addEventListener("submit", createEmployee);

        await refreshEmployeeManagement();

    } catch (error) {
        console.error("Employee management:", error);
    }
}

loadEmployeeManagement();

</script>
</body>
</html>
"""


@app.get("/", response_class=HTMLResponse)
def dashboard():
    return DASHBOARD_HTML


@app.get("/health")
def health():
    return {
        "status": "ok",
        "application": "SmartAttendanceAI",
        "mode": "local-development",
    }


@app.get("/api/overview")
def overview(
    work_date: date | None = None,
    db: Session = Depends(get_db),
):
    selected_date = work_date or datetime.now(
        ZoneInfo("Asia/Aden")
    ).date()

    active_employees = (
        db.query(func.count(Employee.id))
        .filter(Employee.is_active.is_(True))
        .scalar()
    )

    grouped = (
        db.query(
            AttendanceDay.status,
            func.count(AttendanceDay.id),
        )
        .filter(AttendanceDay.work_date == selected_date)
        .group_by(AttendanceDay.status)
        .all()
    )

    counts = {
        "pending": 0,
        "present": 0,
        "late": 0,
        "absent": 0,
        "incomplete": 0,
        "needs_review": 0,
    }

    for status, count in grouped:
        if status in counts:
            counts[status] = count

    return {
        "work_date": selected_date.isoformat(),
        "active_employees": active_employees or 0,
        "counts": counts,
    }


@app.get("/api/employees")
def list_employees(db: Session = Depends(get_db)):
    employees = (
        db.query(Employee)
        .order_by(Employee.id.asc())
        .all()
    )

    result = []

    for employee in employees:
        active_templates = (
            db.query(FaceTemplate.id)
            .filter(
                FaceTemplate.employee_id == employee.id,
                FaceTemplate.is_active.is_(True),
            )
            .count()
        )

        result.append({
            "id": employee.id,
            "employee_code": employee.employee_code,
            "full_name": employee.full_name,
            "department": employee.department,
            "is_active": employee.is_active,
            "face_enrolled": active_templates > 0,
            "active_face_templates": active_templates,
        })

    return result


@app.get("/api/attendance/days")
def list_attendance_days(
    work_date: date | None = None,
    employee_code: str | None = None,
    limit: int = Query(default=100, ge=1, le=500),
    db: Session = Depends(get_db),
):
    query = (
        db.query(AttendanceDay, Employee)
        .join(Employee, Employee.id == AttendanceDay.employee_id)
    )

    if work_date is not None:
        query = query.filter(AttendanceDay.work_date == work_date)

    if employee_code:
        query = query.filter(Employee.employee_code == employee_code)

    rows = (
        query
        .order_by(
            AttendanceDay.work_date.desc(),
            Employee.full_name.asc(),
        )
        .limit(limit)
        .all()
    )

    return [
        {
            "employee_code": employee.employee_code,
            "full_name": employee.full_name,
            "work_date": day.work_date.isoformat(),
            "first_check_in_utc": (
                day.first_check_in_utc.isoformat()
                if day.first_check_in_utc else None
            ),
            "last_check_out_utc": (
                day.last_check_out_utc.isoformat()
                if day.last_check_out_utc else None
            ),
            "status": day.status,
            "minutes_late": day.minutes_late,
            "minutes_early_departure": day.minutes_early_departure,
            "worked_minutes": day.worked_minutes,
            "review_note": day.review_note,
        }
        for day, employee in rows
    ]


@app.get("/api/attendance/events")
def list_attendance_events(
    limit: int = Query(default=50, ge=1, le=200),
    db: Session = Depends(get_db),
):
    rows = (
        db.query(AttendanceEvent, Employee)
        .join(Employee, Employee.id == AttendanceEvent.employee_id)
        .order_by(AttendanceEvent.occurred_at_utc.desc())
        .limit(limit)
        .all()
    )

    return [
        {
            "id": event.id,
            "employee_code": employee.employee_code,
            "full_name": employee.full_name,
            "event_type": event.event_type,
            "occurred_at_utc": event.occurred_at_utc.isoformat(),
            "confidence": event.confidence,
            "camera_id": event.camera_id,
            "decision_status": event.decision_status,
            "review_note": event.review_note,
        }
        for event, employee in rows
    ]


@app.get("/api/schedules")
def list_schedules(db: Session = Depends(get_db)):
    schedules = (
        db.query(WorkSchedule)
        .order_by(WorkSchedule.id.asc())
        .all()
    )

    result = []

    for schedule in schedules:
        weekdays = (
            db.query(ScheduleWorkday.weekday)
            .filter(
                ScheduleWorkday.schedule_id == schedule.id
            )
            .order_by(ScheduleWorkday.weekday.asc())
            .all()
        )

        result.append({
            "id": schedule.id,
            "name": schedule.name,
            "timezone": schedule.timezone,
            "start_time": schedule.start_time.isoformat(),
            "end_time": schedule.end_time.isoformat(),
            "grace_minutes": schedule.grace_minutes,
            "working_days": [
                ["الاثنين", "الثلاثاء", "الأربعاء", "الخميس",
                 "الجمعة", "السبت", "الأحد"][row.weekday]
                for row in weekdays
            ],
            "is_active": schedule.is_active,
        })

    return result
# SMARTATTENDANCE_AUTH_MIDDLEWARE_V1
# All dashboard and API endpoints require an authenticated session,
# except the login page and the minimal health endpoint.

from starlette.responses import JSONResponse as AuthJSONResponse
from starlette.responses import RedirectResponse as AuthRedirectResponse

from src.auth_web import router as auth_router, COOKIE_NAME
from src.auth_service import get_session_user, has_permission

app.include_router(auth_router)

# Session factory is replaceable in integration tests.
app.state.session_factory = SessionLocal


@app.middleware("http")
async def enforce_authentication(request, call_next):
    path = request.url.path

    public_paths = {
        "/login",
        "/health",
        "/favicon.ico",
    }

    if path in public_paths:
        response = await call_next(request)

    else:
        token = request.cookies.get(COOKIE_NAME)
        session_factory = request.app.state.session_factory

        user_context = None
        permission_denied = False

        permission_by_path = {
            "/": "dashboard.read",
            "/api/me": "dashboard.read",
            "/api/employees": "employees.read",
            "/api/overview": "attendance.read",
            "/api/schedules": "attendance.read",
        }

        required_permission = permission_by_path.get(path)

        if path == "/api/employees" and request.method != "GET":
            required_permission = "employees.manage"
        elif path.startswith("/api/employees/"):
            required_permission = "employees.manage"
        elif path.startswith("/api/admin/users"):
            required_permission = "users.manage"
        elif path.startswith("/api/admin/audit"):
            required_permission = "audit.read"
        elif path.startswith("/api/attendance/"):
            required_permission = "attendance.read"

        with session_factory() as auth_db:
            user = get_session_user(auth_db, token)

            if user is not None:
                if (
                    required_permission is not None
                    and not has_permission(user, required_permission)
                ):
                    permission_denied = True
                else:
                    user_context = {
                        "id": user.id,
                        "username": user.username,
                        "full_name": user.full_name,
                        "role": user.role,
                    }

        if user_context is None and not permission_denied:
            if path.startswith("/api/"):
                response = AuthJSONResponse(
                    {"detail": "Authentication required."},
                    status_code=401,
                )
            else:
                response = AuthRedirectResponse(
                    "/login",
                    status_code=303,
                )

        elif permission_denied:
            response = AuthJSONResponse(
                {"detail": "Insufficient permissions."},
                status_code=403,
            )

        else:
            request.state.auth_user = user_context
            response = await call_next(request)

    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["X-Frame-Options"] = "DENY"
    response.headers["Referrer-Policy"] = "strict-origin-when-cross-origin"
    response.headers["Cache-Control"] = "no-store"

    return response

from src.admin_routes import router as admin_management_router
app.include_router(admin_management_router)
from src.employee_routes import router as employee_management_router
app.include_router(employee_management_router)
from src.face_enrollment_routes import router as face_enrollment_router
app.include_router(face_enrollment_router)