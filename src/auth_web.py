from collections import defaultdict, deque
from threading import Lock
from time import monotonic
from urllib.parse import urlsplit

from fastapi import APIRouter, Depends, Form, Request
from fastapi.responses import HTMLResponse, RedirectResponse
from sqlalchemy.orm import Session

from src.database import SessionLocal
from src.auth_service import (
    authenticate,
    create_session,
    revoke_session,
    SESSION_LIFETIME,
)


COOKIE_NAME = "smartattendance_session"

router = APIRouter(tags=["Authentication"])

_failed_attempts = defaultdict(deque)
_attempts_lock = Lock()
MAX_FAILED_ATTEMPTS = 5
RATE_WINDOW_SECONDS = 300


LOGIN_HTML = """
<!DOCTYPE html>
<html lang="ar" dir="rtl">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>SmartAttendanceAI | تسجيل الدخول</title>
<style>
:root {
    color-scheme: light;
    --blue:#2764d8; --blue-dark:#1748a5; --ink:#17243b;
    --muted:#738198; --border:#e4ebf4; --surface:#fff;
}
* { box-sizing:border-box; }
body {
    margin:0; min-height:100vh; display:grid; place-items:center;
    padding:22px; color:var(--ink);
    background:radial-gradient(circle at 15% 15%, #e5efff 0, transparent 32%),
               radial-gradient(circle at 85% 85%, #e4f7f5 0, transparent 34%), #f4f7fb;
    font-family:"Segoe UI",Tahoma,Arial,sans-serif;
}
.card {
    width:min(440px,100%); padding:38px 36px 30px;
    background:var(--surface); border:1px solid var(--border);
    border-radius:22px; box-shadow:0 20px 60px rgba(24,48,86,.11);
}
.brand-row { display:flex; align-items:center; gap:13px; margin-bottom:20px; }
.brand-mark {
    width:48px;height:48px;border-radius:15px;display:grid;place-items:center;
    color:#fff;background:linear-gradient(145deg,#3478ed,#164cae);
    box-shadow:0 7px 16px rgba(39,100,216,.22);font-size:23px;font-weight:800;
}
h1 { font-size:25px; line-height:1.2; margin:0; letter-spacing:-.4px; }
h1 span { color:var(--blue); }
.subtitle { color:var(--muted); font-size:13px; margin:0 0 27px; }
label { display:block; font-size:13px; font-weight:700; margin:18px 0 8px; color:#43536b; }
input {
    width:100%; padding:13px 14px; border-radius:10px;
    border:1px solid #dce4ef; background:#fbfcfe; color:var(--ink);
    font-size:14px; outline:none; transition:border .15s,box-shadow .15s;
}
input:focus { border-color:#83aaf0; box-shadow:0 0 0 4px rgba(39,100,216,.10); }
button {
    width:100%; padding:13px; border:0; border-radius:10px;
    background:var(--blue); color:white; font-weight:800; font-size:14px;
    cursor:pointer; margin-top:25px; box-shadow:0 7px 15px rgba(39,100,216,.17);
}
button:hover { background:var(--blue-dark); }
.error { background:#fff0f1; border:1px solid #ffdadd; color:#bd3d4c; padding:12px; border-radius:9px; font-size:12px; }
.footer { color:#91a0b4; font-size:11px; text-align:center; margin-top:24px; }
</style>
</head>
<body>
<div class="card">
    <div class="brand-row">
        <div class="brand-mark">✓</div>
        <div><h1>SmartAttendance<span>AI</span></h1></div>
    </div>
    <div class="subtitle">نظام إدارة حضور الموظفين والموارد البشرية</div>

    <div id="error" class="error" hidden>
        اسم المستخدم أو كلمة المرور غير صحيحة.
    </div>

    <form method="post" action="/login">
        <label for="username">اسم المستخدم</label>
        <input
            id="username"
            name="username"
            type="text"
            maxlength="80"
            autocomplete="username"
            required
            autofocus
        >

        <label for="password">كلمة المرور</label>
        <input
            id="password"
            name="password"
            type="password"
            autocomplete="current-password"
            required
        >

        <button type="submit">تسجيل الدخول</button>
    </form>

    <div class="footer">
        SmartAttendanceAI — النسخة المحلية
    </div>
</div>

<script>
if (new URLSearchParams(location.search).get("error") === "1") {
    document.getElementById("error").hidden = false;
}
</script>
</body>
</html>
"""


def get_auth_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()


def _same_origin(request: Request) -> bool:
    origin = request.headers.get("origin")

    # SameSite=Strict is also applied to the session cookie.
    if not origin:
        return True

    parsed = urlsplit(origin)

    return (
        parsed.scheme.lower() == request.url.scheme.lower()
        and parsed.netloc.lower() == request.url.netloc.lower()
    )


def _rate_key(request: Request, username: str) -> str:
    host = request.client.host if request.client else "unknown"
    return f"{host}:{username.strip().lower()}"


def _is_rate_limited(key: str) -> tuple[bool, int]:
    now = monotonic()

    with _attempts_lock:
        attempts = _failed_attempts[key]

        while attempts and now - attempts[0] >= RATE_WINDOW_SECONDS:
            attempts.popleft()

        if len(attempts) >= MAX_FAILED_ATTEMPTS:
            retry = int(
                RATE_WINDOW_SECONDS - (now - attempts[0])
            ) + 1
            return True, max(retry, 1)

        return False, 0


def _record_failure(key: str):
    now = monotonic()

    with _attempts_lock:
        attempts = _failed_attempts[key]

        while attempts and now - attempts[0] >= RATE_WINDOW_SECONDS:
            attempts.popleft()

        attempts.append(now)


def _clear_failures(key: str):
    with _attempts_lock:
        _failed_attempts.pop(key, None)


@router.get("/login", response_class=HTMLResponse)
def login_page():
    return LOGIN_HTML


@router.post("/login")
def login(
    request: Request,
    username: str = Form(..., max_length=80),
    password: str = Form(..., max_length=1024),
    db: Session = Depends(get_auth_db),
):
    if not _same_origin(request):
        return HTMLResponse("Invalid request origin.", status_code=403)

    key = _rate_key(request, username)
    limited, retry_after = _is_rate_limited(key)

    if limited:
        response = HTMLResponse(
            "Too many failed attempts. Try again later.",
            status_code=429,
        )
        response.headers["Retry-After"] = str(retry_after)
        return response

    user = authenticate(db, username, password)

    if user is None:
        _record_failure(key)

        return RedirectResponse(
            "/login?error=1",
            status_code=303,
        )

    try:
        token, _session = create_session(db, user)
        db.commit()

    except Exception:
        db.rollback()
        raise

    _clear_failures(key)

    response = RedirectResponse("/", status_code=303)

    response.set_cookie(
        key=COOKIE_NAME,
        value=token,
        max_age=int(SESSION_LIFETIME.total_seconds()),
        httponly=True,
        secure=request.url.scheme == "https",
        samesite="strict",
        path="/",
    )

    response.headers["Cache-Control"] = "no-store"

    return response


@router.post("/logout")
def logout(
    request: Request,
    db: Session = Depends(get_auth_db),
):
    if not _same_origin(request):
        return HTMLResponse("Invalid request origin.", status_code=403)

    token = request.cookies.get(COOKIE_NAME)

    try:
        revoke_session(db, token)
        db.commit()
    except Exception:
        db.rollback()
        raise

    response = RedirectResponse("/login", status_code=303)

    response.delete_cookie(
        key=COOKIE_NAME,
        path="/",
        httponly=True,
        secure=request.url.scheme == "https",
        samesite="strict",
    )

    response.headers["Cache-Control"] = "no-store"

    return response


@router.get("/api/me")
def current_user(request: Request):
    return request.state.auth_user