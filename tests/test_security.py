"""HTTP protection (security.py), session invalidation and sign-in rate limits."""
import re
from io import BytesIO
from pathlib import Path

import pytest

from app import make_reset_token
from conftest import _make_app, create_user, login
from models import AuthAttempt, User
from security import MAX_REQUEST_BYTES

TEMPLATES = Path(__file__).resolve().parent.parent / "templates"


# --- headers -------------------------------------------------------------------------------

def test_pages_send_security_headers(client):
    resp = client.get("/login")
    h = resp.headers
    assert h["X-Content-Type-Options"] == "nosniff"
    assert h["X-Frame-Options"] == "DENY"
    assert h["Referrer-Policy"] == "same-origin"
    csp = h["Content-Security-Policy"]
    assert "frame-ancestors 'none'" in csp
    assert "object-src 'none'" in csp
    assert "unsafe-eval" not in csp
    assert "unsafe-inline" not in csp  # no inline styles or handlers anywhere
    assert "https:" not in csp  # nothing is loaded from other sites
    assert "Strict-Transport-Security" not in h  # only with FORCE_HTTPS


def test_inline_scripts_carry_the_nonce_from_the_policy(client):
    resp = client.get("/login")
    nonce = re.search(r"'nonce-([^']+)'", resp.headers["Content-Security-Policy"]).group(1)
    page = resp.get_data(as_text=True)
    scripts = re.findall(r"<script(?![^>]*application/json)([^>]*)>", page)
    assert scripts
    assert all(f'nonce="{nonce}"' in attrs for attrs in scripts)


def test_nonce_changes_on_every_response(client):
    first = client.get("/login").headers["Content-Security-Policy"]
    second = client.get("/login").headers["Content-Security-Policy"]
    assert first != second


def test_templates_have_no_inline_event_handlers_or_unnonced_scripts():
    for path in TEMPLATES.glob("*.html"):
        text = path.read_text(encoding="utf-8")
        assert not re.search(r"\son[a-z]+=\"", text), f"inline handler in {path.name}"
        for attrs in re.findall(r"<script([^>]*)>", text):
            assert "application/json" in attrs or "csp_nonce" in attrs, f"script without nonce in {path.name}"


def test_pages_have_no_inline_styles_or_outside_resources():
    # Emails are not pages: mail clients need inline styles and the CSP does not apply to them.
    for path in TEMPLATES.glob("*.html"):
        text = path.read_text(encoding="utf-8")
        assert not re.search(r"\sstyle=\"", text), f"style attribute in {path.name}"
        assert "<style" not in text, f"<style> block in {path.name}"
        assert not re.search(r"(src|href)=\"https?://", text), f"outside resource in {path.name}"


def test_force_https_redirects_and_marks_cookies_secure(tmp_path):
    app = _make_app(tmp_path, FORCE_HTTPS=True)
    client = app.test_client()
    resp = client.get("/login")
    assert resp.status_code == 308
    assert resp.headers["Location"].startswith("https://")

    with app.app_context():
        create_user("a@a.test")
    resp = client.post("/login", data={"email": "a@a.test", "password": "secret123"}, base_url="https://localhost")
    assert "max-age=31536000" in resp.headers["Strict-Transport-Security"]
    cookies = resp.headers.getlist("Set-Cookie")
    assert cookies and all("Secure" in c and "HttpOnly" in c for c in cookies)


def test_cookies_are_httponly_and_samesite(app, client):
    with app.app_context():
        create_user("a@a.test")
    cookies = login(client, "a@a.test").headers.getlist("Set-Cookie")
    assert cookies and all("HttpOnly" in c and "SameSite=Lax" in c for c in cookies)


def test_oversized_request_is_refused_before_it_is_read(app, client):
    import ml_inference

    ml_inference.register_photo_model(lambda image, k: [])
    with app.app_context():
        create_user("a@a.test")
    login(client, "a@a.test")
    big = BytesIO(b"\0" * (MAX_REQUEST_BYTES + 1))
    resp = client.post("/api/food/photo", data={"photo": (big, "x.jpg", "image/jpeg")},
                       content_type="multipart/form-data")
    ml_inference.register_photo_model(None)
    assert resp.status_code == 413
    assert "too large" in resp.get_json()["error"]


# --- sessions ------------------------------------------------------------------------------

def test_changing_the_password_signs_out_other_devices(app):
    with app.app_context():
        create_user("a@a.test")
    phone, laptop = app.test_client(), app.test_client()
    login(phone, "a@a.test")
    login(laptop, "a@a.test")

    resp = phone.post("/account/password", data={"current_password": "secret123", "new_password": "brand-new-pass"})
    assert resp.status_code == 302

    assert phone.get("/dashboard").status_code == 200  # the device that changed it stays signed in
    resp = laptop.get("/dashboard")
    assert resp.status_code == 302 and "/login" in resp.headers["Location"]


def test_stolen_remember_cookie_stops_working_after_a_password_reset(app):
    with app.app_context():
        create_user("a@a.test")
    thief = app.test_client()
    login(thief, "a@a.test")
    remember = thief.get_cookie("remember_token").value
    thief.delete_cookie("session")
    assert thief.get("/dashboard").status_code == 200  # the remember cookie alone signs in

    with app.app_context():
        token = make_reset_token(User.query.filter_by(email="a@a.test").first())
    app.test_client().post(f"/password/reset/{token}", data={"new_password": "brand-new-pass"})

    thief = app.test_client()
    thief.set_cookie("remember_token", remember)
    resp = thief.get("/dashboard")
    assert resp.status_code == 302 and "/login" in resp.headers["Location"]


def test_session_cookie_from_before_session_versions_is_ignored(app, client):
    with app.app_context():
        uid = create_user("a@a.test").id
    with client.session_transaction() as sess:
        sess["_user_id"] = str(uid)  # the old format: the id alone
    resp = client.get("/dashboard")
    assert resp.status_code == 302 and "/login" in resp.headers["Location"]


# --- sign-in limits ------------------------------------------------------------------------

def _try(client, email, password="wrong", ip="10.0.0.1"):
    return client.post("/login", data={"email": email, "password": password},
                       environ_base={"REMOTE_ADDR": ip})


def test_guessing_from_one_device_does_not_lock_the_owner_out(app, client):
    with app.app_context():
        create_user("a@a.test")
    for _ in range(5):
        _try(client, "a@a.test", ip="10.0.0.66")
    assert _try(client, "a@a.test", "secret123", ip="10.0.0.66").status_code == 401  # attacker blocked
    owner = app.test_client()
    assert _try(owner, "a@a.test", "secret123", ip="10.0.0.7").status_code == 302  # owner signs in


def test_password_spraying_from_one_address_is_blocked(app, client):
    from app import LOGIN_IP_LIMIT

    with app.app_context():
        create_user("victim@a.test")
    for n in range(LOGIN_IP_LIMIT):
        _try(client, f"user{n}@a.test", ip="10.0.0.66")
    resp = _try(client, "victim@a.test", "secret123", ip="10.0.0.66")
    assert resp.status_code == 401
    assert "Too many attempts" in resp.get_data(as_text=True)


def test_guessing_one_account_from_many_addresses_is_blocked(app, client):
    from app import LOGIN_EMAIL_LIMIT

    with app.app_context():
        create_user("a@a.test")
    for n in range(LOGIN_EMAIL_LIMIT):
        _try(client, "a@a.test", ip=f"10.1.{n // 250}.{n % 250}")
    assert _try(client, "a@a.test", "secret123", ip="10.9.9.9").status_code == 401


def test_attempts_are_stored_in_the_database(app, client):
    _try(client, "a@a.test")
    with app.app_context():
        keys = {a.key for a in AuthAttempt.query.all()}
    assert keys == {"login:a@a.test:10.0.0.1", "login-ip:10.0.0.1", "login-email:a@a.test"}


@pytest.mark.parametrize("path", ["/login", "/register", "/password/forgot"])
def test_auth_pages_are_framing_protected(client, path):
    assert client.get(path).headers["X-Frame-Options"] == "DENY"


# --- learning who has an account -----------------------------------------------------------

def test_unknown_email_costs_the_same_password_check_as_a_wrong_password(app, client, monkeypatch):
    import app as app_module

    calls = []
    real = app_module.check_password_hash
    monkeypatch.setattr(app_module, "check_password_hash", lambda h, p: calls.append(h) or real(h, p))
    with app.app_context():
        create_user("a@a.test")
    _try(client, "a@a.test")
    _try(client, "nobody@a.test")
    assert len(calls) == 2  # one hash check each, so both answers take as long


def _sign_up(client, email, ip="10.0.0.5"):
    return client.post("/register", data={
        "email": email, "password": "secret123", "role": "trainer", "consent": "1",
    }, environ_base={"REMOTE_ADDR": ip})


def test_probing_emails_at_sign_up_is_limited(app, client):
    from app import REGISTER_EXISTS_LIMIT

    with app.app_context():
        for n in range(REGISTER_EXISTS_LIMIT + 1):
            create_user(f"u{n}@a.test")
    for n in range(REGISTER_EXISTS_LIMIT):
        assert "already exists" in _sign_up(client, f"u{n}@a.test").get_data(as_text=True)
    page = _sign_up(client, f"u{REGISTER_EXISTS_LIMIT}@a.test").get_data(as_text=True)
    assert "already exists" not in page
    assert "Too many attempts from this network" in page
    # another network is not affected
    assert "already exists" in _sign_up(app.test_client(), "u0@a.test", ip="10.0.0.9").get_data(as_text=True)


def test_accounts_per_network_are_limited(app):
    from app import REGISTER_LIMIT

    for n in range(REGISTER_LIMIT):
        assert _sign_up(app.test_client(), f"new{n}@a.test").status_code == 302
    resp = _sign_up(app.test_client(), "one-more@a.test")
    assert resp.status_code == 400
    with app.app_context():
        assert User.query.filter_by(email="one-more@a.test").first() is None


def test_reset_requests_from_one_network_are_limited(app, client):
    from app import RESET_IP_LIMIT

    for n in range(RESET_IP_LIMIT):
        client.post("/password/forgot", data={"email": f"u{n}@a.test"}, environ_base={"REMOTE_ADDR": "10.0.0.66"})
    resp = client.post("/password/forgot", data={"email": "last@a.test"}, environ_base={"REMOTE_ADDR": "10.0.0.66"})
    assert resp.status_code == 400
    assert "Too many attempts" in resp.get_data(as_text=True)


# --- signing out ---------------------------------------------------------------------------

def test_sign_out_is_a_post(app, client):
    with app.app_context():
        create_user("a@a.test")
    login(client, "a@a.test")
    assert client.get("/logout").status_code == 405  # a link or <img> elsewhere cannot sign you out
    assert client.get("/dashboard").status_code == 200
    resp = client.post("/logout")
    assert resp.status_code == 302 and "/login" in resp.headers["Location"]
    assert client.get("/dashboard").status_code == 302


def test_sign_out_needs_the_csrf_token(csrf_app):
    with csrf_app.app_context():
        create_user("a@a.test")
    client = csrf_app.test_client()
    page = client.get("/login").get_data(as_text=True)
    token = re.search(r'name="csrf_token" value="([^"]+)"', page).group(1)
    client.post("/login", data={"email": "a@a.test", "password": "secret123", "csrf_token": token})
    client.post("/logout")  # no token: refused
    assert client.get("/dashboard").status_code == 200


def test_sign_out_forms_carry_the_csrf_token(app, client):
    with app.app_context():
        create_user("a@a.test")
    login(client, "a@a.test")
    page = client.get("/profile").get_data(as_text=True)
    form = re.search(r'<form method="post" action="/logout">(.*?)</form>', page, re.S).group(1)
    assert 'name="csrf_token"' in form
