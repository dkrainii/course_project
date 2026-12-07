"""HTTP-level protection: security headers with a Content-Security-Policy, cookie flags, HTTPS, body size.

Settings come from the environment (see .env.example):
  FORCE_HTTPS=1          redirect http -> https, Secure cookies, HSTS (turn on in production behind HTTPS)
  TRUSTED_PROXY_COUNT=1  number of reverse proxies in front of the app (Render, Nginx, ...), so the client
                         IP and scheme come from X-Forwarded-For / X-Forwarded-Proto. 0 = no proxy.
"""
import os
import secrets
from datetime import timedelta

from flask import Flask, g, jsonify, redirect, request
from flask_babel import gettext as _
from werkzeug.middleware.proxy_fix import ProxyFix

from ml_inference import PHOTO_MAX_BYTES

# The largest legitimate request is a food photo; anything bigger is refused before it is read.
MAX_REQUEST_BYTES = PHOTO_MAX_BYTES + 1024 * 1024
REMEMBER_DAYS = 30

# Scripts and styles the pages load from CDNs (the service worker also fetches them for the offline cache).
CDN_ORIGINS = ("https://cdn.tailwindcss.com", "https://cdn.jsdelivr.net")


def _env_flag(name: str) -> bool:
    return os.environ.get(name, "").strip().lower() in {"1", "true", "yes", "on"}


def content_security_policy(nonce: str) -> str:
    cdn = " ".join(CDN_ORIGINS)
    directives = {
        "default-src": "'self'",
        # Inline <script> blocks carry the per-request nonce; inline event handlers are not allowed.
        "script-src": f"'self' 'nonce-{nonce}' {cdn}",
        # The Tailwind CDN builds its stylesheet in the browser and injects it as an inline <style>.
        "style-src": "'self' 'unsafe-inline'",
        "img-src": "'self' data: blob:",
        "font-src": "'self'",
        "connect-src": f"'self' {cdn}",
        "media-src": "'self' blob:",
        "worker-src": "'self'",
        "manifest-src": "'self'",
        "object-src": "'none'",
        "base-uri": "'self'",
        "form-action": "'self'",
        "frame-ancestors": "'none'",
    }
    return "; ".join(f"{name} {value}" for name, value in directives.items())


def init_security(app: Flask) -> None:
    force_https = bool(app.config.setdefault("FORCE_HTTPS", _env_flag("FORCE_HTTPS")))
    proxies = int(os.environ.get("TRUSTED_PROXY_COUNT", "0") or 0)
    if proxies > 0:
        app.wsgi_app = ProxyFix(app.wsgi_app, x_for=proxies, x_proto=proxies, x_host=proxies)

    app.config.update(
        MAX_CONTENT_LENGTH=MAX_REQUEST_BYTES,
        SESSION_COOKIE_HTTPONLY=True,
        SESSION_COOKIE_SAMESITE="Lax",
        SESSION_COOKIE_SECURE=force_https,
        REMEMBER_COOKIE_HTTPONLY=True,
        REMEMBER_COOKIE_SAMESITE="Lax",
        REMEMBER_COOKIE_SECURE=force_https,
        REMEMBER_COOKIE_DURATION=timedelta(days=REMEMBER_DAYS),
    )

    @app.before_request
    def _https_and_nonce():
        g.csp_nonce = secrets.token_urlsafe(16)
        if app.config["FORCE_HTTPS"] and not request.is_secure:
            return redirect(request.url.replace("http://", "https://", 1), code=308)
        return None

    @app.context_processor
    def _nonce():
        return {"csp_nonce": g.get("csp_nonce", "")}

    @app.after_request
    def _security_headers(response):
        headers = response.headers
        headers.setdefault("Content-Security-Policy", content_security_policy(g.get("csp_nonce", "")))
        headers.setdefault("X-Content-Type-Options", "nosniff")
        headers.setdefault("X-Frame-Options", "DENY")
        # Pages such as /password/reset/<token> and /join/<code> must not leak their URL to CDNs.
        headers.setdefault("Referrer-Policy", "same-origin")
        headers.setdefault("Permissions-Policy", "camera=(self), microphone=(), geolocation=(), payment=()")
        headers.setdefault("Cross-Origin-Opener-Policy", "same-origin")
        if app.config["FORCE_HTTPS"]:
            headers.setdefault("Strict-Transport-Security", "max-age=31536000; includeSubDomains")
        return response

    @app.errorhandler(413)
    def _too_large(_exc):
        message = _("The photo is too large (8 MB at most).")  # photos are the only uploads
        if request.path.startswith("/api/") or request.accept_mimetypes.best == "application/json":
            return jsonify(error=message), 413
        return message, 413
