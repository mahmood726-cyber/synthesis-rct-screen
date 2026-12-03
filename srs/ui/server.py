"""Local HTTP server for the adjudication UI (standard library only, 127.0.0.1 only).

Defences: bound to loopback; Host header must be the loopback address (DNS-rebinding);
POSTs must be application/json and same-origin (no simple cross-site form posts);
strict CSP; the page builds every user-supplied string with textContent, never innerHTML.
The pipeline configuration (frozen gate thresholds, config sha256s) is fixed at server start
from the command line; no endpoint can change it.
"""
from __future__ import annotations

import base64
import binascii
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from importlib import resources
from pathlib import Path
from urllib.parse import urlparse

from srs.ui.project import Project

MAX_BODY = 60 * 1024 * 1024
CSP = ("default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; connect-src 'self'; "
       "img-src 'self' data:; form-action 'none'; frame-ancestors 'none'; base-uri 'none'")
EXPORT_FILES = {"csv": ("screened.csv", "text/csv; charset=utf-8"),
                "ris": ("screened.ris", "application/x-research-info-systems; charset=utf-8"),
                "log": ("decision_log.jsonl", "application/x-ndjson; charset=utf-8"),
                "declaration": ("ai_use_declaration.md", "text/markdown; charset=utf-8"),
                "signoffs": ("signoffs.json", "application/json; charset=utf-8")}


def page_html() -> str:
    return resources.files("srs.ui").joinpath("page.html").read_text(encoding="utf-8")


def _b64(s: str) -> bytes:
    try:
        return base64.b64decode(s or "", validate=True)
    except (binascii.Error, ValueError) as e:
        raise ValueError("file data is not valid base64") from e


def make_handler(project: Project):
    class Handler(BaseHTTPRequestHandler):
        server_version = "SRS-UI"
        sys_version = ""

        def log_message(self, fmt, *args):  # keep the console quiet; the decision log is the record
            pass

        # -------------------------------------------------------- helpers
        def _allowed_hosts(self):
            port = self.server.server_address[1]
            return {f"127.0.0.1:{port}", f"localhost:{port}"}

        def _send(self, code: int, body: bytes, ctype: str, extra: dict | None = None):
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("X-Frame-Options", "DENY")
            self.send_header("Referrer-Policy", "no-referrer")
            self.send_header("Content-Security-Policy", CSP)
            for k, v in (extra or {}).items():
                self.send_header(k, v)
            self.end_headers()
            if self.command != "HEAD":
                self.wfile.write(body)

        def _json(self, code: int, obj):
            self._send(code, json.dumps(obj, ensure_ascii=False, default=str).encode("utf-8"),
                       "application/json; charset=utf-8")

        def _host_ok(self) -> bool:
            if self.headers.get("Host", "") not in self._allowed_hosts():
                self._json(403, {"error": "bad Host header"})
                return False
            return True

        # -------------------------------------------------------- GET
        def do_GET(self):
            if not self._host_ok():
                return
            path = urlparse(self.path).path
            try:
                if path == "/":
                    return self._send(200, page_html().encode("utf-8"), "text/html; charset=utf-8")
                if path == "/api/state":
                    return self._json(200, project.summary())
                if path == "/api/queue":
                    return self._json(200, project.queue())
                if path == "/api/audit":
                    return self._json(200, project.audit_info())
                if path.startswith("/api/export/"):
                    kind = path.rsplit("/", 1)[1]
                    if kind not in EXPORT_FILES:
                        return self._json(404, {"error": "unknown export"})
                    fname, ctype = EXPORT_FILES[kind]
                    p = project.dir / "exports" / fname
                    if not p.exists():
                        return self._json(404, {"error": "run the export first"})
                    return self._send(200, p.read_bytes(), ctype,
                                      {"Content-Disposition": f'attachment; filename="{fname}"'})
                return self._json(404, {"error": "not found"})
            except Exception as e:  # noqa: BLE001
                return self._json(500, {"error": f"{type(e).__name__}: {e}"})

        # -------------------------------------------------------- POST
        def do_POST(self):
            if not self._host_ok():
                return
            ctype = self.headers.get("Content-Type", "").split(";")[0].strip().lower()
            if ctype != "application/json":
                return self._json(415, {"error": "POST must be application/json"})
            origin = self.headers.get("Origin")
            if origin and urlparse(origin).netloc not in self._allowed_hosts():
                return self._json(403, {"error": "cross-origin request refused"})
            try:
                n = int(self.headers.get("Content-Length", "0"))
            except ValueError:
                return self._json(400, {"error": "bad Content-Length"})
            if n > MAX_BODY:
                return self._json(413, {"error": "upload too large"})
            try:
                body = json.loads(self.rfile.read(n).decode("utf-8") or "{}")
                if not isinstance(body, dict):
                    raise ValueError("body must be a JSON object")
            except (ValueError, UnicodeDecodeError) as e:
                return self._json(400, {"error": f"bad JSON: {e}"})
            route = urlparse(self.path).path
            try:
                result = self._dispatch(route, body)
            except PermissionError as e:
                return self._json(409, {"error": str(e)})
            except (ValueError, KeyError, TypeError) as e:
                return self._json(400, {"error": str(e)})
            except Exception as e:  # noqa: BLE001
                return self._json(500, {"error": f"{type(e).__name__}: {e}"})
            if result is None:
                return self._json(404, {"error": "not found"})
            return self._json(200, result)

        def _dispatch(self, route: str, b: dict):
            p = project
            if route == "/api/upload":
                return p.upload(str(b.get("filename", "")), _b64(b.get("data_b64")), str(b.get("mapping", "")))
            if route == "/api/criteria":
                return p.set_criteria(b)
            if route == "/api/run":
                return p.start_run(background=True)
            if route == "/api/adjudicate":
                return p.adjudicate(str(b["record_id"]), str(b["label"]), str(b.get("actor", "")),
                                    str(b.get("note", "")))
            if route == "/api/prior":
                return p.add_prior(str(b.get("filename", "")), _b64(b.get("data_b64")), str(b.get("mapping", "")))
            if route == "/api/prior/finish":
                return p.finish_prior(str(b.get("actor", "")), bool(b.get("skipped")), str(b.get("note", "")))
            if route == "/api/audit/start":
                return p.start_audit(str(b.get("auditor", "")), int(b.get("n", 20)))
            if route == "/api/audit/decide":
                return p.audit_decide(str(b["record_id"]), str(b["label"]), str(b.get("actor", "")))
            if route == "/api/escalate":
                return p.escalate(str(b.get("actor", "")))
            if route == "/api/signoff":
                return p.signoff(str(b.get("name", "")), str(b.get("role", "reviewer")))
            if route == "/api/export":
                return p.export()
            return None

    return Handler


def make_server(project_dir, port: int = 8765, *, fake_pipeline: bool = False, pipeline_settings=None):
    project = Project(Path(project_dir), fake_pipeline=fake_pipeline, pipeline_settings=pipeline_settings)
    httpd = ThreadingHTTPServer(("127.0.0.1", port), make_handler(project))
    httpd.daemon_threads = True
    httpd.project = project
    return httpd


def serve_in_thread(project_dir, port: int = 0, **kw):
    httpd = make_server(project_dir, port, **kw)
    t = threading.Thread(target=httpd.serve_forever, daemon=True)
    t.start()
    return httpd
