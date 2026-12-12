#!/usr/bin/env python3
# =========================================================
# SPOK Dashboard Server v5.1
# Server HTTP statis + endpoint POST /api/stop untuk remote stop training
# ---------------------------------------------------------
# FIX v5.1:
#  * log_message tidak lagi melakukan operasi `in` pada args[0]
#    (args[0] bisa berupa HTTPStatus enum saat log_error -> TypeError).
#  * log_error disupresi untuk training_stats.json & favicon.ico
#    (mencegah spam 404/200 tiap 500ms saat polling & favicon request).
#  * do_GET/do_HEAD short-circuit /favicon.ico -> 204 No Content.
#  * Server threading + allow_reuse_address (tidak blokir, port bisa reuse).
#  * do_POST dibungkus try/except (kesalahan tulis flag tidak menjatuhkan handler).
# =========================================================

import http.server
import socketserver
import json
import os
import sys

PORT = 8080
STOP_FLAG_PATH = "stop_training.flag"
SERVE_DIR = "."

# Kata yang log-nya dibungkam (noise polling / asset opsional)
QUIET_PATHS = ("training_stats.json", "spok_ckpt.json", "favicon.ico")

def _is_quiet(path):
    if not path:
        return False
    return any(q in path for q in QUIET_PATHS)


class DashboardHandler(http.server.SimpleHTTPRequestHandler):
    """
    Handler khusus dashboard:
      - GET/HEAD : serve file statis; /favicon.ico -> 204 (tanpa 404 spam)
      - POST     : /api/stop -> tulis STOP_FLAG_PATH
      - OPTIONS  : CORS preflight
    Logging: polling training_stats.json & favicon dibungkam.
    """

    def __init__(self, *args, **kwargs):
        kwargs.setdefault("directory", SERVE_DIR)
        super().__init__(*args, **kwargs)

    # ---------------- GET / HEAD ----------------
    def do_GET(self):
        if self.path.startswith("/favicon.ico"):
            self._send_no_content()
            return
        super().do_GET()

    def do_HEAD(self):
        if self.path.startswith("/favicon.ico"):
            self._send_no_content()
            return
        super().do_HEAD()

    def _send_no_content(self):
        self.send_response(204)
        self.send_header("Content-Length", "0")
        self.end_headers()

    # ---------------- POST ----------------
    def do_POST(self):
        if self.path == "/api/stop":
            try:
                content_length = int(self.headers.get("Content-Length", 0) or 0)
                body = self.rfile.read(content_length) if content_length > 0 else b""

                reason = "target"
                if body:
                    try:
                        payload = json.loads(body.decode("utf-8"))
                        if isinstance(payload, dict) and payload.get("reason"):
                            reason = str(payload["reason"])[:64]
                    except Exception:
                        pass  # body bukan JSON -> abaikan, tetap tulis flag

                with open(STOP_FLAG_PATH, "w") as f:
                    f.write(reason)

                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Access-Control-Allow-Origin", "*")
                self.end_headers()
                resp = json.dumps({"status": "ok", "reason": reason,
                                   "flag": STOP_FLAG_PATH})
                self.wfile.write(resp.encode("utf-8"))
                print(f"[SERVER] Stop flag created: {STOP_FLAG_PATH} (reason={reason})")

            except Exception as e:
                # Jangan biarkan exception lolos -> traceback spam
                try:
                    self.send_response(500)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Access-Control-Allow-Origin", "*")
                    self.end_headers()
                    self.wfile.write(json.dumps({"status": "error",
                                                 "message": str(e)}).encode("utf-8"))
                except Exception:
                    pass
                print(f"[SERVER] ERROR membuat stop flag: {e}", file=sys.stderr)
        else:
            try:
                self.send_error(404, "Not found")
            except Exception:
                pass

    # ---------------- OPTIONS (CORS preflight) ----------------
    def do_OPTIONS(self):
        self.send_response(204)
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "POST, OPTIONS, GET, HEAD")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")
        self.end_headers()

    # ---------------- LOGGING AMAN ----------------
    def log_message(self, format, *args):
        # Build pesan dengan aman: format % args, fallback jika tipe tak cocok.
        try:
            msg = format % args
        except (TypeError, ValueError):
            msg = format + " " + " ".join(repr(a) for a in args)

        # Bungkam noise polling stats (request sukses maupun error ringan)
        if "training_stats.json" in msg:
            return

        sys.stderr.write("%s - - [%s] %s\n" % (
            self.address_string(),
            self.log_date_time_string(),
            msg.rstrip("\n"),
        ))

    def log_error(self, code, message=None):
        # log_error DIPANGGIL oleh send_error; path asli ada di self.path.
        # Supresi spam untuk stats (404 sebelum training) & favicon.
        if _is_quiet(getattr(self, "path", "")):
            return
        super().log_error(code, message)

    def log_request(self, code="-", size="-"):
        # Pastikan requestline ikut diperiksa (untuk kasus path di args lain)
        if _is_quiet(getattr(self, "path", "")):
            return
        super().log_request(code, size)


class ReusableThreadingServer(socketserver.ThreadingTCPServer):
    allow_reuse_address = True   # hindari "Address already in use" saat restart
    daemon_threads = True        # thread pembantu mati bersama proses utama


def main():
    # Bersihkan flag basi saat server start
    if os.path.exists(STOP_FLAG_PATH):
        os.remove(STOP_FLAG_PATH)
        print(f"[SERVER] Removed stale {STOP_FLAG_PATH}")

    print("=" * 60)
    print("SPOK Training Dashboard v5.1")
    print("=" * 60)
    print(f"Server      : http://localhost:{PORT}/dashboard.html")
    print(f"Stop endpoint: POST http://localhost:{PORT}/api/stop")
    print(f"Flag        : {STOP_FLAG_PATH}")
    print("=" * 60)
    print("\nCara pakai:")
    print(f"  1. Buka browser: http://localhost:{PORT}/dashboard.html")
    print("  2. Di terminal lain, jalankan: ./spok_native")
    print("  3. Dashboard auto-update; target yang tersentuh mengirim stop\n")

    try:
        with ReusableThreadingServer(("", PORT), DashboardHandler) as httpd:
            print(f"[SERVER] Listening on port {PORT} (threading, reuse_address)")
            httpd.serve_forever()
    except KeyboardInterrupt:
        print("\n[SERVER] Shutting down...")
        if os.path.exists(STOP_FLAG_PATH):
            os.remove(STOP_FLAG_PATH)
    except OSError as e:
        print(f"[SERVER] Gagal bind port {PORT}: {e}", file=sys.stderr)
        print(f"[SERVER] Port mungkin masih dipakai proses lama. "
              f"Coba: fuser -k {PORT}/tcp  atau ganti PORT di file ini.",
              file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
