"""
Serveur local : bibliothèque standard Python + NumPy, rien d'autre à installer.

  python3 server.py            -> https://<IP du Mac>:8443  (certificat de cert/, voir README)
  python3 server.py --http     -> http://...:8000 (sans chiffrement, pour un test sur le Mac seulement)

La page (static/) fait tourner le réseau dans le navigateur. Le serveur sert ces fichiers et
reçoit les enregistrements de la collecte (POST /upload -> collecte/*.csv).
Les routes /calibrate et /predict restent disponibles pour tester le modèle NumPy.
"""
import argparse
import json
import os
import socket
import ssl
import sys
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from har_numpy import HARModel

HERE = Path(__file__).resolve().parent
STATIC = HERE / "static"
COLLECTE = HERE / "collecte"
MODEL = HARModel(HERE / "model")
TYPES = {".html": "text/html; charset=utf-8", ".js": "text/javascript; charset=utf-8",
         ".json": "application/json", ".css": "text/css", ".png": "image/png"}


class Handler(BaseHTTPRequestHandler):
    def _send(self, code, body, ctype="application/json"):
        data = body if isinstance(body, bytes) else json.dumps(body).encode()
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        path = self.path.split("?")[0]
        if path == "/info":
            m = MODEL.meta
            return self._send(200, {"labels": m["labels"], "test_accuracy": m["test_accuracy"],
                                    "test_balanced_accuracy": m["test_balanced_accuracy"], "upload": True})
        rel = "index.html" if path in ("", "/") else path.lstrip("/")
        f = (STATIC / rel).resolve()
        if STATIC.resolve() in f.parents and f.is_file():  # refuse tout chemin hors de static/
            return self._send(200, f.read_bytes(), TYPES.get(f.suffix, "application/octet-stream"))
        self._send(404, {"error": "introuvable"})

    def do_POST(self):
        try:
            length = int(self.headers.get("Content-Length", 0))
            limit = 50_000_000 if self.path == "/upload" else 2_000_000
            if length > limit:
                return self._send(413, {"error": "requête trop grande"})
            raw = self.rfile.read(length)
            if self.path == "/upload":
                text = raw.decode("utf-8")
                if not text.startswith("session,t_ms,vrai,"):
                    raise ValueError("ce n'est pas un CSV de collecte")
                COLLECTE.mkdir(exist_ok=True)
                name = f"collecte_{time.strftime('%Y%m%d_%H%M%S')}.csv"
                (COLLECTE / name).write_text(text, encoding="utf-8")
                n = text.count("\n") - 1
                print(f"Reçu {n} fenêtres -> collecte/{name}")
                return self._send(200, {"file": name, "rows": n})
            req = json.loads(raw)
            if self.path == "/calibrate":
                return self._send(200, {"R": MODEL.calibration(req["acc"]).tolist()})
            if self.path == "/predict":
                x = MODEL.to_window(req["t"], req["acc"], req["gyro"], req.get("R"))
                p = MODEL.predict_proba(x)
                return self._send(200, {"label": MODEL.labels[int(p.argmax())],
                                        "proba": dict(zip(MODEL.labels, map(float, p)))})
            self._send(404, {"error": "introuvable"})
        except (ValueError, KeyError, TypeError, UnicodeDecodeError) as e:
            self._send(400, {"error": str(e)})

    def log_message(self, fmt, *args):
        if self.path not in ("/predict", "/info"):
            super().log_message(fmt, *args)


def local_ip():
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        s.connect(("10.255.255.255", 1))  # aucun paquet envoyé : sert à trouver l'interface réseau
        return s.getsockname()[0]
    except OSError:
        return "127.0.0.1"
    finally:
        s.close()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--http", action="store_true", help="HTTP sans chiffrement")
    ap.add_argument("--port", type=int)
    args = ap.parse_args()

    if "PORT" in os.environ:  # hébergeur : il gère lui-même le HTTPS
        port = int(os.environ["PORT"])
        print(f"Écoute en HTTP sur le port {port}")
        return ThreadingHTTPServer(("0.0.0.0", port), Handler).serve_forever()

    use_tls = not args.http
    port = args.port or (8443 if use_tls else 8000)
    httpd = ThreadingHTTPServer(("0.0.0.0", port), Handler)
    if use_tls:
        cert, key = HERE / "cert" / "cert.pem", HERE / "cert" / "key.pem"
        if not cert.exists():
            sys.exit("Certificat absent : lancez d'abord  ./make_cert.sh")
        ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
        ctx.load_cert_chain(cert, key)
        httpd.socket = ctx.wrap_socket(httpd.socket, server_side=True)

    scheme = "https" if use_tls else "http"
    print(f"Modèle chargé : accuracy test = {MODEL.meta['test_accuracy']:.3f}")
    print(f"Sur le téléphone (même réseau que le Mac) : {scheme}://{local_ip()}:{port}")
    print("Les enregistrements envoyés arrivent dans collecte/. Ctrl+C pour arrêter.")
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
