"""Local-only HTTP observer. No external dependencies."""
from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse
import json
from .simulation import World

ROOT=Path(__file__).resolve().parent
SAVE=Path.home()/".neral-genesis"/"world.json"

def run(host="127.0.0.1",port=8765):
    if host not in ("127.0.0.1","localhost"):
        raise ValueError("Genesis must bind only to loopback")
    world=World.load(SAVE) if SAVE.exists() else World.new()
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            path=urlparse(self.path).path
            if path=="/":
                data=(ROOT/"index.html").read_bytes()
                mime="text/html; charset=utf-8"
            elif path=="/api/world":
                data=json.dumps(world,default=lambda x:x.__dict__,ensure_ascii=False).encode("utf-8")
                mime="application/json; charset=utf-8"
            else:
                self.send_error(404)
                return
            self.send_response(200)
            self.send_header("Content-Type",mime)
            self.send_header("Content-Length",str(len(data)))
            self.send_header("Cache-Control","no-store")
            self.end_headers()
            self.wfile.write(data)
        def do_POST(self):
            if urlparse(self.path).path!="/api/step":
                self.send_error(404)
                return
            if self.headers.get("Origin") not in (None,f"http://127.0.0.1:{port}",f"http://localhost:{port}"):
                self.send_error(403)
                return
            if self.headers.get("Content-Length","0")!="0":
                self.send_error(400)
                return
            world.step()
            world.save(SAVE)
            self.send_response(204)
            self.send_header("Cache-Control","no-store")
            self.end_headers()
        def log_message(self,fmt,*args):
            pass
    print(f"NERAL Genesis: http://127.0.0.1:{port}")
    ThreadingHTTPServer((host,port),Handler).serve_forever()

if __name__=="__main__":
    run()
