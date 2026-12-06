"""Serve the 5G specifications chatbot and start its local answer model."""

import argparse
import json
import subprocess
import time
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from threading import Lock
from urllib.error import URLError
from urllib.request import urlopen

from answer import DEFAULT_ENDPOINT, FALLBACK, answer
from search_index import ROOT


MODEL_SERVER = "http://127.0.0.1:8086"
MODEL_LOG = ROOT / "work" / "demo-model.log"
MODEL = ROOT / "work" / "models" / "qwen2.5-0.5b-instruct-q4_k_m.gguf"
RUNTIME = ROOT / "work" / "llama" / "llama-server.exe"
MAX_QUESTION = 600
GENERATION = Lock()


def model_ready():
    try:
        with urlopen(f"{MODEL_SERVER}/health", timeout=1) as response:
            return response.status == 200
    except (URLError, TimeoutError):
        return False


@contextmanager
def model_server():
    if model_ready():
        yield
        return
    if not RUNTIME.is_file() or not MODEL.is_file():
        raise RuntimeError("The local llama.cpp runtime or Qwen model is missing from work/.")

    command = [
        str(RUNTIME), "--model", str(MODEL), "--alias", "qwen2.5-0.5b-instruct",
        "--host", "127.0.0.1", "--port", "8086", "--ctx-size", "8192",
        "--parallel", "1", "--threads", "4", "--n-gpu-layers", "0",
    ]
    with MODEL_LOG.open("w", encoding="utf-8") as log:
        process = subprocess.Popen(
            command, stdout=log, stderr=subprocess.STDOUT,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        try:
            deadline = time.monotonic() + 45
            while not model_ready():
                if process.poll() is not None or time.monotonic() >= deadline:
                    raise RuntimeError(f"The model could not start. See {MODEL_LOG}.")
                time.sleep(0.5)
            yield
        finally:
            if process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()


class DemoHandler(BaseHTTPRequestHandler):
    def respond(self, status, content_type, body):
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.end_headers()
        self.wfile.write(body)

    def respond_json(self, status, payload):
        self.respond(status, "application/json; charset=utf-8",
                     json.dumps(payload, ensure_ascii=False).encode("utf-8"))

    def do_GET(self):
        if self.path != "/":
            self.respond_json(404, {"error": "Page not found."})
            return
        self.respond(200, "text/html; charset=utf-8", (ROOT / "web" / "demo.html").read_bytes())

    def do_POST(self):
        if self.path != "/api/answer":
            self.respond_json(404, {"error": "Endpoint not found."})
            return
        if self.headers.get("Origin") not in (None, f"http://{self.headers.get('Host')}"):
            self.respond_json(403, {"error": "Open the demo from its local address."})
            return
        if self.headers.get_content_type() != "application/json":
            self.respond_json(415, {"error": "Send a JSON question."})
            return
        try:
            size = int(self.headers.get("Content-Length", "0"))
            if not 0 < size <= 8192:
                raise ValueError()
            request = json.loads(self.rfile.read(size))
            question = request.get("question") if isinstance(request, dict) else None
            if not isinstance(question, str) or not 0 < len(question.strip()) <= MAX_QUESTION:
                raise ValueError()
        except ValueError:
            self.respond_json(400, {"error": f"Enter a question of 1–{MAX_QUESTION} characters."})
            return

        if not GENERATION.acquire(blocking=False):
            self.respond_json(503, {"error": "The model is answering another question. Try again shortly."})
            return
        try:
            result = answer(question.strip(), endpoint=DEFAULT_ENDPOINT)
        except Exception as error:
            self.log_error("Answer generation failed: %s", error)
            self.respond_json(503, {"error": "The local model or search index is unavailable."})
            return
        finally:
            GENERATION.release()

        sources = []
        for item in result["sources"]:
            row = item["source"]
            source = {key: row[key] for key in ("specification", "section", "title", "version", "source")}
            source.update(quote=item["quote"], excerpt=row["text"],
                          pdf_page_start=row.get("pdf_page_start"))
            sources.append(source)
        self.respond_json(200, {"answer": result["answer"], "sources": sources,
                                "found": result["answer"] != FALLBACK})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()
    try:
        with ThreadingHTTPServer(("127.0.0.1", args.port), DemoHandler) as server, model_server():
            print(f"5G Specifications Assistant: http://127.0.0.1:{server.server_port}", flush=True)
            server.serve_forever()
    except KeyboardInterrupt:
        pass
    except (RuntimeError, OSError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()

