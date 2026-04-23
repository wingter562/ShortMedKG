import argparse
import json
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from typing import Any, Dict

import qa_query


BASE_DIR = Path(__file__).resolve().parent
WEB_DIR = BASE_DIR / "webpage"
CONTENT_TYPES = {
    ".html": "text/html; charset=utf-8",
    ".css": "text/css; charset=utf-8",
    ".js": "application/javascript; charset=utf-8",
}
DEFAULT_LLM_API_KEY = "YOUR-AIP-KEY"
DEFAULT_LLM_BASE_URL = "YOUR-BASE-URL"
DEFAULT_LLM_MODEL = "YOUR-LLM-MODEL"


class Handler(BaseHTTPRequestHandler):
    def _send_json(self, code: int, payload: Dict[str, Any]) -> None:
        data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def _serve_file(self, relative_path: str) -> None:
        path = WEB_DIR / relative_path
        if not path.is_file():
            self.send_error(404)
            return
        data = path.read_bytes()
        content_type = CONTENT_TYPES.get(path.suffix, "application/octet-stream")
        self.send_response(200)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self) -> None:
        if self.path in ("/", "/index.html"):
            self._serve_file("index.html")
            return
        if self.path == "/styles.css":
            self._serve_file("styles.css")
            return
        if self.path == "/app.js":
            self._serve_file("app.js")
            return
        self.send_error(404)

    def do_POST(self) -> None:
        if self.path != "/api/ask":
            self.send_error(404)
            return
        length = int(self.headers.get("Content-Length", "0"))
        raw = self.rfile.read(length)
        try:
            payload = json.loads(raw.decode("utf-8"))
        except Exception:
            self._send_json(400, {"ok": False, "error": "Invalid JSON payload"})
            return

        question = (payload.get("question") or "").strip()
        if not question:
            self._send_json(400, {"ok": False, "error": "Question is empty"})
            return

        use_llm = bool(payload.get("use_llm", True))
        llm_api_key = (payload.get("llm_api_key") or DEFAULT_LLM_API_KEY).strip()
        llm_base_url = (payload.get("llm_base_url") or DEFAULT_LLM_BASE_URL).strip()
        llm_model = (payload.get("llm_model") or DEFAULT_LLM_MODEL).strip()
        llm_system_prompt = (payload.get("llm_system_prompt") or qa_query.DEFAULT_LLM_SYSTEM_PROMPT).strip()
        llm_temperature = payload.get("llm_temperature", 0.2)

        try:
            llm_temperature = float(llm_temperature)
        except (TypeError, ValueError):
            self._send_json(400, {"ok": False, "error": "Invalid llm_temperature"})
            return

        try:
            result = qa_query.run_query(
                question=question,
                use_llm=use_llm,
                llm_api_key=llm_api_key,
                llm_base_url=llm_base_url,
                llm_model=llm_model,
                llm_temperature=llm_temperature,
                llm_system_prompt=llm_system_prompt,
            )
            intent_info = {
                "relations": result.get("relations"),
                "intent_conf": result.get("intent_conf"),
                "used_relation_filter": result.get("used_relation_filter"),
            }
            print(
                "[Intent] "
                + json.dumps(intent_info, ensure_ascii=False),
                flush=True,
            )
            print(
                "[KG Results] "
                + json.dumps(result.get("results", []), ensure_ascii=False),
                flush=True,
            )
            self._send_json(200, {"ok": True, "data": result})
        except Exception as exc:
            self._send_json(500, {"ok": False, "error": str(exc)})

    def log_message(self, format: str, *args: Any) -> None:
        return


def main() -> None:
    parser = argparse.ArgumentParser(description="Local web chat for KG QA")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()

    server = HTTPServer((args.host, args.port), Handler)
    print(f"Serving on http://{args.host}:{args.port}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
