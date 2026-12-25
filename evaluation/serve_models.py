"""Sert bge-m3 et le re-ranker à `evaluation.run --models-url`, depuis une machine à GPU.

    python -m evaluation.serve_models --port 8100

N'écoute que sur 127.0.0.1 : passer par un tunnel SSH. Ne reçoit que des textes, aucune clé.
"""

from __future__ import annotations

import argparse
import json
from http.server import BaseHTTPRequestHandler, HTTPServer

from rag_m1.ingestion.embeddings import embed_texts, get_embedding_model
from rag_m1.retrieval.reranker import get_reranker


def encode(texts: list[str]) -> list[list[float]]:
    return embed_texts(texts, show_progress=False)


def predict(pairs: list[list[str]]) -> list[float]:
    return [float(score) for score in get_reranker().predict([tuple(pair) for pair in pairs])]


ROUTES = {"/encode": encode, "/predict": predict}


class Handler(BaseHTTPRequestHandler):
    def do_POST(self) -> None:  # noqa: N802 (nom imposé par http.server)
        if self.path not in ROUTES:
            self.send_error(404)
            return
        payload = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        body = json.dumps(ROUTES[self.path](payload)).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *_args: object) -> None:
        pass


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--port", type=int, default=8100)
    port = parser.parse_args().port
    get_embedding_model()
    get_reranker()
    print(f"Modèles prêts sur 127.0.0.1:{port}", flush=True)
    HTTPServer(("127.0.0.1", port), Handler).serve_forever()


if __name__ == "__main__":
    main()
