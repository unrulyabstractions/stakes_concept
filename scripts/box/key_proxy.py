"""A local OpenRouter key proxy under a dollar cap, so a GPU box can call OpenRouter without ever holding the key.

    python -m scripts.box.key_proxy --port 0 --key-env OPENROUTER_API_KEY_OWN --cap-usd 5 --ledger <file>

It listens on 127.0.0.1 only and prints `LISTENING <port>` once it does. Each POST under /api/v1/ goes to the
upstream (default https://openrouter.ai) with the Authorization header made from the variable named by --key-env;
any Authorization the client sent is dropped. The upstream's status and body come back unchanged. The proxy adds
up the `usage.cost` of each JSON reply (the field llm.providers.parse_response reads). Once the sum reaches
--cap-usd, every further request gets HTTP 402 and never reaches the upstream. Requests already in flight when the
cap is reached still finish, so the total can pass the cap by those. One JSON line per request (time, path, status,
cost, running total) goes to the ledger. The key and the header values are never written anywhere.
GET /health answers `ok` without touching the upstream.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import threading
import time
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

UPSTREAM = 'https://openrouter.ai'
PREFIX = '/api/v1/'
TIMEOUT_S = 600


def reply_cost(body: bytes) -> float:
    """The dollar cost a JSON reply reports in usage.cost; 0.0 when it reports none."""
    try:
        cost = json.loads(body).get('usage', {}).get('cost')
    except (ValueError, AttributeError):
        return 0.0
    return float(cost) if isinstance(cost, (int, float)) else 0.0


class Proxy(ThreadingHTTPServer):
    daemon_threads = True

    def __init__(self, port: int, key: str, cap_usd: float, ledger: str, upstream: str = UPSTREAM):
        super().__init__(('127.0.0.1', port), Handler)
        self.key, self.cap_usd, self.ledger, self.upstream = key, cap_usd, ledger, upstream.rstrip('/')
        self.total_usd, self.lock = 0.0, threading.Lock()

    def record(self, path: str, status: int, cost: float) -> None:
        with self.lock:
            self.total_usd += cost
            line = json.dumps(
                {
                    'time': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
                    'path': path,
                    'status': status,
                    'cost': cost,
                    'total': round(self.total_usd, 6),
                }
            )
            with open(self.ledger, 'a', encoding='utf-8') as fh:
                fh.write(line + '\n')

    def over_cap(self) -> bool:
        with self.lock:
            return self.total_usd >= self.cap_usd


class Handler(BaseHTTPRequestHandler):
    server: Proxy

    def log_message(self, *args) -> None:  # no stderr request log
        pass

    def answer(self, status: int, body: bytes, content_type: str = 'application/json') -> None:
        self.send_response(status)
        self.send_header('Content-Type', content_type)
        self.send_header('Content-Length', str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:
        if self.path == '/health':
            self.answer(200, b'ok', 'text/plain')
        else:
            self.answer(404, b'{"error": {"message": "the key proxy forwards POST under /api/v1/ only"}}')

    def do_POST(self) -> None:
        path = self.path
        body = self.rfile.read(int(self.headers.get('Content-Length') or 0))
        if not path.startswith(PREFIX):
            self.answer(404, b'{"error": {"message": "the key proxy forwards POST under /api/v1/ only"}}')
            return
        if self.server.over_cap():
            self.server.record(path, 402, 0.0)
            self.answer(
                402,
                json.dumps(
                    {'error': {'code': 402, 'message': f'the key proxy reached its cap of ${self.server.cap_usd}'}}
                ).encode(),
            )
            return
        request = urllib.request.Request(
            self.server.upstream + path,
            data=body,
            method='POST',
            headers={
                'Authorization': f'Bearer {self.server.key}',
                'Content-Type': self.headers.get('Content-Type') or 'application/json',
            },
        )
        try:
            with urllib.request.urlopen(request, timeout=TIMEOUT_S) as response:
                status, out, kind = response.status, response.read(), response.headers.get('Content-Type')
        except urllib.error.HTTPError as error:
            status, out, kind = error.code, error.read(), error.headers.get('Content-Type')
        except OSError as lost:
            self.server.record(path, 502, 0.0)
            self.answer(
                502,
                json.dumps(
                    {
                        'error': {
                            'code': 502,
                            'message': f'the key proxy did not reach the upstream: {type(lost).__name__}',
                        }
                    }
                ).encode(),
            )
            return
        self.server.record(path, status, reply_cost(out) if status == 200 else 0.0)
        self.answer(status, out, kind or 'application/json')


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    parser.add_argument('--port', type=int, default=0, help='0: any free port (printed)')
    parser.add_argument('--key-env', required=True, help='the NAME of the variable that holds the key')
    parser.add_argument('--cap-usd', type=float, required=True, help='dollar cap; the proxy refuses calls past it')
    parser.add_argument('--ledger', required=True, help='file that records the spend of every call')
    parser.add_argument('--upstream', default=UPSTREAM, help='API base URL the calls are forwarded to')
    args = parser.parse_args(argv)
    key = os.environ.get(args.key_env)
    if not key:
        print(f'refused: the environment variable {args.key_env} is not set', flush=True)
        return 1
    server = Proxy(args.port, key, args.cap_usd, args.ledger, args.upstream)
    print(f'LISTENING {server.server_address[1]}', flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    return 0


if __name__ == '__main__':
    sys.exit(main())
