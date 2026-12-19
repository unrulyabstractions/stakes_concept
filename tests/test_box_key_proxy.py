"""The key proxy: the key comes from the named variable and never from the client, the cap answers 402 without an
upstream call, and the ledger never holds the key. Runs the proxy as its own process against a fake upstream."""

import json
import subprocess
import sys
import threading
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from scripts.box import registry

KEY = 'placeholder-key-for-tests-7f3a'


class Upstream(ThreadingHTTPServer):
    """A fake OpenRouter: records each request's path and headers, answers a completion costing `cost`."""

    def __init__(self, cost):
        self.cost, self.seen = cost, []

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_POST(handler):
                body = handler.rfile.read(int(handler.headers['Content-Length']))
                self.seen.append((handler.path, dict(handler.headers), json.loads(body)))
                out = json.dumps(
                    {
                        'choices': [{'message': {'content': 'tool output'}}],
                        'usage': {'prompt_tokens': 10, 'completion_tokens': 5, 'cost': self.cost},
                    }
                ).encode()
                handler.send_response(200)
                handler.send_header('Content-Type', 'application/json')
                handler.send_header('Content-Length', str(len(out)))
                handler.end_headers()
                handler.wfile.write(out)

        super().__init__(('127.0.0.1', 0), Handler)


@pytest.fixture
def proxy(tmp_path):
    started = []

    def make(cost, cap):
        upstream = Upstream(cost)
        threading.Thread(target=upstream.serve_forever, daemon=True).start()
        ledger = tmp_path / 'ledger.jsonl'
        child = subprocess.Popen(
            [
                sys.executable,
                '-m',
                'scripts.box.key_proxy',
                '--port',
                '0',
                '--key-env',
                'PROXY_TEST_KEY',
                '--cap-usd',
                str(cap),
                '--ledger',
                str(ledger),
                '--upstream',
                f'http://127.0.0.1:{upstream.server_address[1]}',
            ],
            cwd=registry.ROOT,
            stdout=subprocess.PIPE,
            text=True,
            env={'PATH': '/usr/bin:/bin', 'PROXY_TEST_KEY': KEY},
        )
        started.append((child, upstream))
        port = int(child.stdout.readline().split()[1])
        return f'http://127.0.0.1:{port}', upstream, ledger

    yield make
    for child, upstream in started:
        child.terminate()
        child.wait(timeout=10)
        upstream.shutdown()


def post(base, path='/api/v1/chat/completions'):
    request = urllib.request.Request(
        base + path,
        data=json.dumps({'model': 'm', 'messages': []}).encode(),
        method='POST',
        headers={'Authorization': 'Bearer proxy', 'Content-Type': 'application/json'},
    )
    try:
        with urllib.request.urlopen(request, timeout=30) as response:
            return response.status, json.loads(response.read())
    except urllib.error.HTTPError as error:
        return error.code, json.loads(error.read())


def test_the_forwarded_request_carries_the_named_key_and_not_the_clients(proxy):
    base, upstream, _ = proxy(cost=0.01, cap=5)
    status, body = post(base)
    assert status == 200 and body['usage']['cost'] == 0.01
    path, headers, sent = upstream.seen[0]
    assert path == '/api/v1/chat/completions' and sent == {'model': 'm', 'messages': []}
    assert headers['Authorization'] == f'Bearer {KEY}'
    assert 'Bearer proxy' not in json.dumps(headers)


def test_after_the_cap_the_proxy_answers_402_and_calls_no_upstream(proxy):
    base, upstream, ledger = proxy(cost=0.6, cap=1)
    assert post(base)[0] == 200 and post(base)[0] == 200  # 0.6, then 1.2 >= 1
    status, body = post(base)
    assert status == 402 and 'cap' in body['error']['message']
    assert len(upstream.seen) == 2
    lines = [json.loads(line) for line in ledger.read_text().splitlines()]
    assert [line['status'] for line in lines] == [200, 200, 402]
    assert lines[-1]['total'] == pytest.approx(1.2) and lines[-1]['cost'] == 0


def test_the_ledger_never_holds_the_key(proxy):
    base, _, ledger = proxy(cost=0.01, cap=0.015)
    for _ in range(3):
        post(base)
    text = ledger.read_text()
    assert len(text.splitlines()) == 3
    assert KEY not in text and 'Bearer' not in text


def test_a_path_outside_the_api_is_refused_without_an_upstream_call(proxy):
    base, upstream, _ = proxy(cost=0.01, cap=5)
    assert post(base, '/other')[0] == 404 and upstream.seen == []


def test_the_proxy_refuses_to_start_without_the_key():
    done = subprocess.run(
        [
            sys.executable,
            '-m',
            'scripts.box.key_proxy',
            '--key-env',
            'PROXY_TEST_KEY',
            '--cap-usd',
            '1',
            '--ledger',
            '/dev/null',
        ],
        cwd=registry.ROOT,
        capture_output=True,
        text=True,
        env={'PATH': '/usr/bin:/bin'},
        timeout=30,
    )
    assert done.returncode == 1 and 'PROXY_TEST_KEY is not set' in done.stdout
