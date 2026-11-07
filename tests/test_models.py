"""The API request carries only the model and the messages; the replay model checks every prompt."""
import json
from pathlib import Path

import pytest
from PIL import Image

from runtime import openai_model
from runtime.replay_model import ReplayMismatch, ReplayModel

FIXTURE = Path(__file__).resolve().parent / 'fixtures/r2r_ep531_gpt-6.1-sol/trace.jsonl'


class Reply:
    def __init__(self, status, body=None):
        self.status_code, self._body, self.text = status, body, json.dumps(body)

    def json(self):
        return self._body


def test_request_has_only_model_and_messages(monkeypatch, tmp_path):
    sent = []
    body = {'model': 'gpt-6.1-sol', 'choices': [{'message': {'content': '{"action": "STOP"}'}, 'finish_reason': 'stop'}],
            'usage': {'prompt_tokens': 1000, 'completion_tokens': 10, 'prompt_tokens_details': {'cached_tokens': 0}}}
    replies = [Reply(429), Reply(200, body)]

    def post(url, json=None, headers=None, timeout=None):
        sent.append((url, json, headers))
        return replies.pop(0)
    monkeypatch.setenv('OPENAI_API_KEY', 'sk-test')
    monkeypatch.setattr(openai_model.requests, 'post', post)
    monkeypatch.setattr(openai_model.time, 'sleep', lambda s: None)
    model = openai_model.ChatModel('gpt-6.1-sol', usage_log=str(tmp_path / 'usage.jsonl'))
    reply = model.call('system', 'text', [Image.new('RGB', (4, 4))])
    assert reply['content'] == '{"action": "STOP"}' and len(sent) == 2
    url, request, headers = sent[-1]
    assert url == 'https://api.openai.com/v1/chat/completions'
    assert set(request) == {'model', 'messages'} and request['model'] == 'gpt-6.1-sol'
    assert headers == {'Authorization': 'Bearer sk-test'}
    usage = json.loads((tmp_path / 'usage.jsonl').read_text())
    assert abs(usage['usd'] - (1000 * 2.0 + 10 * 10.0) / 1e6) < 1e-12


def test_missing_key(monkeypatch):
    monkeypatch.delenv('OPENAI_API_KEY', raising=False)
    with pytest.raises(SystemExit):
        openai_model.ChatModel('gpt-6-astra')


def test_replay_checks_prompt_text():
    model = ReplayModel(FIXTURE)
    first = model.calls[0]
    images = [None] * len(first['images'])
    assert model.call('system', first['text'], images)['content'] == first['content']
    with pytest.raises(ReplayMismatch):
        model.call('system', 'a different prompt', [None] * len(model.calls[1]['images']))
