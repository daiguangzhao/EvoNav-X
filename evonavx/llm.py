"""Minimal OpenAI-compatible chat client for the local vLLM Qwen3.8 servers.

Model parameters stay at their defaults: the request carries only model + messages
(no temperature, max_tokens, reasoning_effort or other overrides).
"""
import base64
import io
import json
import re
import time

import requests


def encode(im, quality=90):
    buf = io.BytesIO()
    im.convert('RGB').save(buf, format='JPEG', quality=quality)
    return 'data:image/jpeg;base64,' + base64.b64encode(buf.getvalue()).decode()


class ChatModel:
    def __init__(self, endpoint, model, timeout_s=1800.0, transport_attempts=3):
        self.endpoint, self.model = endpoint, model
        self.timeout_s, self.transport_attempts = timeout_s, transport_attempts

    def call(self, system, text, images):
        content = [{'type': 'text', 'text': text}] + [{'type': 'image_url', 'image_url': {'url': encode(im)}} for im in images]
        body = {'model': self.model, 'messages': [{'role': 'system', 'content': system}, {'role': 'user', 'content': content}]}
        log, started = [], time.monotonic()
        for attempt in range(1, self.transport_attempts + 1):
            t0 = time.monotonic()
            try:
                r = requests.post(self.endpoint, json=body, timeout=self.timeout_s)
                log.append(dict(attempt=attempt, status=r.status_code, latency_s=time.monotonic() - t0))
                if r.status_code >= 500:
                    time.sleep(10)
                    continue
                r.raise_for_status()
                data = r.json()
                msg = data['choices'][0]['message']
                usage = data.get('usage') or {}
                details = usage.get('completion_tokens_details') or {}
                return dict(content=msg.get('content') or '', reasoning_chars=len(msg.get('reasoning_content') or msg.get('reasoning') or ''),
                            finish_reason=data['choices'][0].get('finish_reason'), model=data.get('model'),
                            prompt_tokens=usage.get('prompt_tokens'), completion_tokens=usage.get('completion_tokens'),
                            reasoning_tokens=details.get('reasoning_tokens'), latency_s=time.monotonic() - started,
                            transport=log)
            except (requests.ConnectionError, requests.Timeout) as error:
                log.append(dict(attempt=attempt, error=type(error).__name__, latency_s=time.monotonic() - t0))
                time.sleep(10)
        raise RuntimeError('TRANSPORT_EXHAUSTED %s' % json.dumps(log))


def parse_json(text):
    """Last JSON object in the reply (code fences tolerated)."""
    text = re.sub(r'```(?:json)?', '', text or '')
    end = text.rfind('}')
    while end != -1:
        depth = 0
        for start in range(end, -1, -1):
            ch = text[start]
            if ch == '}':
                depth += 1
            elif ch == '{':
                depth -= 1
                if depth == 0:
                    try:
                        value = json.loads(text[start:end + 1])
                        if isinstance(value, dict):
                            return value
                    except json.JSONDecodeError:
                        pass
                    break
        end = text.rfind('}', 0, end)
    raise ValueError('no JSON object in reply')
