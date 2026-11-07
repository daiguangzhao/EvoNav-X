"""OpenAI Chat Completions client for the method (same interface as evonavx.llm.ChatModel).

The request carries only the model name and the messages: no temperature, token limit, reasoning effort or any other
parameter, so each model runs at the API defaults. The key is read from OPENAI_API_KEY.
Each successful reply appends one line (token counts and the cost at the list prices below) to the usage log.
"""
import base64
import fcntl
import io
import json
import os
import time

import requests

URL = 'https://api.openai.com/v1/chat/completions'
# USD per 1M tokens (input, cached input, output), OpenAI standard tier
PRICES = {'gpt-6.1-sol': (2.0, 0.1, 10.0), 'gpt-6-astra': (10.0, 1.0, 50.0)}


def encode(im, quality=90):
    buf = io.BytesIO()
    im.convert('RGB').save(buf, format='JPEG', quality=quality)
    return 'data:image/jpeg;base64,' + base64.b64encode(buf.getvalue()).decode()


class ChatModel:
    def __init__(self, model, usage_log=None, timeout_s=900.0, transport_attempts=6):
        self.key = os.environ.get('OPENAI_API_KEY', '').strip()
        if not self.key:
            raise SystemExit('OPENAI_API_KEY is not set: put your key in .env (see .env.example)')
        self.model, self.usage_log = model, usage_log
        self.timeout_s, self.transport_attempts = timeout_s, transport_attempts
        self.price = PRICES.get(model)

    def _log(self, row):
        if not self.usage_log:
            return
        with open(self.usage_log, 'a') as f:
            fcntl.flock(f, fcntl.LOCK_EX)
            f.write(json.dumps(row) + '\n')

    def call(self, system, text, images):
        content = [{'type': 'text', 'text': text}] + [{'type': 'image_url', 'image_url': {'url': encode(im)}} for im in images]
        body = {'model': self.model, 'messages': [{'role': 'system', 'content': system}, {'role': 'user', 'content': content}]}
        headers = {'Authorization': 'Bearer ' + self.key}
        log, started = [], time.monotonic()
        for attempt in range(1, self.transport_attempts + 1):
            t0 = time.monotonic()
            try:
                r = requests.post(URL, json=body, headers=headers, timeout=self.timeout_s)
                log.append(dict(attempt=attempt, status=r.status_code, latency_s=time.monotonic() - t0))
                if r.status_code == 429 or r.status_code >= 500:
                    time.sleep(min(120, 10 * 2 ** (attempt - 1)))
                    continue
                if r.status_code >= 400:
                    raise RuntimeError('OpenAI API error %d: %s' % (r.status_code, r.text[:500]))
                data = r.json()
                msg = data['choices'][0]['message']
                usage = data.get('usage') or {}
                details = usage.get('completion_tokens_details') or {}
                cached = (usage.get('prompt_tokens_details') or {}).get('cached_tokens') or 0
                pt, ct = usage.get('prompt_tokens') or 0, usage.get('completion_tokens') or 0
                usd = None
                if self.price and usage:
                    p_in, p_cached, p_out = self.price
                    usd = ((pt - cached) * p_in + cached * p_cached + ct * p_out) / 1e6
                self._log(dict(t=time.time(), model=data.get('model'), prompt=pt, cached=cached, completion=ct,
                               reasoning=details.get('reasoning_tokens'), usd=usd or 0.0, attempts=attempt))
                return dict(content=msg.get('content') or '', reasoning_chars=len(msg.get('reasoning_content') or ''),
                            finish_reason=data['choices'][0].get('finish_reason'), model=data.get('model'),
                            prompt_tokens=pt, completion_tokens=ct, reasoning_tokens=details.get('reasoning_tokens'),
                            latency_s=time.monotonic() - started, transport=log, usd=usd)
            except (requests.ConnectionError, requests.Timeout) as error:
                log.append(dict(attempt=attempt, error=type(error).__name__, latency_s=time.monotonic() - t0))
                time.sleep(min(120, 10 * 2 ** (attempt - 1)))
        raise RuntimeError('TRANSPORT_EXHAUSTED %s' % json.dumps(log))
