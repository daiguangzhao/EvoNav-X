"""Replays the model replies recorded in a trace.jsonl, with no API call.

Each call must send exactly the recorded prompt text, so a replay checks the whole pipeline (environment, sensors,
method and prompts) against the recorded episode. Used by scripts/verify_install.sh and the tests.
"""
import json


class ReplayMismatch(AssertionError):
    pass


class ReplayModel:
    def __init__(self, trace_path):
        self.calls = [row for row in map(json.loads, open(trace_path)) if row.get('event') == 'call']
        self.index = 0

    def call(self, system, text, images):
        if self.index >= len(self.calls):
            raise ReplayMismatch('more model calls than recorded (%d)' % len(self.calls))
        row = self.calls[self.index]
        if text != row['text']:
            raise ReplayMismatch('call %d: prompt text differs from the recorded one' % (self.index + 1))
        if len(images) != len(row['images']):
            raise ReplayMismatch('call %d: %d images, recorded %d' % (self.index + 1, len(images), len(row['images'])))
        self.index += 1
        return dict(content=row['content'], reasoning_chars=row.get('reasoning_chars', 0), finish_reason=row.get('finish_reason'),
                    model=row.get('model'), prompt_tokens=row.get('prompt_tokens'), completion_tokens=row.get('completion_tokens'),
                    reasoning_tokens=row.get('reasoning_tokens'), latency_s=0.0, transport=[], usd=0.0)

    def finished(self):
        return self.index == len(self.calls)
