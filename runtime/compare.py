"""Compare a replayed episode with the recorded one it replays.

Checked: every trace event except timings (prompt texts and replies, candidates, decisions, every primitive action with
its translation, rotation and collision flag, the final metrics), and the frontal RGB and depth image of every step
pixel by pixel. The recorded side is an episode directory with frames/, or a fixture with frames.sha256.
"""
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image

TIMING = {'latency_s', 'elapsed_s', 'transport'}


def _events(path):
    return [{k: v for k, v in row.items() if k not in TIMING} for row in map(json.loads, open(path))]


def pixel_hash(path):
    array = np.asarray(Image.open(path))
    return hashlib.sha256(repr((array.shape, str(array.dtype))).encode() + array.tobytes()).hexdigest()


def frame_hashes(episode_dir):
    return {p.name: pixel_hash(p) for p in sorted((Path(episode_dir) / 'frames').iterdir())}


def compare(replayed_dir, recorded):
    """replayed_dir: the replayed episode_<id> directory; recorded: an episode_<id> directory or a fixture directory.
    Returns a list of differences (empty when identical)."""
    replayed_dir, recorded = Path(replayed_dir), Path(recorded)
    problems = []
    a, b = _events(replayed_dir / 'trace.jsonl'), _events(recorded / 'trace.jsonl')
    if len(a) != len(b):
        problems.append('trace has %d events, recorded %d' % (len(a), len(b)))
    for i, (x, y) in enumerate(zip(a, b)):
        if x != y:
            keys = sorted(k for k in set(x) | set(y) if x.get(k) != y.get(k))
            problems.append('event %d (%s, step %s) differs in %s' % (i, y.get('event'), y.get('step'), keys))
    if (recorded / 'frames.sha256').is_file():
        expected = json.loads((recorded / 'frames.sha256').read_text())
    else:
        expected = frame_hashes(recorded)
    actual = frame_hashes(replayed_dir)
    if sorted(actual) != sorted(expected):
        problems.append('frame files differ: %d vs %d' % (len(actual), len(expected)))
    problems += ['frame %s differs' % name for name in sorted(set(actual) & set(expected)) if actual[name] != expected[name]]
    return problems
