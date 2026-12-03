"""The method files are unchanged: the code of the paper runs, with only comments and docstrings edited."""
import hashlib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_method_files_unchanged():
    for line in (ROOT / 'tests/method.sha256').read_text().split('\n'):
        if line.strip():
            digest, name = line.split()
            assert hashlib.sha256((ROOT / 'evonavx' / name).read_bytes()).hexdigest() == digest, name
