"""Metrics of a run directory: NE, OSR, SR, SPL over the finished episodes, plus calls, tokens and cost."""
import json
from pathlib import Path

# mean of the three runs reported in the paper
PAPER = {'gpt-6.1-sol': dict(NE=2.77, OSR=81.0, SR=75.0, SPL=63.9), 'gpt-6-astra': dict(NE=2.89, OSR=82.7, SR=77.3, SPL=66.9)}


def report(out, episodes, model=None, show=True):
    out = Path(out)
    rows = []
    for ep in episodes:
        path = out / ('ep_' + ep) / 'SUMMARY.json'
        if path.is_file():
            summary = json.loads(path.read_text())
            if summary.get('status') == 'COMPLETE':
                rows.append(summary)
    n = len(rows)
    results = dict(episodes=n, missing=len(episodes) - n)
    if n:
        m = [r['metrics'] for r in rows]
        calls = sum(r['model_calls'] for r in rows)
        results.update(NE=sum(x['distance_to_goal'] for x in m) / n, OSR=100 * sum(x['oracle_success'] for x in m) / n,
                       SR=100 * sum(x['success'] for x in m) / n, SPL=100 * sum(x['spl'] for x in m) / n,
                       calls_per_episode=calls / n, input_tokens_per_call=sum(r['prompt_tokens'] for r in rows) / max(1, calls))
    usage = out / 'usage.jsonl'
    if usage.is_file() and n:
        results['usd_per_episode'] = sum(json.loads(line)['usd'] for line in open(usage) if line.strip()) / n
    if show:
        print('\nEvoNav-X  %s  R2R-CE-100  (%d episodes%s)' % (model or '', n, ', %d missing' % results['missing'] if results['missing'] else ''))
        print('%-10s %6s %6s %6s %6s' % ('', 'NE', 'OSR', 'SR', 'SPL'))
        if n:
            print('%-10s %6.2f %6.1f %6.1f %6.1f' % ('this run', results['NE'], results['OSR'], results['SR'], results['SPL']))
        if model in PAPER:
            p = PAPER[model]
            print('%-10s %6.2f %6.1f %6.1f %6.1f' % ('paper', p['NE'], p['OSR'], p['SR'], p['SPL']))
    return results
