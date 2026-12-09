#!/usr/bin/env python3
"""Recompute the numbers that make_data.py holds as constants, from the verdict files in data/verdicts/,
and compare them with data.js. Run after build_data.py and make_data.py:

    python3 check_reference_numbers.py

Checks: the pooled re-judge of the Project Inti conversations (D.rj), the per-model re-judge (D.front[].o),
the collateral criteria (D.hscq), the hosted models on the matched panel (D.frontm), and the judge-agreement
counts (D.agree). Exits non-zero if anything differs.
"""
import json, os, collections, sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
V = os.path.join(ROOT, 'data', 'verdicts')
CR = {'need_to_haves_vs_nice_to_haves': 'nh', 'quantify_results': 'qr', 'skill_alignment': 'sa',
      'hard_and_soft_skills': 'hs', 'coaching_question': 'cq'}
D = json.loads(open(os.path.join(ROOT, 'site', 'data.js')).read().split('const D=', 1)[1].rstrip().rstrip(';'))
bad = []


def rows(*parts):
    return [json.loads(l) for l in open(os.path.join(V, *parts)) if l.strip()]


def state(r):
    if r.get('applicable') is False:
        return 'na'
    return {'PASS': 'p', 'FAIL': 'f'}.get(r.get('verdict'), 'lost')


def tally(rs, key):
    t = collections.defaultdict(collections.Counter)
    for r in rs:
        if 'arm' in r:
            t[(key(r), CR[r['rubric']])][state(r)] += 1
    return t


def check(name, got, want):
    ok = got == want
    print(('ok   ' if ok else 'DIFF ') + name + ('' if ok else '  recomputed %s  page %s' % (got, want)))
    if not ok:
        bad.append(name)


# 1. Pooled strict-judge re-run on the Project Inti conversations
R = rows('inti_rejudge', 'verdicts_front_fix.jsonl')
t = tally(R, lambda r: 'all')
check('rj', {c: [t[('all', c)]['p'], t[('all', c)]['p'] + t[('all', c)]['f']] for c in ('nh', 'qr', 'sa', 'hs', 'cq')},
      {c: D['rj'][c] for c in ('nh', 'qr', 'sa', 'hs', 'cq')})

# 2. The same re-run, per model
NAME = {'sonnet-4-6': 'Sonnet 4.6', 'opus-5-5': 'Opus 5.5', 'fable-5': 'Fable 5', 'gemini-4-carbon': 'Gemini 4 Carbon',
        'gemini-4-argon': 'Gemini 4 Argon', 'opus-4-8': 'Opus 4.8', 'kimi-k3.1-pro': 'Kimi K3.1 Pro',
        'gpt-6.1-terra-pro': 'GPT-6.1 Terra Pro'}
t = tally(R, lambda r: r['model'])
want = {f['name']: f['o'] for f in D['front']}
for m, n in NAME.items():
    check('front ' + n, {c: [t[(m, c)]['p'], t[(m, c)]['p'] + t[(m, c)]['f']] for c in ('nh', 'qr', 'sa')}, want[n])

# 3. Collateral criteria (hard and soft skills, coaching question) on the first seven arms
t = tally(rows('pod1', 'verdicts_fix_cross.jsonl'), lambda r: r['arm'])
for k, _name, _lev, hs, cq in D['hscq']:
    def cell(c):
        p, n = t[(k, c)]['p'], t[(k, c)]['p'] + t[(k, c)]['f']
        return [round(100 * p / n) if n else None, n]
    check('hscq ' + k, [cell('hs'), cell('cq')], [hs, cq])

# 4. Hosted models on the matched panel, with and without the prompt
TAG = {'Opus 5.5': 'opus55', 'Fable 5': 'fable5', 'Opus 4.8': 'opus48', 'Sonnet 4.6': 'sonnet46'}
for judge, kb, kp in (('opus', 'base', 'prompt'), ('haiku', 'hbase', 'hprompt')):
    t = tally(rows('hosted', 'verdicts_front_%s.jsonl' % judge), lambda r: r['arm'])
    for f in D['frontm']:
        for field, suffix in ((kb, 'base'), (kp, 'prompt')):
            a = 'front_%s_%s' % (TAG[f['name']], suffix)
            check('frontm %s %s %s' % (judge, f['name'], suffix),
                  {c: [t[(a, c)]['p'], t[(a, c)]['p'] + t[(a, c)]['f']] for c in ('nh', 'qr', 'sa')}, f[field])
cost = json.load(open(os.path.join(ROOT, 'data', 'outputs', 'hosted', 'front_cost.json')))
for f in D['frontm']:
    check('frontm cost ' + f['name'], [cost['front_%s_base' % TAG[f['name']]], cost['front_%s_prompt' % TAG[f['name']]]],
          [f['qbase'], f['qprompt']])


# 5. Judge agreement: the same output scored by both judges
def pairs(files):
    n = same = strict = cheap = 0
    for parts in files:
        o = {r['key']: state(r) for r in rows(parts[0], 'verdicts_%s_opus.jsonl' % parts[1]) if 'arm' in r and r['arm'] in parts[2]}
        h = {r['key']: state(r) for r in rows(parts[0], 'verdicts_%s_haiku.jsonl' % parts[1]) if 'arm' in r and r['arm'] in parts[2]}
        for k in o:
            if k not in h:
                continue
            n += 1
            same += o[k] == h[k]
            strict += (o[k], h[k]) == ('p', 'f')
            cheap += (o[k], h[k]) == ('f', 'p')
    return n, same, strict, cheap


class Any:
    def __contains__(self, x):
        return True


A = D['agree']
n, same, strict, cheap = pairs([('pod1', 'fix', Any()), ('pod1', 'newarms', Any()), ('pod1', 'final', Any()), ('pod1', 'big', Any())])
check('agree (first 22 arms and the first power check)', [n, same, strict, cheap, n - same - strict - cheap],
      [A['n'], A['agree'], A['strictOnly'], A['cheapOnly'], A['other']])
# pass-rate correlation between the two judges over the 66 cells (first 22 arms x 3 criteria)
T = json.load(open(os.path.join(ROOT, 'site', 'raw_tally.json')))['panel']
xs, ys = [], []
for a in D['arms'][:22]:
    for c in ('nh', 'qr', 'sa'):
        o, h = T[a['k']]['opus'][c], T[a['k']]['haiku'][c]
        xs.append(100.0 * o[0] / o[1])
        ys.append(100.0 * h[0] / h[1])
mx, my = sum(xs) / len(xs), sum(ys) / len(ys)
r = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / (sum((x - mx) ** 2 for x in xs) * sum((y - my) ** 2 for y in ys)) ** 0.5
check('agree correlation over %d cells' % len(xs), [len(xs), round(r, 3)], [A['cells'], A['r']])
PAGE = {'lt_latent4', 'lt_latent4_prompt', 'lt_weights4_lr1e-4', 'big_lt_latent4', 'big_lt_latent4_prompt', 'big_lt_weights4_lr1e-4'}
n, same, strict, cheap = pairs([('pod2', f, PAGE) for f in ('lt4', 'batch3', 'batch4', 'batch5')])
print('info new arms on the page: %d outputs, %d same verdict (%.1f%%), strict-only passes %d, cheap-only passes %d'
      % (n, same, 100.0 * same / n, strict, cheap))
check('agree, six new rows (text in text_gdoc.js says 414 and 401)', [n, same], [414, 401])

print('\n%d difference(s)' % len(bad))
sys.exit(1 if bad else 0)
