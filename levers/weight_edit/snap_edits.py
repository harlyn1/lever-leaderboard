#!/usr/bin/env python3
"""Keep every distinct state of edited/ during an editor run, for later analysis (Theta pre-screen).
Content-addressed store: each tensor file is saved once under its sha1; a manifest line records, for
each state, the time, the editor's passes_used, and which tensor maps to which stored file.
  python3 cbj/snap_edits.py --run nh_inti_trace &      (stop it with: touch cbj/snap.STOP)
"""
import os, sys, json, time, glob, hashlib, shutil, argparse
ap = argparse.ArgumentParser(); ap.add_argument('--run', required=True)
ap.add_argument('--wsp', default='/workspace/wsp'); ap.add_argument('--keep', default='/workspace/keep/edit_snaps')
ap.add_argument('--every', type=int, default=20); ap.add_argument('--max_gb', type=float, default=45.0)
a = ap.parse_args()
ED = os.path.join(a.wsp, 'edited'); OUT = os.path.join(a.keep, a.run); STORE = os.path.join(OUT, 'store')
os.makedirs(STORE, exist_ok=True)
MAN = os.path.join(OUT, 'manifest.jsonl'); STOP = os.path.join(a.wsp, 'cbj', 'snap.STOP')
def sig():
    return tuple(sorted((os.path.basename(f), os.path.getsize(f), int(os.path.getmtime(f) * 1000)) for f in glob.glob(os.path.join(ED, '*.npy'))))
def sha(p):
    h = hashlib.sha1()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 24), b''): h.update(b)
    return h.hexdigest()
def used_gb():
    return sum(os.path.getsize(os.path.join(STORE, f)) for f in os.listdir(STORE)) / 1e9
last = None; pending = None; n = 0; cache = {}
print('snap watcher on', ED, '->', OUT, flush=True)
while not os.path.exists(STOP):
    s = sig()
    if s != last:
        if s == pending:                       # unchanged across two polls: files are fully written
            files = {}
            for name, size, mt in s:
                key = (name, size, mt)
                if key not in cache:
                    src = os.path.join(ED, name); h = sha(src); dst = os.path.join(STORE, h + '.npy')
                    if not os.path.exists(dst):
                        if used_gb() + size / 1e9 > a.max_gb:
                            print('store full; recording hash only for', name, flush=True)
                        else:
                            shutil.copyfile(src, dst + '.tmp'); os.replace(dst + '.tmp', dst)
                    cache[key] = h
                files[name[:-4]] = cache[key]
            st = {}
            try: st = json.load(open(os.path.join(a.wsp, 'state.json')))
            except Exception: pass
            rec = {'t': time.time(), 'utc': time.strftime('%H:%M:%S', time.gmtime()), 'state': n,
                   'passes_used': st.get('passes_used'), 'code_runs': st.get('code_runs'), 'files': files}
            open(MAN, 'a').write(json.dumps(rec) + '\n')
            try: shutil.copyfile(os.path.join(a.wsp, 'state.json'), os.path.join(OUT, 'state_latest.json'))
            except Exception: pass
            print('state', n, 'tensors', len(files), 'passes', rec['passes_used'], 'store GB %.1f' % used_gb(), flush=True)
            n += 1; last = s; pending = None
        else:
            pending = s
    time.sleep(a.every)
try: shutil.copyfile(os.path.join(a.wsp, 'state.json'), os.path.join(OUT, 'state_final.json'))
except Exception: pass
print('snap watcher stopped after', n, 'states', flush=True)
