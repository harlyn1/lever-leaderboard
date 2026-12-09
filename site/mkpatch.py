import difflib, json, hashlib, sys, os
old=open('levers_candidate.prev.html',encoding='utf-8').read(); new=open('levers_candidate.html',encoding='utf-8').read()
ol=old.splitlines(True); nl=new.splitlines(True)
prog=[]; ins=[]
def copy(a,b):
    if b>a:
        if prog and isinstance(prog[-1],list) and prog[-1][1]==a: prog[-1][1]=b
        else: prog.append([a,b])
def insert(t):
    if t:
        if prog and isinstance(prog[-1],int): ins[prog[-1]]+=t
        else: ins.append(t); prog.append(len(ins)-1)
off=[0]
for l in ol: off.append(off[-1]+len(l))
sm=difflib.SequenceMatcher(None,ol,nl,autojunk=False)
for tag,i1,i2,j1,j2 in sm.get_opcodes():
    if tag=='equal': copy(off[i1],off[i2]); continue
    a=''.join(ol[i1:i2]); b=''.join(nl[j1:j2]); base=off[i1]
    if not a: insert(b); continue
    cm=difflib.SequenceMatcher(None,a,b,autojunk=False)
    for t,x1,x2,y1,y2 in cm.get_opcodes():
        if t=='equal' and x2-x1>=24: copy(base+x1,base+x2)
        elif t=='equal': insert(b[y1:y2])
        else: insert(b[y1:y2])
# verify
out=''.join(old[p[0]:p[1]] if isinstance(p,list) else ins[p] for p in prog)
assert out==new
def h31(t):
    h=0
    for ch in t: h=(h*31+ord(ch))&0xFFFFFFFF
    return h
sha=lambda t:hashlib.sha256(t.encode('utf-8')).hexdigest()
SEP='@@@@#'
assert all(SEP not in t and 'E]]]' not in t and '[[[B' not in t and '*~~/' not in t for t in ins)
tot=sum(len(t) for t in ins); print('prog items',len(prog),'inserts',len(ins),'insert chars',tot,'max',max(len(t) for t in ins))
# group inserts into chunks of <= 9000 chars
groups=[];cur=[];n=0
for i,t in enumerate(ins):
    if cur and n+len(t)>9000: groups.append(cur);cur=[];n=0
    cur.append(i); n+=len(t)
if cur: groups.append(cur)
meta={'old_sha':sha(old),'new_sha':sha(new),'old_len':len(old),'new_len':len(new),'groups':[]}
for gi,g in enumerate(groups):
    body=SEP.join(ins[i] for i in g).replace('*/','*~~/')
    open('patch3/g%d.txt'%gi,'w',encoding='utf-8').write(body)
    meta['groups'].append({'first':g[0],'n':len(g),'len':len(SEP.join(ins[i] for i in g)),'h':h31(SEP.join(ins[i] for i in g))})
json.dump(prog,open('patch3/prog.json','w'),separators=(',',':')); json.dump(meta,open('patch3/meta.json','w'),indent=1)
print(json.dumps(meta)); print('prog json chars',len(json.dumps(prog,separators=(',',':'))))
print('nonascii in inserts',sorted(set(ch for t in ins for ch in t if ord(ch)>126)))
