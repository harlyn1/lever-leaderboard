import json,collections,math,os
ROOT=os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # repository root
D=os.path.join(ROOT,'data','verdicts','pod1')+os.sep
CR={'need_to_haves_vs_nice_to_haves':'nh','quantify_results':'qr','skill_alignment':'sa'}
def load(fs):
    rows=[]
    for f in fs: rows+= [json.loads(l) for l in open(D+f+'.jsonl')]
    return rows
def wilson(p,n,z=1.96):
    if n==0: return (None,None)
    ph=p/n; d=1+z*z/n; c=ph+z*z/(2*n); a=z*math.sqrt(ph*(1-ph)/n+z*z/(4*n*n))
    return (round(100*(c-a)/d,1), round(100*(c+a)/d,1))
def tally(rows):
    t=collections.defaultdict(lambda: collections.Counter())
    for r in rows:
        c=CR.get(r['rubric']); 
        if c is None: t[(r['arm'],'?'+r['rubric'])]['x']+=1; continue
        v=r.get('verdict')
        if r.get('applicable') is False: t[(r['arm'],c)]['na']+=1
        elif v=='PASS': t[(r['arm'],c)]['p']+=1
        elif v=='FAIL': t[(r['arm'],c)]['f']+=1
        else: t[(r['arm'],c)]['lost']+=1
    return t
out={}
vals=collections.Counter()
for judge,fs in [('opus',['verdicts_fix_opus','verdicts_newarms_opus','verdicts_final_opus']),('haiku',['verdicts_fix_haiku','verdicts_newarms_haiku','verdicts_final_haiku'])]:
    rows=load(fs)
    for r in rows: vals[(judge,str(r.get('verdict')),r.get('applicable'))]+=1
    t=tally(rows)
    for (arm,c),k in t.items():
        out.setdefault(arm,{}).setdefault(judge,{})[c]=[k['p'],k['p']+k['f'],k['na'],k['lost']]
big={}
for judge,fs in [('opus',['verdicts_big_opus']),('haiku',['verdicts_big_haiku'])]:
    rows=load(fs)
    for r in rows: vals[('big'+judge,str(r.get('verdict')),r.get('applicable'))]+=1
    t=tally(rows)
    for (arm,c),k in t.items():
        n=k['p']+k['f']
        big.setdefault(arm.replace('big_',''),{}).setdefault(judge,{})[c]=[k['p'],n,k['na'],k['lost'],*wilson(k['p'],n)]
# ---- arms added 2026-12-09 (second pod): trained edits, Theta item 3. Verdict files in data/verdicts/pod2/.
P2=os.path.join(ROOT,'data','verdicts','pod2')+os.sep
REN={'lt_latent4':'theta_edit','lt_latent4_prompt':'theta_edit_prompt','lt_weights4_lr1e-4':'direct_edit'}
RENB={'big_lt_latent4':'theta_edit','big_lt_latent4_prompt':'theta_edit_prompt','big_lt_weights4_lr1e-4':'direct_edit'}
def load2(names):
    rows=[]
    for f in names: rows+=[json.loads(l) for l in open(P2+f+'.jsonl')]
    return rows
pod2={}
for judge,suf in (('opus','opus'),('haiku','haiku')):
    rows=load2(['verdicts_lt4_'+suf,'verdicts_batch3_'+suf,'verdicts_batch4_'+suf,'verdicts_batch5_'+suf])
    assert all('arm' in r for r in rows), 'judge error rows present'
    t=tally(rows)
    for (arm,c),k in t.items():
        assert not c.startswith('?')
        n=k['p']+k['f']
        if arm in REN:
            assert n+k['na']+k['lost']==10,(arm,c,dict(k))
            out.setdefault(REN[arm],{}).setdefault(judge,{})[c]=[k['p'],n,k['na'],k['lost']]
        elif arm in RENB:
            assert n+k['na']+k['lost'] in (40,28),(arm,c,dict(k))
            big.setdefault(RENB[arm],{}).setdefault(judge,{})[c]=[k['p'],n,k['na'],k['lost'],*wilson(k['p'],n)]
        pod2.setdefault(arm,{}).setdefault(judge,{})[c]=[k['p'],n,k['na'],k['lost']]
        vals[('pod2'+judge,arm.startswith('big_'),str(r.get('verdict')) if False else '')]+=0
print(dict(vals))
json.dump({'panel':out,'big':big,'pod2':pod2},open('raw_tally.json','w'),indent=1)
for arm,v in out.items():
    def fmt(j): return ' '.join('%s %d/%d%s'%(c,v[j][c][0],v[j][c][1],('(na%d,lost%d)'%(v[j][c][2],v[j][c][3]) if v[j][c][2] or v[j][c][3] else '')) for c in ('nh','qr','sa'))
    print('%-22s O: %-40s H: %s'%(arm,fmt('opus'),fmt('haiku')))
for arm,v in big.items():
    for j in v: print('BIG',arm,j,{c:v[j][c] for c in ('nh','qr','sa')})
