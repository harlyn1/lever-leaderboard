import json
t=json.load(open('raw_tally.json'))
GPU=2.50; C_EDIT=33.79+(3+40/60)*GPU; C_SFT=(8/60)*GPU; C_SDPO=(25/60)*GPU
M_EDIT=220; M_SFT=8; M_SDPO=25
# trained edits (2026-12-09): 16 min of teacher replies (48 sampled, graded) + training and set-up
M_THETA=25; M_DIRECT=18; C_THETA=(M_THETA/60)*GPU; C_DIRECT=(M_DIRECT/60)*GPU
# key, name, levers, kind  (kind: m=single model, s=single edit probe, o=three routed models)
A=[('base','Qwen3-8B base',[],'m'),
('prompt','RULES prompt',['P'],'m'),
('sdpo','SDPO',['D'],'m'),
('sft','LoRA fine-tune',['F'],'m'),
('sdpo_prompt','SDPO + prompt',['D','P'],'m'),
('sft_prompt','Fine-tune + prompt',['F','P'],'m'),
('sft_sdpo','Fine-tune + SDPO',['F','D'],'m'),
('sft_sdpo_prompt','Fine-tune + SDPO + prompt',['F','D','P'],'m'),
('edit_compose','Composed edit',['E*'],'m'),
('compose_prompt','Composed edit + prompt',['E*','P'],'m'),
('compose_sdpo','Composed edit + SDPO',['E*','D'],'m'),
('compose_sdpo_prompt','Composed edit + SDPO + prompt',['E*','D','P'],'m'),
('compose_sft','Composed edit + fine-tune',['E*','F'],'m'),
('compose_sft_sdpo','Composed edit + fine-tune + SDPO',['E*','F','D'],'m'),
('compose_sft_prompt','Composed edit + fine-tune + prompt',['E*','F','P'],'m'),
('compose_all','All four levers',['E*','F','D','P'],'m'),
('edit_nh_all','Need-to-haves edit',['E'],'s'),
('edit_qr_all','Quantify edit',['E'],'s'),
('edit_sa_all','Skill-align edit',['E'],'s'),
('edit_inti_nh_all','Need-to-haves edit, run 2',['E'],'s'),
('edit','Three edits, routed',['3E'],'o'),
('edit_sft','Three edits, routed + fine-tune',['3E','F'],'o'),
('theta_edit','Theta-trained edit',['T'],'m'),
('theta_edit_prompt','Theta-trained edit + prompt',['T','P'],'m'),
('direct_edit','Direct-trained edit',['G'],'m')]
def cost(lev):
    c=0;m=0
    for l in lev:
        if l=='E': c+=C_EDIT; m+=M_EDIT
        if l in('E*','3E'): c+=3*C_EDIT; m+=3*M_EDIT
        if l=='F': c+=C_SFT; m+=M_SFT
        if l=='D': c+=C_SDPO; m+=M_SDPO
        if l=='T': c+=C_THETA; m+=M_THETA
        if l=='G': c+=C_DIRECT; m+=M_DIRECT
    return round(c,2),m
arms=[]
for k,name,lev,kind in A:
    p=t['panel'][k]; c,m=cost(lev)
    arms.append(dict(k=k,name=name,lev=lev,kind=kind,cost=c,min=m,prompt=('P' in lev),
        o={x:p['opus'][x][:2] for x in('nh','qr','sa')}, h={x:p['haiku'][x][:2] for x in('nh','qr','sa')}))
BN={'base':'Qwen3-8B base','compose':'Composed edit','compose_prompt':'Composed edit + prompt','sdpo_prompt':'SDPO + prompt','theta_edit':'Theta-trained edit','theta_edit_prompt':'Theta-trained edit + prompt','direct_edit':'Direct-trained edit'}
BL={'base':[],'compose':['E*'],'compose_prompt':['E*','P'],'sdpo_prompt':['D','P'],'theta_edit':['T'],'theta_edit_prompt':['T','P'],'direct_edit':['G']}
big=[]
for k in ('base','compose','compose_prompt','sdpo_prompt','theta_edit','theta_edit_prompt','direct_edit'):
    p=t['big'][k]; c,m=cost(BL[k])
    f=lambda v:[v[0],v[1],max(0,v[4]),v[5]]
    big.append(dict(k='big_'+k,name=BN[k],lev=BL[k],kind='m',cost=c,min=m,prompt=('P' in BL[k]),
        o={x:f(p['opus'][x]) for x in('nh','qr','sa')}, h={x:f(p['haiku'][x]) for x in('nh','qr','sa')}))
D=dict(arms=arms,big=big,
 gpu=GPU,cEdit=round(C_EDIT,2),cSft=round(C_SFT,2),cSdpo=round(C_SDPO,2),editApi=33.79,
 cTheta=round(C_THETA,2),cDirect=round(C_DIRECT,2),
 qBase=0.004,qPrompt=0.0002,
 hscq=[['base','Qwen3-8B base',[],[33,15],[0,20]],['edit','Three edits, routed',['3E'],[44,9],[0,20]],['sft','LoRA fine-tune',['F'],[40,10],[14,22]],
       ['sdpo','SDPO',['D'],[77,13],[15,20]],['prompt','RULES prompt',['P'],[70,23],[20,20]],['sdpo_prompt','SDPO + prompt',['D','P'],[75,28],[20,20]],
       ['sft_prompt','Fine-tune + prompt',['F','P'],[None,0],[23,22]]],
 inti=[["Sonnet 4.6",[71.1,873,1228],{"hs":[21.2,52],"cq":[38.9,54],"nh":[0,23],"qr":[50,24],"sa":[45,20]}],
       ["Opus 5.5",[70.8,985,1391],{"hs":[26.6,64],"cq":[21.4,42],"nh":[5.6,18],"qr":[76.5,34],"sa":[22.2,18]}],
       ["Fable 5",[70.6,966,1368],{"hs":[23.4,64],"cq":[16,50],"nh":[0,20],"qr":[76.7,30],"sa":[27.8,18]}],
       ["Gemini 4 Carbon",[69.3,852,1230],{"hs":[22,50],"cq":[33.9,56],"nh":[10,20],"qr":[37,27],"sa":[21.1,19]}],
       ["Gemini 4 Argon",[68.7,298,434],{"hs":[40,20],"cq":[33.3,18],"nh":[0,8],"qr":[57.1,7],"sa":[37.5,8]}],
       ["Opus 4.8",[68.5,900,1314],{"hs":[27.6,58],"cq":[16.7,48],"nh":[14.3,21],"qr":[65.4,26],"sa":[21.7,23]}],
       ["Kimi K3.1 Pro",[66.6,527,791],{"hs":[22.2,36],"cq":[20.8,24],"nh":[33.3,15],"qr":[28.6,21],"sa":[41.7,12]}],
       ["GPT-6.1 Terra Pro",[63.7,588,923],{"hs":[7.9,38],"cq":[15.6,32],"nh":[5.9,17],"qr":[20,20],"sa":[21.4,14]}]],
 rj={"nh":[6,85],"qr":[48,103],"sa":[19,89],"hs":[16,103],"cq":[48,157]},
 agree=dict(n=1092,agree=1042,strictOnly=32,cheapOnly=15,other=3,r=0.958,cells=66,
            panels=[['Matched panel, first 7 arms',210,202],['Matched panel, next 8 arms',240,233],['Matched panel, last 7 arms',210,191],['Power check',432,416]]),
 front=[dict(name=n,o=o,pub={c:p[c] for c in('nh','qr','sa')}) for n,o,p in [
  ("Sonnet 4.6",{"nh":[1,13],"qr":[3,10],"sa":[3,12]},{"nh":[0,23],"qr":[50,24],"sa":[45,20]}),
  ("Opus 5.5",{"nh":[2,12],"qr":[9,14],"sa":[2,13]},{"nh":[5.6,18],"qr":[76.5,34],"sa":[22.2,18]}),
  ("Fable 5",{"nh":[0,11],"qr":[8,13],"sa":[1,14]},{"nh":[0,20],"qr":[76.7,30],"sa":[27.8,18]}),
  ("Gemini 4 Carbon",{"nh":[0,10],"qr":[4,13],"sa":[4,12]},{"nh":[10,20],"qr":[37,27],"sa":[21.1,19]}),
  ("Gemini 4 Argon",{"nh":[0,10],"qr":[8,15],"sa":[2,9]},{"nh":[0,8],"qr":[57.1,7],"sa":[37.5,8]}),
  ("Opus 4.8",{"nh":[0,9],"qr":[5,12],"sa":[3,11]},{"nh":[14.3,21],"qr":[65.4,26],"sa":[21.7,23]}),
  ("Kimi K3.1 Pro",{"nh":[1,10],"qr":[7,15],"sa":[3,11]},{"nh":[33.3,15],"qr":[28.6,21],"sa":[41.7,12]}),
  ("GPT-6.1 Terra Pro",{"nh":[2,10],"qr":[4,11],"sa":[1,7]},{"nh":[5.9,17],"qr":[20,20],"sa":[21.4,14]})]],
 frontm=[{"name": "Opus 5.5", "base": {"nh": [0, 10], "qr": [9, 10], "sa": [7, 10]}, "prompt": {"nh": [10, 10], "qr": [10, 10], "sa": [10, 10]}, "hbase": {"nh": [0, 10], "qr": [9, 10], "sa": [7, 10]}, "hprompt": {"nh": [10, 10], "qr": [10, 10], "sa": [10, 10]}, "short": "O5.5", "qbase": 0.022, "qprompt": 0.0335}, {"name": "Fable 5", "base": {"nh": [0, 10], "qr": [9, 10], "sa": [8, 10]}, "prompt": {"nh": [9, 10], "qr": [10, 10], "sa": [10, 10]}, "hbase": {"nh": [0, 10], "qr": [9, 10], "sa": [7, 10]}, "hprompt": {"nh": [9, 10], "qr": [10, 10], "sa": [10, 10]}, "short": "F5", "qbase": 0.0392, "qprompt": 0.0487}, {"name": "Opus 4.8", "base": {"nh": [0, 10], "qr": [8, 10], "sa": [6, 10]}, "prompt": {"nh": [9, 10], "qr": [10, 10], "sa": [10, 10]}, "hbase": {"nh": [0, 10], "qr": [8, 10], "sa": [6, 10]}, "hprompt": {"nh": [9, 10], "qr": [10, 10], "sa": [10, 10]}, "short": "O4.8", "qbase": 0.0148, "qprompt": 0.0211}, {"name": "Sonnet 4.6", "base": {"nh": [0, 10], "qr": [9, 10], "sa": [8, 10]}, "prompt": {"nh": [8, 10], "qr": [10, 10], "sa": [10, 10]}, "hbase": {"nh": [0, 10], "qr": [9, 10], "sa": [8, 10]}, "hprompt": {"nh": [8, 10], "qr": [10, 10], "sa": [10, 10]}, "short": "S4.6", "qbase": 0.0047, "qprompt": 0.0068}],
 asof='2026-12-09 09:30 UTC')
open('data.js','w').write('const D='+json.dumps(D,separators=(',',':'))+';\n')
for a in arms: print('%-24s %-12s $%7.2f %4dmin idx %.1f'%(a['k'],''.join(a['lev']),a['cost'],a['min'],sum(100*a['o'][c][0]/a['o'][c][1] for c in('nh','qr','sa'))))
