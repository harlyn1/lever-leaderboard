// ------------------------------------------------------------------ helpers
const CR=['nh','qr','sa'];
const CRN={nh:'Need-to-haves',qr:'Quantify',sa:'Skill-align',hs:'Hard and soft skills',cq:'Coaching question'};
const $=id=>document.getElementById(id);
const esc=s=>String(s).replace(/&/g,'&amp;').replace(/</g,'&lt;');
const rate=a=>a&&a[1]?100*a[0]/a[1]:null;
const VIEWS=[
  {k:'index',lab:'Lever Index',set:'arms',max:300,unit:'',col:'INDEX',ico:'<path d="M9 2v14M2 9h14M4 4l10 10M14 4L4 14"/>'},
  {k:'nh',lab:'Need-to-haves',set:'arms',max:100,unit:'%',col:'PASS',ico:'<path d="M9 2l6 2v5c0 3.5-2.6 6-6 7-3.4-1-6-3.5-6-7V4z"/><path d="M6.3 9l2 2 3.5-3.8"/>'},
  {k:'qr',lab:'Quantify',set:'arms',max:100,unit:'%',col:'PASS',ico:'<path d="M3 15V9M7.5 15V4M12 15v-8M16 15v-4"/>'},
  {k:'sa',lab:'Skill-align',set:'arms',max:100,unit:'%',col:'PASS',ico:'<rect x="2.5" y="5.5" width="13" height="9.5" rx="1.5"/><path d="M6.5 5.5V4a1 1 0 011-1h3a1 1 0 011 1v1.5"/>'},
  {k:'big',lab:'Power check',set:'big',max:300,unit:'',col:'INDEX',ico:'<circle cx="9" cy="9" r="6.5"/><path d="M9 5.5V9l2.5 1.5"/>'}
];
const VIEW=k=>VIEWS.find(v=>v.k===k);
let S={view:'index',mode:'query',page:'overview',judge:'o',sort:'score',dir:-1};

function score(a,view,j){
  const s=a[j||'o'];
  if(view==='index'||view==='big') return CR.reduce((t,c)=>t+rate(s[c]),0);
  return rate(s[view]);
}
function pool(view){return view==='big'?D.big:D.arms.filter(a=>a.kind!=='o');}
function ranked(view,j){
  return pool(view).slice().sort((a,b)=>score(b,view,j)-score(a,view,j)||a.cost-b.cost||a.min-b.min||a.lev.length-b.lev.length||a.name.localeCompare(b.name));
}
const HOSTED=D.frontm.flatMap(f=>[
  {k:'h_'+f.short+'_p',name:f.name+' + prompt',short:f.short,lev:['P'],kind:'h',cost:0,min:0,prompt:true,o:f.prompt,h:f.hprompt,q:f.qprompt},
  {k:'h_'+f.short+'_b',name:f.name+', no prompt',short:f.short,lev:[],kind:'h',cost:0,min:0,prompt:false,o:f.base,h:f.hbase,q:f.qbase}]);
const qOf=a=>a.kind==='h'?a.q:D.qBase+(a.prompt?D.qPrompt:0);
const fQ=q=>'$'+q.toFixed(4);
const xOf=(a,mode)=>mode==='query'?qOf(a):mode==='cost'?a.cost:a.min;
function poolAll(view){return view==='big'?D.big:D.arms.filter(a=>a.kind!=='o').concat(HOSTED);}
function rankedAll(view,j){
  return poolAll(view).slice().sort((a,b)=>score(b,view,j)-score(a,view,j)||a.cost-b.cost||a.min-b.min||qOf(a)-qOf(b)||a.lev.length-b.lev.length||a.name.localeCompare(b.name));
}
function frontier(view,mode,j){
  const p=poolAll(view).slice().sort((a,b)=>xOf(a,mode)-xOf(b,mode)||score(b,view,j)-score(a,view,j)||qOf(a)-qOf(b)||a.lev.length-b.lev.length);
  const out=[];let best=-1;
  p.forEach(a=>{const s=score(a,view,j);if(s>best+1e-9){out.push(a);best=s;}});
  return out;
}
const fScore=(v,view)=>VIEW(view).unit==='%'?Math.round(v)+'%':String(Math.round(v));
const fCost=c=>c===0?'$0':'$'+c.toFixed(2);
function fTime(m){if(m===0)return '0 min';if(m<60)return m+' min';const h=Math.floor(m/60),r=m%60;return h+' h'+(r?' '+r+' min':'');}
function glyph(lev,big){
  const has=l=>lev.includes(l);
  const e=has('E*')?'E*':has('3E')?'3E':has('E')?'E':has('T')?'T':has('G')?'G':'';
  return `<span class="lv${big?' big':''}" aria-label="levers: ${lev.join(' ')||'none'}">`+
    `<i class="e${e?' y':''}">${e||'E'}</i><i class="${has('F')?'y':''}">F</i><i class="${has('D')?'y':''}">D</i><i class="${has('P')?'y':''}">P</i></span>`;
}
const code=lev=>lev.length?lev.join(''):'–';

// ------------------------------------------------------------------ nav
const PAGES=[['overview','Overview'],['leaderboards','All Leaderboards'],['fit','Lever fit'],['next','Next steps'],['methodology','Methodology']];
function go(p,anchor){
  S.page=p;
  PAGES.forEach(([k])=>$('p-'+k).classList.toggle('on',k===p));
  [...$('nav').children].forEach(b=>b.classList.toggle('on',b.dataset.k===p));
  if(location.hash.slice(1).split('/')[0]!==p) history.replaceState(null,'','#'+p);
  if(anchor){const el=$(anchor);if(el){el.scrollIntoView();return;}}
  window.scrollTo(0,0);
}
function initNav(){
  if(T.stackTab&&!PAGES.some(p=>p[0]==='stack'))PAGES.splice(1,0,['stack','Stack chart']);
  $('nav').innerHTML=PAGES.map(([k,l])=>`<button data-k="${k}">${l}</button>`).join('');
  $('nav').addEventListener('click',e=>{const b=e.target.closest('button');if(b)go(b.dataset.k);});
  if(T.style)$('styleBadge').textContent=T.style;else $('styleBadge').style.display='none';
  $('foot').innerHTML=`<span>Index Scenario Lab</span><span>Data as of ${D.asof}</span>${T.style?`<span>Text style: ${T.style}</span>`:''}<span>${T.foot}</span>`;
}

// ------------------------------------------------------------------ overview
function renderOverview(){
  const V=VIEW(S.view), j='o';
  $('pills').innerHTML=VIEWS.map(v=>`<button data-k="${v.k}" class="${v.k===S.view?'on':''}"><svg width="18" height="18" viewBox="0 0 18 18">${v.ico}</svg>${v.lab}</button>`).join('');
  const R=rankedAll(S.view,j), top=R[0], sTop=score(top,S.view,j);
  const ties=R.filter(a=>a!==top&&Math.abs(score(a,S.view,j)-sTop)<1e-9);
  const base=pool(S.view).find(a=>a.lev.length===0), sBase=score(base,S.view,j);
  const u=V.unit==='%'?'pct':'idx';
  const card=(lab,tip,a,sub)=>`<div class="pick"><div class="eyebrow">${lab}<span class="info" tabindex="0" data-tip="${esc(tip)}">i</span></div>`+
    `<div class="pickname">${glyph(a.lev,1)}<h2>${a.name}</h2></div><div class="picksub">${sub}</div></div>`;
  const s1=top.kind==='h'?T.ov.subHosted(fScore(sTop,S.view),u,fQ(qOf(top)),ties.length)
    :ties.length? T.ov.subTie(fScore(sTop,S.view),u,ties.length,fCost(top.cost),ties[0].name,fCost(ties[0].cost))
    : T.ov.subLead(fScore(sTop,S.view),u,Math.round(sTop-score(R[1],S.view,j)));
  let c2,c3;
  if(S.view==='big'){
    const wOnly=R.find(a=>!a.prompt&&a!==top)||R.find(a=>!a.prompt);
    const free=R.find(a=>a.cost===0&&a!==top&&a!==wOnly)||R.find(a=>a.cost===0), sF=score(free,S.view,j);
    c2=card('Weights only',T.ov.info.weights,wOnly,T.ov.subWeights(fScore(score(wOnly,S.view,j),S.view),u,fCost(wOnly.cost),fTime(wOnly.min)));
    c3=card('No build cost',T.ov.info.free,free,free===base?T.ov.subBase(fScore(sF,S.view),u):T.ov.subFree(fScore(sF,S.view),u,Math.round(sF-sBase)));
  }else{
    const A8=ranked(S.view,j), self=A8[0], free=A8.find(a=>a.cost===0&&a!==self)||A8.find(a=>a.cost===0), sF=score(free,S.view,j);
    c2=card('Self-hosted',T.ov.info.self,self,T.ov.subSelf(fScore(score(self,S.view,j),S.view),u,fCost(self.cost),fQ(qOf(self))));
    c3=card('No build cost',T.ov.info.free,free,free===base?T.ov.subBase(fScore(sF,S.view),u):T.ov.subFree(fScore(sF,S.view),u,Math.round(sF-sBase)));
  }
  $('picks').innerHTML=card('Frontier',T.ov.info.frontier,top,s1)+c2+c3;
  $('chartTitle').textContent='Pareto Frontier: '+V.lab;
  $('chartLegend').innerHTML=`<span><i class="sw" style="background:var(--blue)"></i>Best score for the cost</span>`+
    `<span><i class="sw" style="background:var(--dom)"></i>8B arms</span>`+
    (S.view==='big'?'':`<span><i class="sw" style="background:var(--dom);border-radius:50%"></i>Hosted models</span><span><i class="sw" style="border:1.5px solid var(--domline);background:#fff"></i>Three routed models</span>`)+
    `<span><svg width="20" height="8"><line x1="0" y1="4" x2="20" y2="4" stroke="#8c867e" stroke-width="1.5" stroke-dasharray="4 3"/></svg>Frontier models</span>`;
  $('modeSeg').innerHTML=[['query','Cost per query'],['cost','Build cost'],['time','Build time']].map(m=>`<button data-m="${m[0]}" class="${S.mode===m[0]?'on':''}">${m[1]}</button>`).join('');
  $('axCap').textContent=S.mode==='query'?T.ov.axisQuery:S.mode==='cost'?T.ov.axisCost:T.ov.axisTime;
  drawPareto();
  // top table
  const F=new Set(frontier(S.view,S.mode,j).map(a=>a.k));
  const rows=R.slice(0,15).map((a,i)=>`<tr><td class="nm"><div class="nmrow"><span class="rk r${i+1}">${i+1}</span>${glyph(a.lev)}<span class="t">${a.name}${a.kind==='h'?' <span class="tag" style="margin-left:2px">hosted</span>':''}${F.has(a.k)?'<i class="dot" title="Best score for the cost"></i>':''}</span></div></td>`+
    `<td>${fScore(score(a,S.view,j),S.view)}</td><td>${fQ(qOf(a))}</td><td>${fCost(a.cost)}</td></tr>`).join('');
  $('top15').innerHTML=`<thead><tr><th>Top ${Math.min(15,R.length)}</th><th>${V.col}</th><th>$/query</th><th>Build $</th></tr></thead><tbody>${rows}</tbody>`;
  $('viewAll').textContent='View all leaderboards';
  $('ovFind').innerHTML=T.ov.find[S.view];
  $('ovRead').innerHTML=T.ov.read;
  $('ovNote').innerHTML=T.ov.note;
  ['ovFind','ovRead','ovNote'].forEach(id=>{$(id).style.display=T.lean?'none':'';});
}

function drawPareto(){
  const V=VIEW(S.view), j='o', mode=S.mode;
  const W=780,H=540,L=54,Rm=18,Tm=30,B=44;
  const X1=W-Rm-10, XZ=L+30, X0=mode==='query'?L+26:L+92, YB=H-B, YT=Tm;
  const lo=mode==='query'?0.003:mode==='cost'?0.1:1, hi=mode==='query'?0.07:mode==='cost'?300:1000;
  const xv=a=>xOf(a,mode);
  const x=v=>v<=0?XZ:X0+(Math.log10(v)-Math.log10(lo))/(Math.log10(hi)-Math.log10(lo))*(X1-X0);
  const ymax=V.max*1.09, y=v=>YB-(v/ymax)*(YB-YT);
  const ticks=mode==='query'?[[0.005,'$0.005'],[0.01,'$0.01'],[0.02,'$0.02'],[0.05,'$0.05']]:mode==='cost'?[[0,'$0'],[0.1,'$0.10'],[1,'$1'],[10,'$10'],[100,'$100']]:[[0,'0'],[1,'1 min'],[10,'10 min'],[60,'1 h'],[600,'10 h']];
  const ystep=V.max===300?50:20;
  let g='';
  for(let v=0;v<=V.max;v+=ystep){
    g+=`<line x1="${L}" x2="${W-Rm}" y1="${y(v)}" y2="${y(v)}" stroke="#ebe6de" stroke-width="1"/>`+
       `<text x="${L-12}" y="${y(v)+4.5}" text-anchor="end" font-family="var(--mono)" font-size="12.5" fill="#55514b">${v}${V.unit}</text>`;
  }
  g+=`<line x1="${L}" x2="${W-Rm}" y1="${YB}" y2="${YB}" stroke="#bdb7ae" stroke-width="1"/><line x1="${L}" x2="${L}" y1="${YT-8}" y2="${YB}" stroke="#ebe6de"/>`;
  // axis break between the zero gutter and the log scale
  const xb=(XZ+X0)/2+6;
  if(mode!=='query') g+=`<rect x="${xb-5}" y="${YB-5}" width="10" height="10" fill="#fff"/><path d="M${xb-6} ${YB+5}l4-10M${xb+2} ${YB+5}l4-10" stroke="#8a857d" stroke-width="1.2" fill="none"/>`;
  ticks.forEach(([v,l])=>{g+=`<line x1="${x(v)}" x2="${x(v)}" y1="${YB}" y2="${YB+5}" stroke="#bdb7ae"/><text x="${x(v)}" y="${YB+24}" text-anchor="middle" font-family="var(--mono)" font-size="12.5" fill="#55514b">${l}</text>`;});
  // reference: frontier models, same judge (pooled)
  const refv=(S.view==='index'||S.view==='big')?CR.reduce((t,c)=>t+rate(D.rj[c]),0):rate(D.rj[S.view]);
  g+=`<line x1="${L}" x2="${W-Rm}" y1="${y(refv)}" y2="${y(refv)}" stroke="#8c867e" stroke-width="1.3" stroke-dasharray="5 4"/>`;
  const refLab=T.ov.ref(V.unit==='%'?refv.toFixed(1)+'%':refv.toFixed(0)), refW=refLab.length*6.65+12;
  // points
  const all=(S.view==='big'?D.big:D.arms.concat(HOSTED)).map(a=>({a,px:x(xv(a)),py:y(score(a,S.view,j)),s:score(a,S.view,j)}));
  let refBox=null;
  for(const c of [[W-Rm-refW,y(refv)-21],[W-Rm-refW,y(refv)+5],[L+150,y(refv)-21],[L+150,y(refv)+5],[L+330,y(refv)-21],[L+330,y(refv)+5]]){
    const b={x:c[0],y:c[1],w:refW,h:17};
    if(b.y+b.h>YB-2) continue;
    if(all.some(p=>p.px>b.x-8&&p.px<b.x+b.w+8&&p.py>b.y-8&&p.py<b.y+b.h+8)) continue;
    refBox=b;break;
  }
  if(!refBox) refBox={x:W-Rm-refW,y:y(refv)-21,w:refW,h:17};
  g+=`<rect x="${refBox.x}" y="${refBox.y}" width="${refW}" height="17" fill="#fff" opacity=".92"/><text x="${refBox.x+refW-5}" y="${refBox.y+13}" text-anchor="end" font-family="var(--mono)" font-size="11" fill="#55514b">${refLab}</text>`;
  const Fr=frontier(S.view,mode,j), FK=new Set(Fr.map(a=>a.k));
  const fp=Fr.map(a=>all.find(p=>p.a===a));
  // frontier line
  let d=`M${L} ${fp[0].py}L${fp[0].px} ${fp[0].py}`;
  fp.slice(1).forEach(p=>d+=`L${p.px} ${p.py}`);
  d+=`L${W-Rm} ${fp[fp.length-1].py}`;
  let dom='',fr='';
  all.filter(p=>!FK.has(p.a.k)).forEach(p=>{
    dom+=p.a.kind==='o'
      ?`<rect x="${p.px-4.5}" y="${p.py-4.5}" width="9" height="9" rx="1.5" fill="#fff" stroke="#8c867e" stroke-width="1.5"/>`
      :p.a.kind==='h'?`<circle cx="${p.px}" cy="${p.py}" r="5.5" fill="#d8d3cc" stroke="#fff" stroke-width="1"/>`
      :`<rect x="${p.px-5}" y="${p.py-5}" width="10" height="10" rx="1.5" fill="#d8d3cc" stroke="#fff" stroke-width="1"/>`;
  });
  // labels with simple collision avoidance
  const boxes=fp.map(p=>({x:p.px-15,y:p.py-13,w:30,h:26}));
  boxes.push(refBox);
  const hit=(a,b)=>a.x<b.x+b.w&&a.x+a.w>b.x&&a.y<b.y+b.h&&a.y+a.h>b.y;
  let labs='';
  const place=(p,isF)=>{
    const t=p.a.name, w=t.length*6.7+18, h=24, off=isF?20:12;
    const cands=[{x:p.px-w/2,y:p.py-off-h-4},{x:p.px-w/2,y:p.py+off+4},{x:p.px+off+4,y:p.py-h/2},{x:p.px-off-4-w,y:p.py-h/2},{x:p.px-w+10,y:p.py-off-h-4},{x:p.px-10,y:p.py+off+4},{x:p.px-10,y:p.py-off-h-4},{x:p.px-w+10,y:p.py+off+4}];
    for(const c of cands){
      const b={x:Math.min(Math.max(c.x,L+4),W-Rm-w-2),y:c.y,w,h};
      if(b.y<2||b.y+h>YB-4) continue;
      if(boxes.some(o=>hit(b,o))) continue;
      boxes.push(b);
      const cx=b.x+w/2, cy=b.y+h/2;
      labs+=`<line x1="${p.px}" y1="${p.py}" x2="${Math.min(Math.max(p.px,b.x+8),b.x+w-8)}" y2="${cy}" stroke="${isF?'#1a73e8':'#bdb7ae'}" stroke-width="1"/>`+
            `<rect x="${b.x}" y="${b.y}" width="${w}" height="${h}" rx="5" fill="#fff" stroke="#e3ded6"/>`+
            `<text x="${cx}" y="${cy+4.3}" text-anchor="middle" font-family="var(--sans)" font-size="12.5" fill="#1f1d1a">${t}</text>`;
      return;
    }
  };
  fp.forEach(p=>place(p,1));
  const extra=S.view==='big'?['big_base','big_compose','big_compose_prompt']:S.view==='index'?['sdpo_prompt','edit_compose','base']:['sdpo_prompt','base'];
  extra.forEach(k=>{const p=all.find(q=>q.a.k===k);if(p&&!FK.has(k))place(p,0);});
  fp.forEach(p=>{
    const c=p.a.kind==='h'?p.a.short:code(p.a.lev);
    fr+=`<rect x="${p.px-13}" y="${p.py-11}" width="26" height="22" rx="4" fill="#fff" stroke="#1a73e8" stroke-width="2"/>`+
        `<text x="${p.px}" y="${p.py+3.5}" text-anchor="middle" font-family="var(--mono)" font-weight="500" font-size="${c.length>2?8:10}" fill="#1f1d1a">${c}</text>`;
  });
  // hover groups
  const groups=[];
  all.forEach(p=>{const gq=groups.find(q=>Math.abs(q.px-p.px)<9&&Math.abs(q.py-p.py)<9);if(gq)gq.items.push(p);else groups.push({px:p.px,py:p.py,items:[p]});});
  let hits='';
  groups.forEach((q,i)=>{hits+=`<circle cx="${q.px}" cy="${q.py}" r="14" fill="transparent" data-g="${i}" tabindex="0" style="cursor:pointer;outline:none"/>`;});
  const svg=`<svg viewBox="0 0 ${W} ${H}" role="img" aria-label="${esc($('chartTitle').textContent)}">${g}`+
    `${dom}<path d="${d}" fill="none" stroke="#1a73e8" stroke-width="2" stroke-linejoin="round"/>${labs}${fr}`+
    `<circle id="hov" r="9" fill="none" stroke="#1f1d1a" stroke-width="1.5" style="display:none"/>${hits}</svg>`;
  const wrap=$('chartWrap'), tip=$('tip');
  [...wrap.querySelectorAll('svg')].forEach(n=>n.remove());
  wrap.insertAdjacentHTML('afterbegin',svg);
  const sv=wrap.querySelector('svg'), hov=sv.querySelector('#hov');
  const show=el=>{
    const q=groups[+el.dataset.g];
    tip.innerHTML=q.items.sort((a,b)=>b.s-a.s).map(p=>`<b>${p.a.name}${p.a.kind==='o'?' (3 models)':''}</b>`+
      `<div class="r"><span>${V.lab}</span><span>${fScore(p.s,S.view)}</span></div>`+
      `<div class="r"><span>Cost per query</span><span>${fQ(qOf(p.a))}</span></div>`+
      `<div class="r"><span>Build cost</span><span>${fCost(p.a.cost)}</span></div>`+
      `<div class="r"><span>Build time</span><span>${fTime(p.a.min)}</span></div>`).join('<div class="sep"></div>');
    tip.style.display='block';
    const k=sv.clientWidth/W, tx=q.px*k, ty=q.py*k, sl=wrap.scrollLeft, vw=wrap.clientWidth;
    const tw=tip.offsetWidth, th=tip.offsetHeight;
    tip.style.left=Math.max(sl,Math.min(sl+vw-tw,(tx-sl)>vw/2?tx-tw-16:tx+16))+'px';
    tip.style.top=Math.max(0,Math.min(sv.clientHeight-th,ty-th/2))+'px';
    hov.setAttribute('cx',q.px);hov.setAttribute('cy',q.py);hov.setAttribute('r',q.items.some(p=>FK.has(p.a.k))?18:9);hov.style.display='';
  };
  const hide=()=>{tip.style.display='none';hov.style.display='none';};
  sv.querySelectorAll('circle[data-g]').forEach(c=>{c.addEventListener('mouseenter',()=>show(c));c.addEventListener('focus',()=>show(c));c.addEventListener('mouseleave',hide);c.addEventListener('blur',hide);});
}

// ------------------------------------------------------------------ all leaderboards
function ciFig(j){
  // forest plot: one row per arm, one panel per criterion; dot = pass rate, line = Wilson 95% interval
  const R=ranked("big",j), W=1000, LW=196, pw=220, gap=48, rowH=30, top=34, H=top+R.length*rowH+30;
  let s='';
  R.forEach((a,i)=>{const yy=top+i*rowH+12;
    s+=`<text x="0" y="${yy+4}" font-family="var(--sans)" font-size="13" fill="#1f1d1a">${a.name}</text>`;
    if(i) s+=`<line x1="0" x2="${W}" y1="${yy-rowH/2}" y2="${yy-rowH/2}" stroke="#f2eee8"/>`;});
  CR.forEach((c,ci)=>{
    const x0=LW+ci*(pw+gap)+12, x=v=>x0+v/100*pw;
    s+=`<text x="${x0}" y="14" font-family="var(--sans)" font-size="13" font-weight="600" fill="#1f1d1a">${CRN[c]}</text>`;
    [0,25,50,75,100].forEach(v=>{s+=`<line x1="${x(v)}" x2="${x(v)}" y1="${top-6}" y2="${H-26}" stroke="#ebe6de"/><text x="${x(v)}" y="${H-10}" text-anchor="middle" font-family="var(--mono)" font-size="11" fill="#55514b">${v}%</text>`;});
    R.forEach((a,i)=>{
      const v=a[j][c], r=rate(v), yy=top+i*rowH+12;
      s+=`<line x1="${x(v[2])}" x2="${x(v[3])}" y1="${yy}" y2="${yy}" stroke="#1a73e8" stroke-width="2" stroke-linecap="round"/>`+
         `<circle cx="${x(r)}" cy="${yy}" r="5" fill="#1a73e8" stroke="#fff" stroke-width="2"><title>${a.name}, ${CRN[c]}: ${v[0]}/${v[1]} = ${r.toFixed(1)}% (95% interval ${v[2]}–${v[3]})</title></circle>`;
    });
  });
  return `<svg viewBox="-4 0 ${W+16} ${H}" style="display:block;width:100%;min-width:720px;height:auto" role="img" aria-label="Pass rates with 95% intervals">${s}</svg>`;
}
function renderLB(){
  const j=S.judge;
  const R=ranked('index',j), rk=new Map(R.map((a,i)=>[a.k,i+1]));
  const baseS=score(D.arms[0],'index',j);
  const cols=[['rank','#','l'],['name','Arm','l'],['nh','NH'],['qr','QR'],['sa','SA'],['score','Index'],['other',j==='o'?'Cheap judge':'Strict judge'],['cost','Build $'],['min','Build time'],['roi','Pts per $'],['q','$ per query']];
  const val=(a,k)=>k==='rank'?(rk.get(a.k)||99):k==='name'?a.name:k==='score'?score(a,'index',j):k==='other'?score(a,'index',j==='o'?'h':'o'):k==='cost'?a.cost:k==='min'?a.min:
    k==='roi'?(a.cost?(score(a,'index',j)-baseS)/a.cost:(a.lev.length?1e9:-1e9)):k==='q'?D.qBase+(a.prompt?D.qPrompt:0):rate(a[j][k]);
  const rows=D.arms.slice().sort((a,b)=>{const va=val(a,S.sort),vb=val(b,S.sort);return (typeof va==='string'?va.localeCompare(vb):va-vb)*S.dir||(rk.get(a.k)||99)-(rk.get(b.k)||99);});
  const cell=(a,c)=>{const v=a[j][c];return `${Math.round(rate(v))}%${v[1]!==10?` <small>${v[0]}/${v[1]}</small>`:''}`;};
  const body=rows.map(a=>{
    const s=score(a,'index',j), roi=a.cost?((s-baseS)/a.cost):null;
    return `<tr class="${a.kind==='o'?'unr':''}"><td class="l">${a.kind==='o'?'–':rk.get(a.k)}</td>`+
      `<td class="l"><div class="nmrow">${glyph(a.lev)}<span class="t">${a.name}${a.kind==='o'?'<span class="tag">3 models</span>':a.kind==='s'?'<span class="tag">single edit</span>':''}</span></div></td>`+
      `<td>${cell(a,'nh')}</td><td>${cell(a,'qr')}</td><td>${cell(a,'sa')}</td><td><b>${Math.round(s)}</b></td><td>${Math.round(score(a,'index',j==='o'?'h':'o'))}</td>`+
      `<td>${fCost(a.cost)}</td><td>${fTime(a.min)}</td><td>${roi===null?(a.lev.length?'free':'–'):(roi>=0?'+':'−')+Math.abs(roi).toFixed(roi>=10||roi<=-10?0:2)}</td><td>$${(D.qBase+(a.prompt?D.qPrompt:0)).toFixed(4)}</td></tr>`;
  }).join('');
  const head=cols.map(([k,l,cl])=>`<th class="srt ${cl||''} ${S.sort===k?'on':''}" data-s="${k}">${l}${S.sort===k?(S.dir<0?' ↓':' ↑'):''}</th>`).join('');
  // power check table
  const bigRows=ranked('big',j).map((a,i)=>{
    const c=x=>{const v=a[j][x];return `<td>${rate(v).toFixed(1)}% <small>${v[0]}/${v[1]}</small></td><td><small>${v[2].toFixed(1)}–${v[3].toFixed(1)}</small></td>`;};
    return `<tr><td class="l">${i+1}</td><td class="l"><div class="nmrow">${glyph(a.lev)}<span class="t">${a.name}</span></div></td>${c('nh')}${c('qr')}${c('sa')}<td><b>${Math.round(score(a,'big',j))}</b></td></tr>`;}).join('');
  // specificity
  const tgt={edit_nh_all:'nh',edit_qr_all:'qr',edit_sa_all:'sa',edit_inti_nh_all:'nh'};
  const specRows=D.arms.filter(a=>a.kind==='s').map(a=>`<tr><td class="l"><div class="nmrow">${glyph(a.lev)}<span class="t">${a.name}</span></div></td><td class="l">${CRN[tgt[a.k]]}</td>`+
    CR.map(c=>`<td>${tgt[a.k]===c?'<span class="tgt">':''}${Math.round(rate(a[j][c]))}%${tgt[a.k]===c?'</span>':''}</td>`).join('')+`<td><b>${Math.round(score(a,'index',j))}</b></td></tr>`).join('')+
    `<tr class="unr"><td class="l"><div class="nmrow">${glyph([])}<span class="t">Qwen3-8B base</span></div></td><td class="l">–</td>${CR.map(c=>`<td>${Math.round(rate(D.arms[0][j][c]))}%</td>`).join('')}<td>${Math.round(baseS)}</td></tr>`;
  const coll=D.hscq.map(r=>{const f=v=>v[0]===null?'n/a <small>0/30</small>':`${v[0]}% <small>n=${v[1]}</small>`;return `<tr><td class="l"><div class="nmrow">${glyph(r[2])}<span class="t">${r[1]}${r[0]==='edit'?'<span class="tag">3 models</span>':''}</span></div></td><td>${f(r[3])}</td><td>${f(r[4])}</td></tr>`;}).join('');
  const fr=D.inti.map(m=>`<tr><td class="l">${m[0]}</td><td><b>${m[1][0].toFixed(1)}%</b> <small>${m[1][1]}/${m[1][2]}</small></td>`+['nh','qr','sa','hs','cq'].map(c=>`<td>${m[2][c][0].toFixed(1)}% <small>n=${m[2][c][1]}</small></td>`).join('')+`</tr>`).join('')+
    `<tr><td class="l"><b>${T.lb.front.pooled}</b></td><td>–</td>`+['nh','qr','sa','hs','cq'].map(c=>`<td><b>${rate(D.rj[c]).toFixed(1)}%</b> <small>${D.rj[c][0]}/${D.rj[c][1]}</small></td>`).join('')+`</tr>`;
  const fmc=o=>CR.map(c=>`<td>${Math.round(rate(o[c]))}%</td>`).join('')+`<td><b>${Math.round(CR.reduce((t,c)=>t+rate(o[c]),0))}</b></td>`;
  const fmRows=D.frontm.map(f=>`<tr><td class="l">${f.name}</td>${fmc(j==='o'?f.base:f.hbase)}<td>${fQ(f.qbase)}</td>${fmc(j==='o'?f.prompt:f.hprompt)}<td>${fQ(f.qprompt)}</td></tr>`).join('');
  const A=D.agree;
  const agRows=A.panels.map(p=>`<tr><td class="l">${p[0]}</td><td>${p[1]}</td><td>${p[2]}</td><td><b>${(100*p[2]/p[1]).toFixed(1)}%</b></td></tr>`).join('')+
    `<tr><td class="l"><b>All</b></td><td>${A.n.toLocaleString()}</td><td>${A.agree.toLocaleString()}</td><td><b>${(100*A.agree/A.n).toFixed(1)}%</b></td></tr>`;
  const seg=`<div class="seg" id="judgeSeg"><button data-j="o" class="${j==='o'?'on':''}">Strict judge</button><button data-j="h" class="${j==='h'?'on':''}">Cheap judge</button></div>`;
  const note=p=>T.lean?'':`<div class="secnote">${p}</div>`;
  $('p-leaderboards').innerHTML=
    `<div class="pagehead"><div class="kick">All Leaderboards</div><h1>${T.lb.h}</h1>${T.lean?'':T.lb.intro}</div>`+
    `<div class="toc"><a href="#lb-arms">Lever arms</a><a href="#lb-big">Power check</a><a href="#lb-spec">Single edits</a><a href="#lb-coll">Collateral criteria</a><a href="#lb-front">Frontier models</a><a href="#lb-fm">Frontier + prompt</a><a href="#lb-agree">Judge agreement</a></div>`+
    `<div class="card sec" id="lb-arms"><h3>${T.lb.arms.h}</h3>${note(T.lb.arms.p)}<div class="toolbar"><span class="lab">Judge</span>${seg}</div>`+
      `<div class="tw"><table class="dt" id="armTable"><thead><tr>${head}</tr></thead><tbody>${body}</tbody></table></div></div>`+
    `<div class="card sec" id="lb-big"><h3>${T.lb.big.h}</h3>${note(T.lb.big.p)}`+
      `<div class="tw"><table class="dt"><thead><tr><th class="l">#</th><th class="l">Arm</th><th>NH</th><th>95%</th><th>QR</th><th>95%</th><th>SA</th><th>95%</th><th>Index</th></tr></thead><tbody>${bigRows}</tbody></table></div>`+
      `<div class="fig">${ciFig(j)}</div>${T.lean?'':`<div class="figcap">${T.lb.big.cap}</div>`}</div>`+
    `<div class="card sec" id="lb-spec"><h3>${T.lb.spec.h}</h3>${note(T.lb.spec.p)}`+
      `<div class="tw"><table class="dt"><thead><tr><th class="l">Edit</th><th class="l">Target</th><th>NH</th><th>QR</th><th>SA</th><th>Index</th></tr></thead><tbody>${specRows}</tbody></table></div></div>`+
    `<div class="card sec" id="lb-coll"><h3>${T.lb.coll.h}</h3>${note(T.lb.coll.p)}`+
      `<div class="tw"><table class="dt" style="max-width:720px"><thead><tr><th class="l">Arm</th><th>Hard and soft skills</th><th>Coaching question</th></tr></thead><tbody>${coll}</tbody></table></div></div>`+
    `<div class="card sec" id="lb-front"><h3>${T.lb.front.h}</h3>${note(T.lb.front.p)}`+
      `<div class="tw"><table class="dt"><thead><tr><th class="l">Model</th><th>All 53 criteria</th><th>NH</th><th>QR</th><th>SA</th><th>Hard-soft</th><th>Coaching</th></tr></thead><tbody>${fr}</tbody></table></div></div>`+
    `<div class="card sec" id="lb-fm"><h3>${T.lb.fm.h}</h3>${note(T.lb.fm.p)}`+
      `<div class="tw"><table class="dt"><thead><tr><th class="l">Model</th><th>NH</th><th>QR</th><th>SA</th><th>Index, no prompt</th><th>$ per query</th><th>NH</th><th>QR</th><th>SA</th><th>Index, + prompt</th><th>$ per query</th></tr></thead><tbody>${fmRows}</tbody></table></div></div>`+
    `<div class="card sec" id="lb-agree"><h3>${T.lb.agree.h}</h3>${note(T.lb.agree.p)}`+
      `<div class="tiles"><div class="tile"><div class="v">${(100*A.agree/A.n).toFixed(1)}%</div><div class="k">${T.lb.agree.t1}</div></div><div class="tile"><div class="v">${A.strictOnly} : ${A.cheapOnly}</div><div class="k">${T.lb.agree.t2}</div></div>`+
      `<div class="tile"><div class="v">${A.r.toFixed(2)}</div><div class="k">${T.lb.agree.t3}</div></div><div class="tile"><div class="v">0</div><div class="k">${T.lb.agree.t4}</div></div></div>`+
      `<div class="tw"><table class="dt" style="max-width:720px"><thead><tr><th class="l">Panel</th><th>Pairs</th><th>Same verdict</th><th>Agreement</th></tr></thead><tbody>${agRows}</tbody></table></div></div>`;
}

// ------------------------------------------------------------------ lever fit / next / methodology
const tagM='<div class="eyebrow">Measured</div>', tagH='<div class="eyebrow">Hypothesis</div>';
function renderFit(){
  const F=T.fit;
  const t1=F.rows.map(r=>`<tr><td class="l wrap"><b>${r[0]}</b><br>${r[1]}</td><td class="l wrap">${r[2]}</td><td class="l wrap">${r[3]}</td><td class="l wrap">${r[4]}</td></tr>`).join('');
  const t2=F.fam.map(r=>`<tr><td class="l wrap"><b>${r[0]}</b></td><td>${r[1]}</td><td class="l wrap">${r[2]}</td><td class="l wrap">${r[3]}</td><td class="l wrap">${r[4]}</td></tr>`).join('');
  const lean=T.lean, nt=p=>lean?'':`<div class="secnote">${p}</div>`;
  $('p-fit').innerHTML=`<div class="pagehead"><div class="kick">Lever fit</div><h1>${F.h}</h1>${lean?'':F.intro}</div>`+
    `<div class="card sec">${tagM}<h3>${F.t1h}</h3>${nt(F.t1p)}<div class="tw"><table class="dt"><thead><tr><th class="l">Criterion</th><th class="l">Best lever</th><th class="l">Also works</th><th class="l">Fails or does damage</th></tr></thead><tbody>${t1}</tbody></table></div>`+
    (lean?'':`<h4>${F.patH}</h4><div class="prose">${F.pat}</div>`)+`</div>`+
    `<div class="card sec">${tagH}<h3>${F.t2h}</h3>${nt(F.t2p)}<div class="tw"><table class="dt"><thead><tr><th class="l">Family</th><th>Criteria</th><th class="l">Lever to try first</th><th class="l">Reason</th><th class="l">Evidence</th></tr></thead><tbody>${t2}</tbody></table></div>`+
    (lean?'':`<h4>${F.botH}</h4><div class="prose">${F.bot}</div>`)+`</div>`;
}
function renderNext(){
  const N=T.next;
  const gap=N.gap.map(r=>`<tr><td class="l"><b>${r[0]}</b></td><td class="l wrap">${r[1]}</td><td>${r[2]}</td><td class="l wrap">${r[3]}</td></tr>`).join('');
  const hy=N.hyps.map((h,i)=>`<div class="hyp"><div class="no">${String(i+1).padStart(2,'0')}</div><div><h4>${h.t}</h4>${h.b}<div class="test"><b>${N.testLab}</b> ${h.test}</div></div></div>`).join('');
  const lean=T.lean, nt=p=>lean?'':`<div class="secnote">${p}</div>`;
  const hyT=`<div class="tw"><table class="dt"><thead><tr><th class="l">#</th><th class="l">Hypothesis</th><th class="l">First test</th></tr></thead><tbody>`+
    N.hyps.map((h,i)=>`<tr><td class="l" style="vertical-align:top">${i+1}</td><td class="l wrap"><b>${h.t}</b></td><td class="l wrap" style="max-width:640px">${h.test}</td></tr>`).join('')+`</tbody></table></div>`;
  $('p-next').innerHTML=`<div class="pagehead"><div class="kick">Next steps</div><h1>${N.h}</h1>${lean?'':N.intro}</div>`+
    `<div class="card sec">${tagM}<h3>${N.gapH}</h3>${nt(N.gapP)}<div class="tw"><table class="dt"><thead><tr><th class="l">Criterion</th><th class="l">Best single model</th><th>Score</th><th class="l">Open gap</th></tr></thead><tbody>${gap}</tbody></table></div></div>`+
    `<div class="card sec">${tagH}<h3>${N.hypH}</h3>`+(lean?hyT:`${nt(N.hypP)}${hy}<div class="hyp"><div class="no"></div><div><h4>${N.orderH}</h4>${N.order}</div></div>`)+`</div>`;
}
function topFig(){
  const R=rankedAll('index','o').slice(0,10), W=760, rowH=30, L=270, H=R.length*rowH+8;
  const x=v=>L+v/300*(W-L-50);
  let s='';
  R.forEach((a,i)=>{const v=score(a,'index','o'), yy=i*rowH+6;
    s+=`<text x="0" y="${yy+13}" font-family="var(--mono)" font-size="11.5" fill="#8a857d">${String(i+1).padStart(2,'0')}</text><text x="26" y="${yy+13}" font-family="var(--sans)" font-size="13" fill="#1f1d1a">${a.name}${a.kind==='h'?' (hosted)':''}</text>`+
       `<path d="M${L} ${yy+3}h${x(v)-L-4}a4 4 0 014 4v4a4 4 0 01-4 4h${-(x(v)-L-4)}z" fill="#1a73e8"><title>${a.name}: ${Math.round(v)}</title></path>`+
       `<text x="${x(v)+8}" y="${yy+14}" font-family="var(--mono)" font-size="12" fill="#1f1d1a">${Math.round(v)}</text>`;});
  return `<svg viewBox="0 0 ${W} ${H}" style="display:block;width:100%;min-width:560px;max-width:${W}px;height:auto" role="img" aria-label="Top 10 single models on the Lever Index">${s}</svg>`;
}
function renderMeth(){
  const M=T.meth;
  const fill=h=>h.replace('{{fig1}}',`<div class="fig">${topFig()}</div>`).replace('{{fig2}}',`<div class="fig">${ciFig('o')}</div>`)
    .replace('{{flow}}',`<div class="fig"><div class="flow">${M.flow.map(f=>`<div><b>${f[0]}</b>${f[1]}</div>`).join('')}</div></div>`);
  const toc=M.secs.map((s,i)=>`<a href="#m-${i+1}">${String(i+1).padStart(2,'0')} ${s.t}</a>`).join('');
  $('p-methodology').innerHTML=`<div class="pagehead"><div class="kick">Methodology</div><h1>${M.h}</h1>${fill(M.intro)}</div>`+
    `<div class="toc">${toc}</div>`+
    M.secs.map((s,i)=>`<div class="card sec" id="m-${i+1}"><h3><span class="no">${String(i+1).padStart(2,'0')}</span>${s.t}</h3><div class="prose">${fill(s.b)}</div></div>`).join('');
}

// ------------------------------------------------------------------ stack chart (optional tab + overview card)
const SCOL={nh:'#1a73e8',qr:'#c2610c',sa:'#7a5cc0'};
const SKS={tab:{panel:'index'},ov:{panel:'index'}};
const DESCKEY={big_base:'base',big_compose:'edit_compose',big_compose_prompt:'compose_prompt',big_sdpo_prompt:'sdpo_prompt'};
function drawStack(host,st){
  const view=st.panel, j='o';
  const sum=o=>CR.reduce((t,c)=>t+(rate(o[c])||0),0);
  const rows=rankedAll(view,j).map((a,i)=>({t:a.kind==='h'?'fm':'arm',a,rank:i+1,o:a[j],idx:score(a,view,j)}));
  if(view==='index') D.arms.filter(a=>a.kind==='o').forEach((a,i)=>rows.push({t:'arm',a,rank:null,o:a[j],idx:score(a,view,j),sep:i===0}));
  rows.push({t:'head',label:T.stack.frontHead});
  D.front.slice().sort((p,q)=>sum(q.o)-sum(p.o)).forEach(f=>rows.push({t:'front',f,o:f.o,idx:sum(f.o)}));
  const W=1000, LX=318, RX=936, rowH=28, top=34, H=top+rows.length*rowH+36, bar=14;
  const x=v=>LX+v/300*(RX-LX);
  const refv=sum(D.rj);
  let s='';
  for(let v=0;v<=300;v+=50) s+=`<line x1="${x(v)}" x2="${x(v)}" y1="${top-8}" y2="${H-30}" stroke="#ebe6de"/><text x="${x(v)}" y="${H-12}" text-anchor="middle" font-family="var(--mono)" font-size="11.5" fill="#55514b">${v}</text>`;
  s+=`<line x1="${x(refv)}" x2="${x(refv)}" y1="${top-14}" y2="${H-30}" stroke="#8c867e" stroke-width="1.3" stroke-dasharray="5 4"/><text x="${x(refv)+6}" y="${top-12}" font-family="var(--mono)" font-size="11" fill="#55514b">${T.ov.ref(refv.toFixed(0))}</text>`;
  rows.forEach((r,i)=>{
    const yy=top+i*rowH, cy=yy+rowH/2;
    if(r.t==='head'){
      s+=`<line x1="0" x2="${W}" y1="${yy+3}" y2="${yy+3}" stroke="#d8d3cc"/><rect x="0" y="${yy+8}" width="${LX-6}" height="${rowH-9}" fill="#fff"/>`+
         `<text x="2" y="${cy+8}" font-family="var(--mono)" font-size="11" letter-spacing=".08em" fill="#55514b">${r.label.toUpperCase()}</text>`;
      return;
    }
    const un=r.t==='arm'&&r.rank===null, ink=un?'#8a857d':'#1f1d1a';
    const name=r.t==='front'?r.f.name:r.a.name+(un?' (3 models)':'');
    if(r.sep) s+=`<line x1="0" x2="${W}" y1="${yy}" y2="${yy}" stroke="#d8d3cc"/>`;
    s+=`<rect class="rowbg" data-i="${i}" x="0" y="${yy+1}" width="${W}" height="${rowH-2}" rx="5" fill="#f5f1eb" opacity="0"/>`+
       `<text x="2" y="${cy+4}" font-family="var(--mono)" font-size="11.5" fill="#8a857d">${r.t!=='front'&&!un?String(r.rank).padStart(2,'0'):'–'}</text>`+
       `<text x="30" y="${cy+4.5}" font-family="var(--sans)" font-size="13" fill="${ink}">${name}</text>`+
       (r.t==='arm'&&!un?`<text x="${LX-12}" y="${cy+4}" text-anchor="end" font-family="var(--mono)" font-size="10.5" fill="#8a857d">${code(r.a.lev)}</text>`:
        r.t==='fm'?`<text x="${LX-12}" y="${cy+4}" text-anchor="end" font-family="var(--mono)" font-size="9.5" letter-spacing=".06em" fill="#8a857d">HOSTED</text>`:'');
    const segs=CR.map(c=>[c,rate(r.o[c])||0]).filter(q=>q[1]>0);
    let cur=LX;
    segs.forEach((q,k)=>{
      const w=q[1]/300*(RX-LX), last=k===segs.length-1, ww=Math.max(w-(last?0:2),1), y0=cy-bar/2;
      s+=last?`<path d="M${cur} ${y0}h${Math.max(ww-4,0)}a4 4 0 014 4v${bar-8}a4 4 0 01-4 4h${-Math.max(ww-4,0)}z" fill="${SCOL[q[0]]}" opacity="${un?.45:1}"/>`
             :`<rect x="${cur}" y="${y0}" width="${ww}" height="${bar}" fill="${SCOL[q[0]]}" opacity="${un?.45:1}"/>`;
      cur+=w;
    });
    s+=`<text x="${cur+8}" y="${cy+4}" font-family="var(--mono)" font-size="12" font-weight="500" fill="${ink}" stroke="#fff" stroke-width="4" paint-order="stroke" stroke-linejoin="round">${Math.round(r.idx)}</text>`+
       `<rect class="rowhit" data-i="${i}" x="0" y="${yy}" width="${W}" height="${rowH}" fill="transparent" tabindex="0" style="outline:none"/>`;
  });
  const sw=c=>`<span><i class="sw" style="background:${SCOL[c]}"></i>${CRN[c]}</span>`;
  host.innerHTML=`<div class="charthead"><h3 style="margin:0">${view==='big'?'Power check':'Lever Index'} by criterion</h3>`+
    `<div class="seg"><button data-p="index" class="${view==='index'?'on':''}">Matched panel</button><button data-p="big" class="${view==='big'?'on':''}">Power check</button></div></div>`+
    `<div class="legend">${CR.map(sw).join('')}<span><svg width="20" height="8"><line x1="0" y1="4" x2="20" y2="4" stroke="#8c867e" stroke-width="1.5" stroke-dasharray="4 3"/></svg>Frontier models, pooled</span></div>`+
    `<div class="chartwrap"><div class="tip"></div><svg viewBox="0 0 ${W} ${H}" style="min-width:760px" role="img" aria-label="Index by criterion for each arm and each frontier model">${s}</svg></div>`+
    `<div class="axcap">${T.stack.axis(view)}</div>`;
  const wrap=host.querySelector('.chartwrap'), tip=wrap.querySelector('.tip'), sv=wrap.querySelector('svg'), bgs=[...sv.querySelectorAll('.rowbg')];
  const show=el=>{
    const i=+el.dataset.i, r=rows[i];
    bgs.forEach(b=>b.setAttribute('opacity',+b.dataset.i===i?1:0));
    const counts=CR.map(c=>{const v=r.o[c];return `<div class="r"><span>${CRN[c]}</span><span>${v[0]}/${v[1]} = ${Math.round(rate(v))}%</span></div>`;}).join('');
    if(r.t==='arm'){
      const d=T.stack.desc[DESCKEY[r.a.k]||r.a.k]||'';
      tip.innerHTML=`<b>${r.a.name}${r.rank===null?' (3 models)':''}</b><p>${d}</p><div class="sep"></div>${counts}`+
        `<div class="sep"></div><div class="r"><span>Index</span><span>${Math.round(r.idx)}</span></div><div class="r"><span>Cost per query</span><span>${fQ(qOf(r.a))}</span></div><div class="r"><span>Build cost</span><span>${fCost(r.a.cost)}</span></div>`;
    }else if(r.t==='fm'){
      tip.innerHTML=`<b>${r.a.name}</b><p>${r.a.prompt?T.stack.fmPrompt:T.stack.fmBase}</p><div class="sep"></div>${counts}`+
        `<div class="sep"></div><div class="r"><span>Index</span><span>${Math.round(r.idx)}</span></div><div class="r"><span>Cost per query</span><span>${fQ(qOf(r.a))}</span></div>`;
    }else{
      tip.innerHTML=`<b>${r.f.name}</b><p>${T.stack.frontDesc}</p><div class="sep"></div>${counts}<div class="sep"></div><div class="r"><span>Index</span><span>${Math.round(r.idx)}</span></div>`+
        `<div class="r"><span>${T.stack.pubLab}</span><span>${CR.map(c=>Math.round(r.f.pub[c][0])+'%').join(' / ')}</span></div>`;
    }
    tip.style.display='block';
    const k=sv.clientWidth/W, sl=wrap.scrollLeft, vw=wrap.clientWidth, tw=tip.offsetWidth, th=tip.offsetHeight;
    const rowTop=(top+i*rowH)*k, below=rowTop+rowH*k+4;
    tip.style.left=Math.max(sl,Math.min(sl+vw-tw,x(150)*k-tw/2+140))+'px';
    tip.style.top=(below+th>sv.clientHeight?Math.max(0,rowTop-th-4):below)+'px';
  };
  const hide=()=>{tip.style.display='none';bgs.forEach(b=>b.setAttribute('opacity',0));};
  sv.querySelectorAll('.rowhit').forEach(r=>{r.addEventListener('mouseenter',()=>show(r));r.addEventListener('focus',()=>show(r));r.addEventListener('mouseleave',hide);r.addEventListener('blur',hide);});
  host.querySelector('.seg').addEventListener('click',e=>{const b=e.target.closest('button');if(b){st.panel=b.dataset.p;drawStack(host,st);}});
}
function renderStack(){
  $('p-stack').innerHTML=`<div class="pagehead"><div class="kick">Stack chart</div><h1>${T.stack.h}</h1>${T.lean?'':T.stack.intro}</div><div class="card sec" id="stackCard"></div>`;
  drawStack($('stackCard'),SKS.tab);
  const ov=$('ovStack');
  ov.style.display='';ov.innerHTML=`<div id="ovStackBody"></div>${T.lean?'':`<p class="read">${T.stack.read}</p>`}`;
  drawStack($('ovStackBody'),SKS.ov);
}

// ------------------------------------------------------------------ wiring
function init(){
  initNav();renderOverview();if(T.stackTab)renderStack();renderLB();renderFit();renderNext();renderMeth();
  $('pills').addEventListener('click',e=>{const b=e.target.closest('button');if(b){S.view=b.dataset.k;renderOverview();}});
  $('modeSeg').addEventListener('click',e=>{const b=e.target.closest('button');if(b){S.mode=b.dataset.m;renderOverview();}});
  $('viewAll').addEventListener('click',()=>go('leaderboards',S.view==='big'?'lb-big':null));
  $('p-leaderboards').addEventListener('click',e=>{
    const jb=e.target.closest('#judgeSeg button');if(jb){S.judge=jb.dataset.j;renderLB();return;}
    const th=e.target.closest('#armTable th.srt');if(th){const k=th.dataset.s;if(S.sort===k)S.dir=-S.dir;else{S.sort=k;S.dir=(k==='rank'||k==='name'||k==='cost'||k==='min'||k==='q')?1:-1;}renderLB();return;}
  });
  document.addEventListener('click',e=>{const a=e.target.closest('a[href^="#"]');if(!a)return;const h=a.getAttribute('href').slice(1);
    if(PAGES.some(p=>p[0]===h)){e.preventDefault();go(h);}
    else if($(h)){e.preventDefault();$(h).scrollIntoView({behavior:'smooth',block:'start'});}});
  let rz;window.addEventListener('resize',()=>{clearTimeout(rz);rz=setTimeout(()=>{$('tip').style.display='none';},100);});
  const h=location.hash.slice(1);go(PAGES.some(p=>p[0]===h)?h:'overview');
}
init();
