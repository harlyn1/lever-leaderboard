// Text set 3: lean layout. Same wording as the Google-style set, but every explanation
// lives in Methodology. The other pages keep headings, charts and tables only.
(function(){
  T.lean=true; T.style='Lean layout, Google developer style';
  const strip=s=>s.replace(/^<b>TL;DR:<\/b>\s*/,'');
  const tabs=[['index','Lever Index'],['nh','Need-to-haves'],['qr','Quantify'],['sa','Skill-align'],['big','Power check']];
  const L=T.lb, F=T.fit, N=T.next;
  const S1={t:'Overview: results by tab',b:'<p>The <b>Overview</b> page shows one Pareto chart and one ranking per tab.</p><ul>'+
    tabs.map(([k,l])=>`<li><b>${l}:</b> ${strip(T.ov.find[k])}</li>`).join('')+'</ul><h4>Pick cards</h4><ul>'+
    `<li><b>Frontier:</b> ${T.ov.info.frontier}</li><li><b>Weights only:</b> ${T.ov.info.weights}</li><li><b>No build cost:</b> ${T.ov.info.free}</li></ul>`};
  const S2={t:'All Leaderboards: notes on each table',b:L.intro+[L.arms,L.big,L.spec,L.coll,L.front,L.agree].map(x=>`<h4>${x.h}</h4><p>${x.p}</p>`).join('')};
  const S3={t:'Lever fit: pattern and recommendations',b:F.intro+`<h4>${F.t1h}</h4><p>${F.t1p}</p><h4>${F.patH}</h4>${F.pat}<h4>${F.t2h}</h4><p>${F.t2p}</p><h4>${F.botH}</h4>${F.bot}`};
  const S4={t:'Next steps: reasoning for each hypothesis',b:N.intro+N.hyps.map((h,i)=>`<h4>${i+1}. ${h.t}</h4>${h.b}<p><b>${N.testLab}</b> ${h.test}</p>`).join('')+`<h4>${N.orderH}</h4>${N.order}`};
  T.meth.secs.splice(6,0,S1,S2,S3,S4);
})();
