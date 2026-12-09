const fs=require('fs');
let src=fs.readFileSync('check_gdoc.js','utf8');
src=src.replace(/\ninit\(\);\s*$/,'\n');
const doc={getElementById:()=>({})};
const f=new Function('document','location','window','history',src+`
 const out=[];
 for(const v of VIEWS){ for(const m of ['cost','time']){ out.push(v.k+' '+m+' frontier: '+frontier(v.k,m,'o').map(a=>a.name+' '+score(a,v.k,'o').toFixed(1)+' @'+(m==='cost'?a.cost:a.min)).join(' -> ')); }
   const R=ranked(v.k,'o'); out.push('  top5: '+R.slice(0,5).map(a=>a.name+' '+score(a,v.k,'o').toFixed(1)).join(' | '));
   out.push('  ties at top: '+R.filter(a=>Math.abs(score(a,v.k,'o')-score(R[0],v.k,'o'))<1e-9).length);
 }
 out.push('haiku index ranks: '+ranked('index','h').slice(0,6).map(a=>a.name+' '+score(a,'index','h').toFixed(0)).join(' | '));
 out.push('ref index '+CR.reduce((t,c)=>t+rate(D.rj[c]),0).toFixed(2));
 return out.join('\\n');`);
console.log(f(doc,{hash:''},{},{}));
