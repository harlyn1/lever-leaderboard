// Render a page with the real web fonts injected from local files, to match what a browser shows.
const { chromium } = require('playwright'); const fs=require('fs');
const FD='/tmp/claude-0/-home-claude/ac5e7847-e6a6-5ce0-93db-0831e65ddf06/scratchpad/fonts/node_modules/@fontsource/';
const b64=p=>fs.readFileSync(FD+p).toString('base64');
const face=(fam,w,p)=>`@font-face{font-family:"${fam}";font-weight:${w};src:url(data:font/woff2;base64,${b64(p)}) format("woff2");}`;
const css=[face('Inter',400,'inter/files/inter-latin-400-normal.woff2'),face('Inter',500,'inter/files/inter-latin-500-normal.woff2'),face('Inter',600,'inter/files/inter-latin-600-normal.woff2'),
 face('JetBrains Mono',400,'jetbrains-mono/files/jetbrains-mono-latin-400-normal.woff2'),face('JetBrains Mono',500,'jetbrains-mono/files/jetbrains-mono-latin-500-normal.woff2'),
 face('Newsreader',400,'newsreader/files/newsreader-latin-400-normal.woff2'),face('Newsreader',500,'newsreader/files/newsreader-latin-500-normal.woff2')].join('');
(async()=>{const b=await chromium.launch();const file=process.argv[2];const widths=(process.argv[3]||'1281,1440,1700,390').split(',').map(Number);
for(const w of widths){const p=await b.newPage({viewport:{width:w,height:871}});const errs=[];p.on('pageerror',e=>errs.push(e.message));
 await p.goto('file://'+file);await p.addStyleTag({content:css});await p.evaluate(()=>document.fonts.ready);await p.waitForTimeout(300);
 const res=[];const pages=await p.evaluate(()=>PAGES.map(x=>x[0]));
 for(const pg of pages){await p.evaluate(k=>go(k),pg);await p.waitForTimeout(60);
   const o=await p.evaluate(()=>({over:document.documentElement.scrollWidth>document.documentElement.clientWidth+1,clipped:[...document.querySelectorAll('.page.on .tw')].filter(t=>t.scrollWidth>t.clientWidth+1).length}));
   if(o.over||o.clipped)res.push(pg+(o.over?' OVERFLOW':'')+(o.clipped?' clippedTables='+o.clipped:''));}
 await p.evaluate(()=>go('overview'));
 for(const m of ['query','cost','time']){await p.evaluate(mm=>{S.mode=mm;renderOverview();},m);
   const t=await p.evaluate(()=>{const tw=document.querySelector('#top15').parentElement;const h=document.querySelector('.charthead');return {clip:tw.scrollWidth>tw.clientWidth+1,headWrap:h.offsetHeight};});
   if(t.clip)res.push('top15 clipped in '+m);}
 await p.evaluate(()=>{S.mode='query';renderOverview();});
 await p.screenshot({path:`/home/claude/arena2/shots/real_${w}.png`});
 console.log(w,'cols',await p.evaluate(()=>getComputedStyle(document.querySelector('.ovgrid')).gridTemplateColumns.split(' ').length),'issues:',res.join(' | ')||'none','errors',errs.length);await p.close();}
await b.close();})();
