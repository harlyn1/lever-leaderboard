
import re
tpl=open('template.html').read(); data=open('data.js').read(); app=open('app.js').read()
V=[('ste','careerbench_levers_ste.html','Lever Leaderboard (STE)',open('text_ste.js').read()),
   ('gdoc','careerbench_levers_gdoc.html','Lever Leaderboard (Google style)',open('text_gdoc.js').read()),
   ('lean','careerbench_levers_lean.html','Lever Leaderboard (lean)',open('text_gdoc.js').read()+open('lean.js').read()),
   ('cand','levers_candidate.html','Lever Leaderboard',''.join(l for l in open('text_gdoc.js').read().splitlines(True) if not l.startswith('// ')).replace("style:'Google developer documentation style',","style:'',")+open('candidate.js').read())]
for k,fn,title,text in V:
    h=tpl.replace('<title>Lever Leaderboard</title>','<title>%s</title>'%title).replace('/*__DATA__*/',data).replace('/*__TEXT__*/',text).replace('/*__APP__*/',app)
    assert '/*__' not in h
    open(fn,'w').write(h)
    js=re.search(r'<script>(.*)</script>',h,re.S).group(1); open('check_%s.js'%k,'w').write(js)
    print(fn,len(h))
