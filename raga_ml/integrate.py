"""Embed the trained random forests into the web app as a 'second opinion' + labelling tool."""
import json, re, sys
import os
HTML = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'swara-ganith-cinematic.html')
s = open(HTML, encoding='utf-8').read()
R = json.load(open('results.json')); M = open('model_export.json').read()
def rep(o, n):
    global s
    assert s.count(o) == 1, o[:70]; s = s.replace(o, n)
from metrics_table import html_table
pc = lambda t: f'{t[0]*100:.0f}%'
dep, sa = R['deployed'], R['deployed_sa']; base = R['pipeline']['Rule-based (web app v1)']
card = (f"Two random forests trained on 2,100 synthetic recordings (30 ragas, random Sa, timbre, drone, noise, reverb). One scores each of the 12 possible Sa notes; the other, given a Sa, scores the ragas, and the two are combined by probability. "
        f"On held-out synthetic test sets with the Sa unknown, raga accuracy was {pc(dep['testA']['acc'])} on clips like the training data and {pc(dep['testB']['acc'])} on a deliberately harder set (chance is 3%); the Sa alone was right {pc(sa['testA'])} and {pc(sa['testB'])} of the time. "
        f"The earlier rule-based method scored {pc(base['testA']['acc'])} and {pc(base['testB']['acc'])} on the same sets. These are results on synthetic audio, not on real recordings. Labelled real samples are how we will measure that.") + html_table()
rep('<div class="ragas" id="songRagas"></div>', '<div class="ragas" id="songRagas"></div>\n      <div class="det" id="mlBox" hidden style="flex-direction:column;align-items:flex-start;gap:4px;margin:12px 0 0"><div id="mlHead" style="font-weight:700"></div><div id="mlSub" class="sub" style="margin:0"></div></div>')
rep('<div style="margin-top:16px"><button class="btn solid" id="useSong">', f'''<details><summary>About the ML model, and help improve it</summary><p class="sub" style="margin-top:8px">{card}</p>
        <label for="lblRaga">If you know the true raga of this song</label><select id="lblRaga"></select>
        <label for="lblSa">and its true Sa</label><select id="lblSa"></select>
        <div style="margin-top:10px"><button class="btn" id="lblCopy">Copy this labelled sample</button></div></details>
      <div style="margin-top:16px"><button class="btn solid" id="useSong">''')
rep('</body>', f'<script type="application/json" id="mlmodel">{M}</script>\n</body>')
JS = r'''/* ---------- ML second opinion: random forests trained offline (see raga_ml/) ---------- */
let ML=null;
try{ML=JSON.parse($("mlmodel").textContent);for(const T of ML.sa.concat(ML.raga)){let k=0;T.li=T.l.map(v=>v<0?k++:-1)}}catch(e){ML=null}
const rfLeaf=(T,x)=>{let i=0;while(T.l[i]>=0)i=x[T.f[i]]<=T.t[i]?T.l[i]:T.r[i];return T.lv[T.li[i]]};
function mlFeatures(F){
  const nz=a=>{const q=a.reduce((x,y)=>x+y,0)||1;return a.map(v=>v/q)},h=nz(F.hist),lo=nz(F.low),en=nz(F.end),pr=F.pres,rt=(a,t)=>a.map((_,i)=>a[(t+i)%12]);
  const fit=[],cf=[];
  for(let t=0;t<12;t++){const res=rank(F.hist,[t]),L=new Array(SC.length);res.forEach(r=>{L[r.i]=r.L});fit.push(30*res[0].L);cf.push(ML.classes.map(i=>L[i]))}
  const mf=Math.max(...fit),mp=Math.max(...pr);
  return{sa:t=>[...rt(h,t),...rt(lo,t),...rt(en,t),...rt(pr,t),fit[t],fit[t]-mf,mp],
    raga:t=>{const m=Math.max(...cf[t]);return[...rt(h,t),...rt(pr,t),...rt(lo,t),...rt(en,t),...cf[t].map(v=>v-m)]}}}
function mlPredict(F,fixedSa){
  const X=mlFeatures(F);let S=new Array(12).fill(0);
  if(fixedSa!=null)S[fixedSa]=1;
  else{for(let t=0;t<12;t++){const x=X.sa(t);S[t]=ML.sa.reduce((a,T)=>a+rfLeaf(T,x),0)/ML.sa.length}const z=S.reduce((a,b)=>a+b,0)||1;S=S.map(v=>v/z)}
  const P=new Array(ML.classes.length).fill(0);
  for(let t=0;t<12;t++)if(S[t]>.02){const x=X.raga(t);for(const T of ML.raga){const lv=rfLeaf(T,x);for(let k=0;k<lv.length;k+=2)P[lv[k]]+=S[t]*lv[k+1]/ML.raga.length}}
  const z=P.reduce((a,b)=>a+b,0)||1;return{P:P.map(v=>v/z),S}}
function mlOpinion(F,fixedSa,top){
  const box=$("mlBox");if(!ML){box.hidden=true;return}
  const r=mlPredict(F,fixedSa),P=r.P,o=[...P.keys()].sort((a,b)=>P[b]-P[a]),c=o[0],sa=r.S.indexOf(Math.max(...r.S)),idx=ML.classes[c];
  $("mlHead").textContent="ML second opinion (random forest): "+SC[idx].n+" · Sa = "+NOTES[sa]+" · "+Math.round(P[c]*100)+"%";
  const alt=o.slice(1,3).map(k=>SC[ML.classes[k]].n+" "+Math.round(P[k]*100)+"%").join(", ");
  $("mlSub").textContent=(idx===top.i&&sa===top.t?"It agrees with the rule-based result above. ":"It disagrees with the rule-based result above, so check both. ")+"Next most likely: "+alt+".";
  box.hidden=false}
SC.forEach((r,i)=>{const o=document.createElement("option");o.value=i;o.textContent=r.n;$("lblRaga").appendChild(o)});
NOTES.forEach((n,i)=>{const o=document.createElement("option");o.value=i;o.textContent="Sa = "+n;$("lblSa").appendChild(o)});
$("lblCopy").onclick=()=>{if(!S.feat)return;const q=a=>a.map(v=>Math.round(v*1e4)/1e4);
  share(JSON.stringify({raga:SC[+$("lblRaga").value].n,sa:+$("lblSa").value,hist:q(S.feat.hist),low:q(S.feat.low),end:q(S.feat.end),pres:q(S.feat.pres),ba:S.feat.ba}))};

'''
rep('/* ---------- 3D scene', JS + '/* ---------- 3D scene')
rep('$("songOut").hidden=false}', 'mlOpinion(F,auto?null:c.t,top);$("songOut").hidden=false}')
open(HTML, 'w', encoding='utf-8').write(s)
js = re.findall(r'<script>\n(.*?)</script>', s, re.S)[-1]; open('/tmp/chk.js', 'w').write(js)
print('integrated; page size', len(s) // 1024, 'KB; model', len(M) // 1024, 'KB')
