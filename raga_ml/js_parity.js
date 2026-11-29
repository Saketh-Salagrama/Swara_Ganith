// Proves the JavaScript inference in the web page equals the Python random forests (run: node js_parity.js)
const fs=require('fs'),path=require('path');
const html=fs.readFileSync(require('path').join(__dirname,'..','swara-ganith-cinematic.html'),'utf8');
const js=html.match(/<script>\n([\s\S]*?)<\/script>/g).pop();
const cut=(a,b)=>{const i=js.indexOf(a),j=js.indexOf(b,i);return js.slice(i,j)};
const code=['const NOTES=[];',cut('const SC=[','const S={'),cut('/* ---------- DSP','/* ---------- Live tuner'),cut('let ML=null','function mlOpinion')].join('\n');
const $=id=>({textContent:fs.readFileSync('model_export.json','utf8')});
const L=new Function('$',code+';return{mlPredict,ML,SC}')($);
const chk=JSON.parse(fs.readFileSync('deploy_check.json')),ref=JSON.parse(fs.readFileSync('deploy_check_probs.json'));
let agree=0,maxd=0;
chk.hist.forEach((_,i)=>{const F={hist:chk.hist[i],low:chk.low[i],end:chk.end[i],pres:chk.pres[i]},{P}=L.mlPredict(F,null);
  const a=P.indexOf(Math.max(...P)),b=ref[i].indexOf(Math.max(...ref[i]));agree+=a===b;P.forEach((v,k)=>maxd=Math.max(maxd,Math.abs(v-ref[i][k])))});
console.log(`JS vs Python deployed model on ${chk.hist.length} clips: same top-1 on ${agree}/${chk.hist.length}; max probability difference ${maxd.toFixed(3)}`);
