'use strict';
(() => {
const $=id=>document.getElementById(id);
const all=sel=>Array.from(document.querySelectorAll(sel));
const fmt=n=>n.toLocaleString('en-US');
const pct=(a,b)=>(100*a/b).toFixed(2)+'%';
const pad=n=>String(n).padStart(2,'0');
const on=(id,handler)=>$(id).addEventListener('click',handler);
const data=JSON.parse($('dataset').textContent);
const cache=[],titles=['PHerc. 814','PHerc. 139','PHerc. 1667'];
const starts=[0,4,24];
const {thresholds}=Lab;
const active=(btn,b)=>btn.setAttribute('aria-pressed',String(b));
let scroll=0,block=starts[0],t=2,restored=false,labels=false,mask=false;
let token=0,model=null,frame=null,view=null,metrics=null,focus=null,rendered=null;
const params=new URLSearchParams(location.hash.slice(1));
const read=(key,max,fallback)=>{
  const n=Number(params.get(key));
  return params.has(key)&&Number.isInteger(n)&&n>=0&&n<max?n:fallback;
};
scroll=read('scroll',3,0);
block=read('block',data.scrolls[scroll].boxes.length,starts[scroll]);
t=read('cutoff',5,2);
restored=params.get('restore')==='1';
const ink=b=>b?'positive':'below';
function saveURL(){
  const h='#scroll='+scroll+'&block='+block+'&cutoff='+t+'&restore='+Number(restored);
  if(location.hash!==h)try{history.replaceState(null,'',h)}catch(e){/* Optional local address. */}
}
function table(){
  const body=$('totals');
  [...Object.values(data.report.per_scroll),data.report.pooled].forEach((a,j)=>{
    const tr=document.createElement('tr');
    for(const text of [titles[j]||'Pooled',a.trials,pct(a.full_exposure_mask_retained,a.valid),
      pct(a.retained_valid,a.valid),fmt(a.recovered_valid),a.retained_flips]){
      const td=document.createElement('td');td.textContent=text;tr.append(td);
    }
    body.append(tr);
  });
}
function setScroll(id){
  if(id!==scroll){scroll=id;block=starts[id];restored=false;labels=false;mask=false;}
  refresh();
}
function choose(k){
  block=(k+data.scrolls[scroll].boxes.length)%data.scrolls[scroll].boxes.length;
  restored=false;
  refresh();
}
function inputs(){
  const d=data.scrolls[scroll];
  all('.picker button').forEach((b,i)=>active(b,i===scroll));
  all('#cutoffs button').forEach((b,i)=>active(b,i===t));
  if($('block').dataset.scroll!==String(scroll)){
    $('block').replaceChildren(...d.boxes.map(([y,x],i)=>new Option('Block '+pad(i+1)+' · y '+y+' / x '+x,i)));
    $('block').dataset.scroll=String(scroll);
  }
  $('block').value=block;
  $('number').textContent='Block '+pad(block+1)+' / '+d.boxes.length;
  $('restore').querySelector('span').textContent=restored?'Remove block':'Restore block';
  $('reset').title='Reset to the opening example';
}
async function refresh(){
  const ticket=++token, sid=scroll, k=restored?-1:block;
  inputs();
  $('workbench').setAttribute('aria-busy','true');
  $('download').disabled=true;
  try{
    if(!('DecompressionStream' in window))throw Error('Use a current browser with gzip support.');
    const d=await (cache[sid]??=Lab.load(data.scrolls[sid]));
    const words=await Lab.frame(d,k);
    if(ticket!==token)return;
    model=d;frame=words;view=Lab.viewport(d,block);rendered=k;
    $('error').hidden=true;
    metrics=Lab.measure(d,words,k,t);
    grid();paint();stats();saveURL();
    $('workbench').setAttribute('aria-busy','false');
    $('download').disabled=false;
  }catch(err){
    if(ticket===token){
      $('error').textContent='Cannot display the selected trial. '+err.message;
      $('error').hidden=false; $('probe').textContent='Replay unavailable.';
      $('workbench').setAttribute('aria-busy','false');
      $('readout').hidden=true;
      all('canvas').forEach(c=>c.getContext('2d').clearRect(0,0,c.width,c.height));
    }
  }
}
function grid(){
  const target=$('grid');
  const last=target.contains(document.activeElement);
  target.replaceChildren();
  view.ids.forEach((k,j)=>{
    const b=document.createElement(k<0?'span':'button');
    if(k>=0){
      const tag=(k===rendered?'Restore block ':'Remove block ')+pad(k+1);
      b.setAttribute('aria-label',tag);
      b.addEventListener('click',()=>{if(k===rendered){restored=true;refresh()}else choose(k)});
      b.addEventListener('focus',()=>inspect((j%3)*128+64,Math.floor(j/3)*128+64));
      b.addEventListener('keydown',e=>{
        const step={ArrowUp:[0,-1],ArrowDown:[0,1],ArrowLeft:[-1,0],ArrowRight:[1,0]}[e.key];
        if(!step)return;e.preventDefault();
        const [x,y]=focus||[(j%3)*128+64,Math.floor(j/3)*128+64];
        const clamp=p=>Math.max(0,Math.min(383,p));
        inspect(...[x,y].map((n,i)=>clamp(n+step[i]*(e.shiftKey?16:1))));
      });
    }
    target.append(b);
  });
  const j=view.ids.indexOf(block);
  $('missing').style.left=(j%3*100/3)+'%';
  $('missing').style.top=Math.floor(j/3)*100/3+'%';
  $('missing').innerHTML='<span>GAP '+pad(block+1)+'</span>';
  clearProbe();
  if(last)target.children[j].focus({preventScroll:true});
}
function paint(){
  if(!model)return;
  const changes=$('changes').checked;
  const layers=Lab.render(model,frame,rendered,t,view,{mask,labels,changes});
  ['ct','zero','bounds'].forEach((id,i)=>{
    const ctx=$(id).getContext('2d'),im=ctx.createImageData(384,384);
    new Uint32Array(im.data.buffer).set(layers[i]);ctx.putImageData(im,0,0);
  });
  $('input-title').textContent=labels?'Public labels':'CT scan';
  $('ct').setAttribute('aria-label',labels?'Public validation labels. Grey is unlabelled.':'Central pooled CT plane. Choose a square to withhold it.');
  $('labels').textContent=labels?'Show scan':'Show labels';active($('labels'),labels);
  $('ink-title').textContent=mask?'Full mask':'InkBatch';
  $('mask').textContent=mask?'Show InkBatch':'Compare mask';active($('mask'),mask);
  $('missing').hidden=restored||labels;
  $('key-change').hidden=!changes||restored;
  $('key-extra').hidden=mask||(!metrics[6]&&model.missing.length===0&&restored);
  $('key-empty').hidden=!view.ids.includes(-1);
  $('changes').disabled=restored;
  $('ct-hint').textContent=labels?'Grey areas have no validation label.':restored?'Block restored. Select another square to test.':'Select a square to remove or restore it.';
  $('zero-hint').textContent=restored?'Reference scores with the selected block back.':changes?'Orange decisions change after restoration.':'Decisions with the gap filled with zeros.';
  $('ink-hint').textContent=mask?'All pixels touched by incomplete tiles are hidden.':
    restored&&!model.missing.length?'All input tiles are present. No decisions withheld.':'Mint shows positives the full mask would hide.';
  if(focus)inspect(...focus);
}
function stats(){
  const a=metrics,trial=model.trials[rendered+1];
  $('readout').hidden=false;
  $('trial-title').textContent=titles[scroll]+(restored?' · Restored':' · Block '+pad(block+1)+' removed');
  $('scope').textContent='All '+model.boxes.length+' regions · '+fmt(a[0])+' labelled pixels';
  for(const [s,n] of [['mask',a[1]],['bound',a[2]]]){
    $(s+'bar').style.width=pct(n,a[0]);$(s+'pct').textContent=pct(n,a[0]);
  }
  $('extra').textContent='+'+fmt(a[6]);$('flips').textContent=restored?'N/A':fmt(a[4]);
  $('unsafe').textContent=restored?'N/A':fmt(a[5]);
  $('extra-caption').textContent=fmt(a[7])+' disagree with public labels';
  const [y,x]=model.boxes[block];
  $('note').textContent=(restored?'Restored reference. ':'')+fmt(a[0]-a[2])+' labelled decisions withheld. '+fmt(a[8])+
    ' extra positive calls, '+fmt(a[9])+' matching ink labels. '+
    (model.missing.length?'Five pre-existing absent files stay unknown. ':'')+
    'Stability does not establish ink.';
  $('report').textContent=model.tag+' · row '+y+', column '+x+' · block '+(block+1)+
    (restored?' restored':' withheld')+' · cutoff '+thresholds[t].toFixed(2)+' · '+trial.calls+' tiles evaluated, '+trial.skipped+
    ' skipped. Coordinates use the level 2 surface grid. Share the address fragment to reproduce this state.';
}
function clearProbe(){
  focus=null;
  all('.view i').forEach(i=>i.style.display='none');
  if(!model)return;
  const [y,x]=model.boxes[block];
  $('probe').textContent='Y '+y+'   X '+x+'   ·   128 × 128 px   ·   Hover or tap a prediction to inspect the same pixel across panels.';
}
function inspect(x,y){
  if(!model)return;
  focus=[x,y];
  const h=Lab.at(view,x,y);
  all('.view i').forEach(el=>{el.style.display='block';el.style.left=((x+.5)/384*100)+'%';el.style.top=((y+.5)/384*100)+'%'});
  if(!h){$('probe').textContent='Outside the sampled regions.';return;}
  const z=Lab.point(model,frame,h.i,t);
  $('probe').textContent='Y '+h.row+'   X '+h.col+'  ·  Label '+(z.label===null?'unknown':z.label?'ink':'background')+
    '  ·  Zero fill '+ink(z.zero)+'  ·  InkBatch '+(z.known?ink(z.lo):'undecided')+
    '  ·  Mask '+(z.exposed?'hidden':ink(z.ref))+'  ·  Restored '+ink(z.ref);
}
function download(){
  if(!metrics||$('download').disabled)return;
  const rows=[['surface','trial','state','row','column','cutoff',...Lab.columns],
    [model.tag,block+1,restored?'restored':'withheld',...model.boxes[block],thresholds[t].toFixed(2),...metrics]];
  const csv=rows.map(r=>r.join(',')).join('\r\n')+'\r\n';
  const url=URL.createObjectURL(new Blob([csv],{type:'text/csv;charset=utf-8'}));
  const a=document.createElement('a');a.href=url;a.download='InkBatch-'+model.tag+'-'+pad(block+1)+'-'+thresholds[t].toFixed(2)+'-'+rows[1][2]+'.csv';
  document.body.append(a);a.click();a.remove();setTimeout(()=>URL.revokeObjectURL(url),1500);
}
all('.view').forEach(el=>{
  const probe=e=>{const r=el.getBoundingClientRect();inspect(Math.floor((e.clientX-r.left)*384/r.width),Math.floor((e.clientY-r.top)*384/r.height))};
  el.addEventListener('pointermove',probe);
  el.addEventListener('pointerdown',probe);
  el.addEventListener('pointerleave',e=>{if(e.pointerType!=='touch')clearProbe()});
});
all('.picker button').forEach((el,i)=>el.onclick=()=>setScroll(i));
thresholds.forEach((v,i)=>{
  const b=document.createElement('button');b.textContent=v.toFixed(2);
  b.onclick=()=>{t=i;refresh()};$('cutoffs').append(b);
});
$('block').onchange=e=>choose(Number(e.target.value));
on('prev',()=>choose(block-1));on('next',()=>choose(block+1));
on('restore',()=>{restored=!restored;refresh()});
on('reset',()=>{scroll=0;block=starts[0];t=2;labels=mask=restored=false;$('changes').checked=true;refresh()});
on('labels',()=>{labels=!labels;paint()});on('mask',()=>{mask=!mask;paint()});
$('changes').onchange=paint;
on('download',download);
for(const id of ['methods','sources'])on(id,()=>$('guide').showModal());
on('close',()=>$('guide').close());on('results',()=>{$('study').scrollIntoView();$('study').focus({preventScroll:true})});
table();refresh();
})();
