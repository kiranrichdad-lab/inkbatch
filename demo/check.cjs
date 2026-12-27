'use strict';
// Node 22+, zero dependencies. Tests the shipped HTML against NumPy reference data.
const fs=require('node:fs'), assert=require('node:assert/strict');
const crypto=require('node:crypto'),path=require('node:path');
const Lab=require('./core.js');
const file=name=>fs.readFileSync(path.join(__dirname,'..',name),'utf8');
const hash=array=>crypto.createHash('sha256').update(array).digest('hex');
const html=file('docs/index.html');
const {scrolls,report}=JSON.parse(html.split('id="dataset">')[1].split('</script>')[0]);
const expected=JSON.parse(file('evidence/browser-checks.json'));
const prior=JSON.parse(file('evidence/bounds.json'));
const cases=JSON.parse(file('bench/cases.json'));
for(const fn of ['core.js','app.js','style.css'])assert(html.includes(file('demo/'+fn)));
assert(!/<script[^>]+src=|<link[^>]+href=|fetch\(|XMLHttpRequest|https?:\/\/localhost/.test(html));
assert(!html.includes('__DATA__'));
new Function(file('demo/app.js'));
const norm=color=>color>>>0;
const p=Lab.palette;
const rows=[];
function verifyPanels(d,w,k,t,v) {
  const [ct,zero,bound]=Lab.render(d,w,k,t,v);
  const [labels,plain,mask]=Lab.render(d,w,k,t,v,{mask:true,labels:true,changes:false});
  assert.equal(ct.length,384*384);
  const [y,x]=d.boxes[k];
  const center=Lab.at(v,x+64-v.left,y+64-v.top);
  assert.equal(center.k,k);
  for(let j=0;j<9;j++){
    const id=v.ids[j];
    for(const delta of [0,1,59,127]){
      const a=128*(j%3)+delta,b=128*Math.floor(j/3)+delta;
      const n=b*384+a,hit=Lab.at(v,a,b);
      if(id<0){assert.equal(hit,null);continue;}
      assert.equal(hit.i,id*16384+129*delta);
      assert.deepEqual([hit.row,hit.col],d.boxes[id].map(z=>z+delta));
      const z=Lab.point(d,w,hit.i,t);
      const ink=norm(z.zero?p.pos:p.blank);
      assert.equal(plain[n],ink);
      assert.equal(zero[n],z.changed?norm(p.diff):ink);
      assert.equal(labels[n],norm(z.label===null?p.unlabelled:z.label?p.pos:p.blank));
      const hidden=c=>c===norm(p.stripe)||c===norm(p.undecided);
      assert.equal(hidden(bound[n]),!z.known);
      assert.equal(hidden(mask[n]),z.exposed);
      if(z.known)assert.equal(bound[n],norm(z.exposed&&z.lo?p.retained:z.lo?p.pos:p.blank));
      if(id===k)assert([0xff2a364a,0xff202836].includes(ct[n]));
    }
  }
}
(async()=>{
  let combinations=0,positions=0,neighbor=0;
  const total=Lab.columns.map(()=>0);
  assert.equal(scrolls.length,3);
  for(const [s,entry] of scrolls.entries()){
    const d=await Lab.load(entry),oracle=expected[s];
    assert.equal(hash(d.ct),oracle.ct);assert.equal(hash(d.ref),oracle.ref);
    assert.deepEqual(d.boxes,cases[d.tag].boxes.map(([y,b,x,r])=>[y,x]));
    assert.equal(d.trials.length,d.boxes.length+1);
    await assert.rejects(Lab.frame(d,d.boxes.length),RangeError);
    for(let k=-1;k<d.boxes.length;k++){
      const w=await Lab.frame(d,k),exp=oracle.checks[k+1];
      assert.equal(exp.index,k);assert.equal(hash(w),exp.sha256);
      const v=Lab.viewport(d,Math.max(k,0));
      const old=k<0?prior[d.tag].original:prior[d.tag].trials[k];
      for(let j=0;j<w.length;j++){
        const h=w[j],a=(h>>3)&7,b=(h>>6)&7,c=h&7,r=d.ref[j]&7;
        if(a>b||c<a||c>b||r<a||r>b||b>5)throw Error('Bound violation');
      }
      for(let t=0;t<5;t++){
        const stats=Lab.measure(d,w,k,t);
        assert.deepEqual(stats,exp.stats[t]);
        assert.equal(stats[5],0);assert.equal(stats[2]-stats[1],stats[6]);
        if(t===2){
          assert.deepEqual(stats.slice(0,8),[old.valid,old.full_exposure_mask_retained,old.retained_valid,
            old.flips_valid,old.flips_outside_valid,old.retained_flips,old.recovered_valid,old.recovered_valid_disagree_ink]);
          if(k>=0){stats.forEach((n,i)=>total[i]+=n);neighbor+=Number(stats[4]>0);}
        }
        if(k<0){assert.equal(stats[10],0);continue;}
        verifyPanels(d,w,k,t,v);combinations++;positions+=w.length;
        rows.push([d.tag,k+1,'withheld',...d.boxes[k],Lab.thresholds[t].toFixed(2),...stats]);
      }
    }
    console.log(d.tag,d.boxes.length,'outages, all five cutoffs and reference OK');
  }
  assert.equal(combinations,410);assert.equal(neighbor,79);
  assert.deepEqual(total.slice(0,8),[22894051,17582586,18623020,311253,156574,0,1040434,115730]);
  assert.deepEqual(report,JSON.parse(file('evidence/combined.json')));
  const csv=[['surface','trial','state','row','column','cutoff',...Lab.columns],...rows].map(r=>r.join(',')).join('\r\n')+'\r\n';
  if(process.argv.includes('--write-csv'))fs.writeFileSync(path.join(__dirname,'../evidence/trials.csv'),csv.replaceAll('\r\n','\n'));
  else assert.equal(file('evidence/trials.csv').replaceAll('\r\n','\n'),csv.replaceAll('\r\n','\n'));
  console.log('PASS',combinations,'outage/cutoff combinations, 15 restored checks,',positions,'repeated output comparisons.');
})().catch(e=>{console.error(e);process.exitCode=1});
