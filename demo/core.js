'use strict';
// The static HTML and the test harness use this exact module.
const Lab = (() => {
  const side=128, area=side*side, width=384;
  const thresholds=[.3,.4,.5,.6,.7];
  const columns=['labelled','mask_kept','bounds_kept','flips_labelled','flips_outside',
    'retained_flips','extra','extra_label_errors','extra_positive','extra_labelled_ink','flips_all'];
  async function unpack(b64) {
    const bytes=Uint8Array.from(atob(b64),c=>c.charCodeAt(0));
    const stream=new Blob([bytes]).stream().pipeThrough(new DecompressionStream('gzip'));
    return new Uint8Array(await new Response(stream).arrayBuffer());
  }
  async function load(entry) {
    const [ct,ref,raw]=await Promise.all([entry.ct,entry.ref,entry.trials[0].raw].map(unpack));
    if(ct.length!==entry.boxes.length*area || ref.length!==ct.length || raw.length!==ct.length*2)
      throw new Error('Incomplete replay');
    const base=new Uint16Array(raw.buffer);
    return {...entry,ct,ref,base};
  }
  async function frame(d,k) {
    if(k===-1)return d.base;
    if(!Number.isInteger(k)||k<0||k>=d.boxes.length)throw new RangeError('Unknown test block');
    const words=new Uint16Array((await unpack(d.trials[k+1].raw)).buffer);
    if(words.length!==d.base.length)throw new Error('Bad frame length');
    for(let i=0;i<words.length;i++)words[i]^=d.base[i];
    return words;
  }
  // Threshold cut point t is indexed from zero. Bins count thresholds met using >=.
  function measure(d,w,k,t) {
    const r=d.ref,a=Array(columns.length).fill(0);
    for(let i=0;i<r.length;i++) {
      const s=w[i], orig=(r[i]&7)>t, diff=((s&7)>t)!==orig;
      const pos=((s>>3)&7)>t, kept=pos||((s>>6)&7)<=t, exposed=!!(s&512);
      if(diff) {a[10]++;if(kept)a[5]++;}
      if(!(r[i]&8))continue;
      a[0]++;
      if(!exposed)a[1]++;
      if(kept)a[2]++;
      if(diff){a[3]++; if((i>>14)!==k)a[4]++;}
      if(kept&&exposed) {
        a[6]++;
        if(pos!==!!(r[i]&16))a[7]++;
        if(pos){a[8]++; if(r[i]&16)a[9]++;}
      }
    }
    return a;
  }
  function viewport(d,k) {
    // Maximum sampled coverage within a contiguous 3x3 window containing k.
    const [y,x]=d.boxes[k];
    let best=-1,v;
    for(let dy=0;dy<=2;dy++)for(let dx=0;dx<=2;dx++){
      const top=y-128*dy,left=x-128*dx, ids=[];
      for(let j=0;j<9;j++)ids.push(d.boxes.findIndex(([r,c])=>
        r===top+128*Math.floor(j/3)&&c===left+128*(j%3)));
      const score=ids.filter(i=>i>=0).length*10-Math.abs(dy-1)-Math.abs(dx-1);
      if(score>best){best=score;v={top,left,ids};}
    }
    return v;
  }
  function at(v,x,y) {
    if(x<0||y<0||x>=width||y>=width)return null;
    const k=v.ids[(y>>7)*3+(x>>7)];
    if(k<0)return null;
    return {k,i:k*area+(y&127)*side+(x&127),row:v.top+y,col:v.left+x};
  }
  function point(d,w,i,t){
    const truth=d.ref[i],code=w[i];
    const ref=(truth&7)>t,zero=(code&7)>t,lo=((code>>3)&7)>t,hi=((code>>6)&7)>t;
    return {ref,zero,lo,hi,known:lo===hi,changed:ref!==zero,exposed:!!(code&512),
      label:truth&8?!!(truth&16):null};
  }
  function rgb(r,g,b){return (255<<24)|(b<<16)|(g<<8)|r;}
  const palette={blank:rgb(18,30,37),pos:rgb(253,238,198),diff:rgb(255,119,73),
    undecided:rgb(78,102,119),stripe:rgb(92,118,135),retained:rgb(92,228,185),
    unlabelled:rgb(54,67,75),hot:rgb(244,149,91)};
  // Each pixel in each panel corresponds to the same pixel on the CT surface.
  function render(d,w,k,t,v,options={}) {
    const p=palette,[min,max]=d.levels, {mask=false,labels=false,changes=true}=options;
    const planes=Array.from({length:3},()=>new Uint32Array(width*width));
    const table=Array.from({length:256},(_,b)=>{
      const f=Math.max(0,Math.min(1,(b-min)/(max-min)));
      return rgb(28+214*f|0,23+193*f|0,21+150*f|0);
    });
    for(let y=0;y<width;y++)for(let x=0;x<width;x++){
      const n=y*width+x,hit=at(v,x,y), hatch=(x+y)%10<2;
      if(!hit){planes[0][n]=planes[1][n]=planes[2][n]=hatch?rgb(35,46,54):rgb(25,36,43);continue;}
      const z=point(d,w,hit.i,t),omitted=hit.k===k;
      const extra=z.exposed&&z.known;
      const ink=z.zero?p.pos:p.blank;
      planes[0][n]=labels?(z.label===null?p.unlabelled:z.label?p.pos:p.blank):
        omitted?(hatch?rgb(74,54,42):rgb(54,40,32)):table[d.ct[hit.i]];
      planes[1][n]=z.changed&&changes?p.diff:ink;
      planes[2][n]=(mask?z.exposed:!z.known)?(hatch?p.stripe:p.undecided):
        extra&&z.lo?p.retained:z.lo?p.pos:p.blank;
    }
    return planes;
  }
  return {area,width,thresholds,columns,load,frame,measure,viewport,at,point,render,palette};
})();
if(typeof module!=='undefined')module.exports=Lab;
