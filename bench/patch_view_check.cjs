// Offline regression test. Run with node bench/patch_view_check.cjs
const vm=require("node:vm"),fs=require("node:fs"),assert=require("node:assert/strict");
const html=fs.readFileSync("docs/patches.html","utf8");
const script=html.split("<script>")[1].split("</script>")[0];
const ids=Array.from(html.matchAll(/ id="([^"]+)"/g),m=>m[1]);
const dom=Object.fromEntries(ids.map(id=>[id,{selectedIndex:0,checked:false}]));
dom.scrolls.children=[0,1,2].map(()=>({setAttribute(k,v){this[k]=v}}));
const canvas={
 createImageData(w,h){ return {data:new Uint8ClampedArray(w*h*4)}; },
 putImageData(im){this.pixels=im.data},fillRect(){}
};
for(let j=0;j<4;j++){const g=Object.create(canvas);dom["c"+j].getContext=()=>g}
const env={document:{getElementById:(id)=>dom[id]},atob,assert,console};
vm.runInNewContext(script+`
let images=0,checks=0,switched=0;
for(let i=0;i<3;i++){
 buttons[i].onclick();
 for(let m=0;m<3;m++){
  $('model').selectedIndex=m;
  $('model').onchange();
  assert.equal(run.total,[14,20,32][i]);
  assert.equal(run.n,[85,68,134][i]);
  assert.ok($('totals').innerHTML.includes('>'+[279,274,279][m]+'<'));
  $('half').onclick();
  assert.equal(+$('step').value,run.total/2);
  $('end').onclick();
  for(let j=1;j<3;j++)assert.deepEqual($('c0').getContext().pixels,$('c'+j).getContext().pixels);
  $('full').checked=true;$('full').onchange();
  assert.deepEqual($('c2').getContext().pixels,$('c3').getContext().pixels);
  $('full').checked=false;$('full').onchange();
  $('zoom').selectedIndex=1;
  for(let k=0;k<exp.coords.length;k++){
   $('region').selectedIndex=k;$('region').onchange();
   assert.equal(lut[0],16384*k);assert.equal(lut[16383],16384*(k+1)-1);
   assert.ok($('focus').innerHTML.includes('region '+k+' '));switched++;
  }
  $('example').onclick();
  assert.equal($('region').selectedIndex,exp.start);
  assert.equal(lut.length,384*384);
  for(let t=0;t<=run.total;t++){
   $('step').value=String(t);$('step').oninput();
   for(let j=0;j<3;j++){
    const pix=$('c'+j).getContext().pixels;
    let n=0;
    for(let k=0;k<lut.length;k++){
     const p=lut[k];
     const col=p===-1?3:t<ticks[j][p]?2:final[p];
     if(pix[k*4]!==palette[col][0]||pix[k*4+1]!==palette[col][1]||pix[k*4+2]!==palette[col][2])throw Error("mask");
     if(col===2)n++;
    }
    assert.equal($('r'+j).textContent,run.count[j][t]+' / '+run.n);
    if(t===0)assert.ok(n>0);
    images++;
   }
   checks++;
  }
 }
}
console.log({images,checks,switched});
`,env);

