'use strict';
// Optional print plate. The offline demo and verification suite need no graphics dependency.
const fs=require('fs'),path=require('path'),Lab=require('./core.js');
const {createCanvas}=require('@napi-rs/canvas');
const data=JSON.parse(fs.readFileSync(path.join(__dirname,'../docs/index.html'),'utf8').split('id="dataset">')[1].split('</script>')[0]);
const width=1472,height=1280;
const paper='#f8f8f2',ink='#183732',muted='#49625d',green='#006551';
const sheet=createCanvas(width,height),g=sheet.getContext('2d');
const rect=(x,y,w,h,c)=>{g.fillStyle=c;g.fillRect(x,y,w,h)};
const text=(msg,x,y,size,color=ink,bold=false,font='Arial')=>{
  g.font=(bold?'bold ':'')+size+'px '+font;
  g.fillStyle=color;g.fillText(msg,x,y);
};
const fmt=n=>n.toLocaleString('en-US');
const x0=161,dx=321,side=306;
function panel(arr,x,y){
  const src=createCanvas(384,384),c=src.getContext('2d'),im=c.createImageData(384,384);
  new Uint32Array(im.data.buffer).set(arr);c.putImageData(im,0,0);g.drawImage(src,x,y,side,side);
}
(async()=>{
 rect(0,0,width,height,paper);
 text('INKBATCH     /     HERCULANEUM PAPYRI     /     READER V3 INT8',32,38,17,green,true);
 text('What changes when one scan block goes missing?',32,95,48,ink,false,'Georgia');
 text('Each row follows one 128 × 128 block through removal and restoration. All views use the same 0.50 cutoff.',32,135,22,muted);
 const titles=['Scan with gap','Zero fill','InkBatch','Restored reference'];
 titles.forEach((l,j)=>text(l,x0+j*dx,188,24,j===2?green:ink,true));
 for(let row=0;row<3;row++){
   const d=await Lab.load(data.scrolls[row]),k=[0,4,24][row],v=Lab.viewport(d,k),w=await Lab.frame(d,k);
   const [ct,zero,bounds]=Lab.render(d,w,k,2,v);
   const ref=Lab.render(d,d.base,-1,2,v)[1];
   const y=207+row*322;
   [ct,zero,bounds,ref].forEach((a,j)=>panel(a,x0+j*dx,y));
   const pos=v.ids.indexOf(k),sx=x0+pos%3*102,sy=y+Math.floor(pos/3)*102;
   g.lineWidth=2;g.strokeStyle='#ffbb85';g.strokeRect(sx+1,sy+1,100,100);
   text('GAP',sx+31,sy+57,18,'#ffdec2',true);
   let changed=0,extra=0;
   for(let b=0;b<384;b++)for(let a=0;a<384;a++){
     const hit=Lab.at(v,a,b);if(!hit)continue;
     const z=Lab.point(d,w,hit.i,2);
     if(z.changed)changed++;
     if(z.exposed&&z.known)extra++;
   }
   text('PHerc.',30,y+22,17,muted,true);
   text(['814','139','1667'][row],30,y+60,35,ink,true);
   text('Block '+String(k+1).padStart(2,'0'),30,y+91,17,muted);
   text('Changed',30,y+155,17,muted);text(fmt(changed),30,y+183,22,ink,true);
   text('Extra kept',30,y+231,17,muted);text('+'+fmt(extra),30,y+259,22,green,true);
 }
 const names=['Below cutoff','At or above','Changed','Extra positive','Undecided','Outside sample'];
 const colors=['#121e25','#fdeec6','#ff7749','#5ce4b9','#4e6677','#19242b'];
 names.forEach((l,i)=>{
    const x=[32,248,458,643,895,1113][i];
    rect(x,1184,21,21,colors[i]);
    g.strokeStyle='#263b3644';g.lineWidth=1;g.strokeRect(x,1184,21,21);
    if(i>3){for(let q=3;q<=19;q+=5){g.beginPath();g.moveTo(x,1184+q);g.lineTo(x+q,1184);g.strokeStyle='#ffffff84';g.stroke()}}
    text(l,x+31,1201,19,ink,true);
 });
 text('Counts cover displayed pixels only, including unlabelled areas. Extra kept includes both positive and negative decisions beyond masking.',32,1237,18,muted);
 text('Vesuvius Challenge data   /   CC BY-NC 4.0   /   Simulated outages on real scans   /   Model stability does not confirm writing.',32,1266,17,green);
 fs.writeFileSync(path.join(__dirname,'../evidence/replay.png'),sheet.toBuffer('image/png'));
})().catch(e=>{console.error(e);process.exitCode=1});
