'use strict';
// Exercise the local viewer's rendering function with a tiny document stub.
const fs=require('node:fs'), path=require('node:path'), vm=require('node:vm'), assert=require('node:assert/strict');
const html=fs.readFileSync(path.join(__dirname,'..','docs','preview.html'),'utf8');
const fixture=html.split('id="results">')[1].split('</script>')[0];
const [results,images]=JSON.parse(fixture), cells={};
for(const [,id] of html.matchAll(/ id="([A-Za-z]+)"/g)){
  assert(!cells[id]);
  cells[id]={addEventListener(event,fn){assert.equal(event,'change');this.update=fn}};
}
cells.results.textContent=fixture;
const models=['reader-v3','reader-v4','argus-v3'],tags=['pherc0814-46527','pherc0139-w016','pherc1667-w029'],orders=['weight','area','raster'];
for (const [key,values] of [['model',models],['scroll',tags],['order',orders]]){
 const used=html.split('<select id="'+key+'">')[1].split('</select>')[0];
 assert.deepEqual(Array.from(used.matchAll(/value="([^"]+)"/g),m=>m[1]),values);
 cells[key].value=values[0];
}
cells.extra.checked=true;
vm.runInNewContext(html.split('<script>')[1].split('</script>')[0],{document:{getElementById:id=>cells[id]}},{timeout:2000});
let count=0;
for (const model of models) for(const scroll of tags) for(const order of orders) for(const flag of [false,true]){
 cells.model.value=model;cells.scroll.value=scroll;cells.order.value=order;cells.extra.checked=flag;
 cells[['model','order','scroll','extra'][count%4]].update();
 const prefix=model+'/'+scroll+'/',key=prefix+order,r=results[key];
 const expected={early:key+(flag?'-extra':'-preview'),mask:key+'-mask',final:prefix+'final',labels:'reader-v3/'+scroll+'/labels'};
 for (const [id,src] of Object.entries(expected)){
    assert(images[src]?.startsWith('iVBOR'));
    assert.equal(cells[id].src,'data:image/png;base64,'+images[src]);
 }
 assert.equal(cells.added.hidden,!flag);
 assert.equal(cells.calls.textContent,r.calls+' / '+r.total);
 assert.equal(cells.coverage.textContent,[r.full_support,r.retained].map(n=>(100*n/r.valid).toFixed(1)+'%').join(' → '));
 assert.equal(cells.flips.textContent,'0');
 assert.equal(cells.gain.textContent,'+'+(r.retained-r.full_support).toLocaleString('en-US'));
 assert(cells.errors.textContent.includes(r.errors.toLocaleString('en-US')));
 assert(cells.patches.textContent.includes(r.decided_patches));
 count++;
}
assert.equal(Object.keys(results).length,27);
console.log('PASS',count,'preview combinations,',Object.keys(images).length,'embedded maps');
