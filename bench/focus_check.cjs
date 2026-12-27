// Offline check only. No requests, messages or issue creation.
const fs=require('node:fs'),vm=require('node:vm'),assert=require('node:assert/strict');
const html=fs.readFileSync('docs/focus.html','utf8');
const body=html.split('<script>')[1].split('</script>')[0];
const elements=Object.fromEntries(Array.from(html.matchAll(/ id="([^"]+)"/g),m=>[m[1],{selectedIndex:0,removeAttribute(k){delete this[k]}}]));
elements.answers.children=['View A','View B','Equally useful','Would still wait'].map(textContent=>({textContent,setAttribute(k,v){this[k]=v}}));
elements.scroll.selectedIndex=1;
const env={assert,URL,console,document:{getElementById:k=>elements[k]}};
vm.runInNewContext(body+`
let total=0;
for(let s=0;s<3;s++)for(let model=0;model<3;model++){
 el('scroll').selectedIndex=s;el('model').selectedIndex=model;
 el('model').onchange();
 assert.equal(item.model,model);assert.ok(item.auto>0);
 const prior=item;el('shuffle').onclick();assert.notEqual(prior,item);
 for(let i=0;i<subset.length;i++)for(let j=0;j<4;j++){
  el('region').selectedIndex=i;el('region').onchange();
  assert.ok(el('result').hidden);assert.equal(el('reply').href,undefined);
  assert.equal(item.region,i);assert.equal(item.scroll,sids[s]);
  assert.equal(el('a').src.split(',')[1],item.images[flip]);
  assert.equal(el('b').src.split(',')[1],item.images[1-flip]);
  assert.ok(choices.every(c=>!c.disabled));
  choices[j].onclick();assert.equal(el('result').hidden,false);
  assert.equal(el('truth').src.split(',')[1],item.images[3]);
  assert.equal(el('final').src.split(',')[1],item.images[2]);
  const url=new URL(el('reply').href),report=url.searchParams.get('body');
  assert.equal(url.origin+url.pathname,issue);
  assert.ok(report.includes('region '+i+'\\n'));
  assert.ok(report.includes('before checking the final map: '+(j<2?['Automatic','Focus Mode'][flip^j]:choices[j].textContent)));
  assert.ok(choices.every(c=>c.disabled));choose((j+1)%4);assert.equal(el('reply').href,url.href);
  total++;
 }
}
assert.equal(total,984);console.log(total,'choice and disclosure checks passed');
`,env);

