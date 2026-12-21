const fs=require('fs'),vm=require('vm'),assert=require('assert');
const file=process.argv[2],html=fs.readFileSync(file,'utf8');
const data=html.split('<script id="data" type="application/json">')[1].split('</script>')[0];
const script=html.split('<script>')[1].split('</script>')[0];
const nodes=new Map();let intervalFn=null,exported=null;
class Element {
 constructor(id){this.id=id;this.value='';this.textContent='';this._html='';this.disabled=false;this.hidden=false;this.classList={toggle:(k,v)=>{if(k==='hidden')this.hidden=v}};}
 set innerHTML(v){this._html=v;if(['scenario','size','a','b'].includes(this.id)){const matches=[...v.matchAll(/<option value="([^"]+)">/g)].map(x=>x[1]);if(!matches.includes(this.value))this.value=matches[0]||'';}}
 get innerHTML(){return this._html;}
 click(){if(this.onclick)this.onclick();}
}
const document={getElementById(id){if(!nodes.has(id))nodes.set(id,new Element(id));return nodes.get(id);},createElement(){return new Element('anchor')}};
document.getElementById('data').textContent=data;
const c={document,console,setInterval:(fn)=>{intervalFn=fn;return 1;},clearInterval:()=>intervalFn=null,setTimeout:()=>0,URL:{createObjectURL:(blob)=>{exported=blob;return 'blob:test'},revokeObjectURL(){}},Blob};
vm.createContext(c);vm.runInContext(script,c);
const E=id=>document.getElementById(id);
assert.equal(E('stepLabel').textContent,'1 / 96');
E('next').click();assert.equal(E('stepLabel').textContent,'2 / 96');
E('play').click();assert(intervalFn);intervalFn();intervalFn();assert.equal(E('stepLabel').textContent,'4 / 96');E('play').click();assert(!intervalFn);
E('size').value='6';E('size').onchange();assert.equal((E('panelA').innerHTML.match(/class="slot /g)||[]).length,6);
E('scenario').value='stress42';E('scenario').onchange();
E('a').value='Price-Aware';E('a').onchange();
E('b').value='LST';E('b').onchange();
E('step').value=95;E('step').oninput();
assert.equal(E('metricHeading').textContent,'Final matched-day measures');assert(!E('finalSessions').hidden);
const parsed=JSON.parse(data);const actual=parsed.scenarios.stress42.stations['6'].policies['Price-Aware'].summary.electricity_cost;
assert(E('comparison').innerHTML.includes(actual.toFixed(2)));
E('export').click();exported.text().then(t=>{assert.equal(JSON.parse(t).controller_a.summary.electricity_cost,actual);E('reset').click();assert(E('finalSessions').hidden);assert.equal(E('stepLabel').textContent,'1 / 96');console.log('PASS: JS syntax, scenario, size, policy selection, step, play/pause, reset, end-state summary, data export on simulated DOM. Not a real-browser visual test.')});
