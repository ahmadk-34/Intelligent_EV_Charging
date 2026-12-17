"""Offline self-contained review of the balanced study. No network resources."""

from ev_charging import provenance
from ev_charging.deep_training import canonical
from experiments.balanced_analysis import checked
from experiments.balanced_plan import ROOT
from experiments.balanced_run import lock, publish, session
from tests.check_torch_environment import verified_manifest

TEMPLATE = r"""<!doctype html>
<html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Charging under contention · Phase 5</title>
<style>
*{box-sizing:border-box}body{margin:0;background:#f2f5f3;color:#152f35;
font:15px/1.5 system-ui,sans-serif;font-variant-numeric:tabular-nums}
main,header>div{max-width:1310px;margin:auto;padding:24px 4%}
header{background:#102f36;color:white;border-bottom:5px solid #dfb474}
header p{color:#c7dedb;max-width:72ch;margin-bottom:4px}
b.tag{color:#9ae3ca;font-size:12px;letter-spacing:.13em}
h1{font-size:clamp(28px,5vw,52px);line-height:1.08;letter-spacing:-.04em;margin:.35em 0}
h2,h3{line-height:1.25;letter-spacing:-.025em;margin:0 0 .6em}
h2{font-size:24px}h3{font-size:18px}p{max-width:93ch}
section,details{margin:16px 0;background:white;border:1px solid #dbe4df;
border-radius:14px;padding:clamp(14px,2.4vw,28px);min-width:0}
.controls,.cards,.grid{display:grid;gap:12px;grid-template-columns:repeat(auto-fit,minmax(min(188px,100%),1fr))}
.grid{grid-template-columns:repeat(auto-fit,minmax(min(380px,100%),1fr))}
.grid>div{min-width:0}label{display:block;font-weight:620;font-size:13px}
select{display:block;width:100%;padding:9px;border:1px solid #79978f;
background:#fff;border-radius:7px;font:inherit;font-weight:450;color:inherit;margin-top:4px}
.card{background:#eaf4ef;padding:14px;border-radius:9px;overflow-wrap:anywhere}
.card strong{font-size:25px;display:block;letter-spacing:-.04em}
.muted,small{color:#48616a;font-size:13px}summary{cursor:pointer;font-weight:700}
.scroll{overflow:auto;max-height:515px}table{border-collapse:separate;border-spacing:0;
font-size:13px;white-space:nowrap;width:100%;text-align:right}
td,th{border-bottom:1px solid #e3e9e6;padding:8px 10px}th{background:#eaf1ee;
position:sticky;top:0}td:first-child,th:first-child{text-align:left}
tr:hover td{background:#eef8f5}svg{width:100%;display:block;overflow:visible}
svg text{fill:#364c54;font-size:13px}circle:hover{stroke:#0a3034;stroke-width:3px}
.notice{padding:12px 16px;border-left:4px solid #b47b26;background:#fff6e6}
nav{display:flex;flex-wrap:wrap;gap:16px;margin:0 0 22px}a{color:#125e54;font-weight:650}
code{overflow-wrap:anywhere}article{margin-top:20px}#audit{font-size:13px}
@media(max-width:600px){main,header>div{padding:16px}svg text{font-size:16px}
td,th{padding:7px}h2{font-size:21px}.card strong{font-size:21px}}
</style>
<header><div><b class="tag">INTELLIGENT EV CHARGING &nbsp; / &nbsp; PHASE 05</b>
<h1>Charging under contention</h1>
<p>Can a learned scheduler protect service while managing electricity costs?
Paired synthetic days · nominal training · CPU float64</p></div></header>
<main><nav><a href="#confirmation">Confirmation</a><a href="#search">Search</a>
<a href="#profiles">Individual days</a><a href="#methods">Methods</a></nav>
<section><h2>Primary comparison</h2><div id="headline" class="cards"></div>
<p>Double DQN minus DQN at identical C00 settings, mean daily return per
charger with equal weight for sizes 2, 3 and 6. Higher is better. Intervals
are descriptive and conditional on this study.</p></section>
<section id="confirmation"><h2>Independent confirmation</h2>
<div class="controls">
<label>Station<select id="size"></select></label>
<label>Demand<select id="load"></select></label>
<label>Metric<select id="metric"></select></label>
<label>First method<select id="agent"></select></label>
<label>Comparator<select id="other"></select></label></div>
<div id="contrast" aria-live="polite"></div>
<div class="grid"><div><h3 id="compareTitle"></h3><div id="bars"></div></div>
<div><h3>Service and daily bill</h3><div id="scatter"></div></div></div>
<p class="muted">Horizontal lines show paired-design bootstrap intervals for
each method. Use the paired difference above to compare two methods. Hover
over markers for details. Service rates here pool numerators and denominators.</p>
<div id="table"></div>
<article><h3>Daily distribution and training variability</h3><div id="dist"></div></article>
<article><h3>Demand transfer and station size</h3><div id="transfer"></div></article>
</section>
<section id="search"><h2>Screening and finalist selection</h2>
<p id="chosen"></p><div class="controls">
<label>Stage<select id="stage"></select></label>
<label>Algorithm<select id="algorithm"></select></label>
<label>Configuration<select id="candidate"></select></label>
<label>Station<select id="trainSize"></select></label>
<label>Training repetition<select id="rep"></select></label>
<label>Training measurement<select id="measure"></select></label>
</div><p id="recipe"></p><div id="ranks"></div><article class="grid">
<div><h3>Training blocks</h3><div id="learning"></div></div>
<div><h3>Frozen return · nominal CU/day</h3><div id="validation"></div></div>
</article><p class="muted">Training values average consecutive blocks,
including exploration. Validation uses only the two planned greedy checkpoints.
Connecting lines do not represent intermediate observations.</p>
<div id="diagnostics"></div>
<details><summary>All fits, stability and compute</summary><div id="fits"></div></details>
</section>
<section id="profiles"><h2>Individual charging day</h2>
<p id="day"></p><div id="profile"></div><div id="bound"></div></section>
<section id="methods"><h2>Interpretation and limits</h2>
<p>Training used nominal demand. Low and high demand are off-distribution
transfer on separate days. Matching applies within a load. Each station
has its own network and a feasible mask over 3, 9, 27 or 729 joint actions.
Contention counts intervals when individually available maxima exceed the grid cap.
This can change with earlier actions.</p>
<p>Five independent training blocks and 64 nominal or 32 shifted days.
The 10,000 crossed bootstrap draws preserve block and day pairing. A dash
indicates an undefined value or unavailable interval. Deterministic baselines
are evaluated once per day. Their repetition spread is undefined. For nominal
training curves, a half label identifies the midpoint checkpoint.</p>
<p>The historical service check requires both paired 95% intervals for admitted
energy fulfillment and completion within ±2 percentage points and a strictly
negative upper bill difference for supported savings. A low bill alone can
reflect missed charging. The Phase 6 margin remains open.</p>
<p>Only aggregate nominal C00 reward per charger is primary. All other
comparisons are secondary, including the separately selected settings.
Selection uncertainty, multiplicity, synthetic offers, the fixed tariff and
five blocks constrain interpretation. The Phase 4 tabular results use other
days and cannot be paired here. No convergence or deployment claim.</p>
<p id="audit"></p></section></main>
<script id="records" type="application/json">__DATA__</script>
<script>
const D=JSON.parse(document.getElementById("records").textContent),
$=id=>document.getElementById(id), v=id=>$(id).value,
put=(id,html)=>$(id).innerHTML=html, fmt=(x,p=2)=>x==null?"—":x.toFixed(p),
range=x=>x.low==null?"—":"["+fmt(x.low)+", "+fmt(x.high)+"]",
pct=x=>x==null?"—":fmt(100*x,1)+"%", R="cumulative_reward",
F="admitted_fulfillment", B="electricity_cost", C="admitted_completion_rate";
const metrics={cumulative_reward:"Return · CU/day",electricity_cost:"Bill · CU/day",
grid_energy_kwh:"Grid kWh",battery_gain_kwh:"Battery kWh",loss_kwh:"Loss kWh",
unmet_kwh:"Shortage kWh",all_offer_unmet_kwh:"Offered shortage kWh",
admitted_fulfillment:"Admitted fulfillment",admitted_completion_rate:"Admitted completion",
all_offer_fulfillment:"Offered fulfillment",all_offer_completion_rate:"Offered completion",
admitted:"Admissions",rejected:"Rejections",offered:"Offers",completed:"Completions",
utilization:"Non-idle / opportunities",grid_use:"Grid energy utilization",
contention:"Contention",capacity_violations:"Capacity violations",peak_average_kw:"Peak average kW",
peak_instantaneous_kw:"Instantaneous peak kW",opportunities:"Opportunities",active:"Active intervals",
admitted_requested_kwh:"Admitted demand kWh",offered_requested_kwh:"Offered demand kWh"};
const methods=Object.keys(D.cells["2-nominal"].inference), colors=["#006e60","#bd522a","#3e62a2","#965487"];
function options(id,map,initial){
 const before=initial??v(id); if(Array.isArray(map))map=Object.fromEntries(map.map(k=>[k,k]));
 put(id,Object.entries(map).map(([k,l])=>'<option value="'+k+'">'+l+'</option>').join(""));
 if(Object.hasOwn(map,before))$(id).value=before;
}
function table(headers,rows){return '<div class="scroll"><table><thead><tr>'+
 headers.map(x=>'<th>'+x+'</th>').join("")+'</tr></thead><tbody>'+
 rows.map(row=>'<tr>'+row.map(x=>'<td>'+x+'</td>').join("")+'</tr>').join("")+'</tbody></table></div>'}
const cards=items=>items.map(([a,b])=>'<div class="card">'+a+'<strong>'+b+'</strong></div>').join("");
function graph(id,series,xname,yname,rows=false){
 const all=series.flatMap(s=>s[1]).filter(p=>p[1]!=null);
 if(!all.length){put(id,"No defined measurements");return}
 const xs=all.flatMap(p=>[p[0],p[3]??p[0],p[4]??p[0]]),ys=all.map(p=>p[1]);
 const lo=Math.min(...xs),hi=Math.max(...xs),bottom=Math.min(...ys),top=Math.max(...ys),
 x=t=>134+348*(t-lo)/(hi-lo||1),y=t=>245-215*(t-bottom)/(top-bottom||1);
 let svg='<svg role="img" aria-label="'+xname+' versus '+yname+'" viewBox="0 0 530 316">';
 for(let i=0;i<5;i++){
  let a=lo+(hi-lo)*i/4,b=bottom+(top-bottom)*i/4;
  svg+='<path d="M'+x(a)+' 22V252" stroke="#dce6e2"/><text text-anchor="middle" x="'+x(a)+'" y="272">'+fmt(a,Math.abs(hi-lo)<3?2:1)+'</text>';
  if(!rows)svg+='<text x="118" text-anchor="end" y="'+(y(b)+4)+'">'+fmt(b)+'</text>';
 }
 svg+='<text x="302" y="304" text-anchor="middle">'+xname+'</text><text x="12" y="15">'+yname+'</text>';
 series.forEach(([label,pts,color,line])=>{
  if(line)svg+='<polyline fill="none" stroke="'+color+'" stroke-width="2.4" points="'+
   pts.filter(p=>p[1]!=null).map(p=>x(p[0])+","+y(p[1])).join(" ")+'"/>';
  pts.forEach(([u,w,name,l,h])=>{
   if(w==null)return;
   if(rows)svg+='<text x="118" text-anchor="end" y="'+(y(w)+4)+'">'+name+'</text>';
   if(l!=null)svg+='<path stroke="'+color+'" stroke-width="2" d="M'+x(l)+' '+y(w)+'H'+x(h)+'"/>';
   svg+='<circle fill="'+color+'" cx="'+x(u)+'" cy="'+y(w)+'" r="4"><title>'+name+' · '+fmt(u,3)+(rows?"":" / "+fmt(w,3))+'</title></circle>';
  });
 });
 put(id,svg+'</svg>');
}
options("size",["1","2","3","6"],"2");options("load",{nominal:"1× nominal",low:"0.5× transfer",high:"3× transfer"});
options("metric",metrics);options("agent",methods.filter(k=>k.startsWith("D")),D.selected[1]);
const P=D.primary;put("headline",cards([["Δ CU / point / day",fmt(P.point)],["Descriptive 95% interval",range(P)],["Completed fits",D.fits.length],["Training days",D.counts.training]]));
function compare(){
 const n=v("size"),load=v("load"),cell=D.cells[n+"-"+load],a=v("agent"),k=v("metric"),
 stats=cell.stats, pairs=cell.pairs, get=(name,key)=>stats[name].metrics[key].ci;
 options("other",Object.keys(pairs).filter(s=>s.startsWith(a+" | ")).map(s=>s.split(" | ")[1]));
 const b=v("other"),pair=pairs[a+" | "+b],d=pair.metrics[k];
 put("contrast",'<p class="notice"><b>'+a+' − '+b+' · '+metrics[k]+'</b> &nbsp; '+fmt(d.point,4)+' &nbsp; 95% '+range(d)+
 ' &nbsp; Service · '+pair.service+' &nbsp; Supported savings · '+(pair.saving?"Yes":"No")+'</p>');
 put("compareTitle",metrics[k]+" · 95% intervals");
 graph("bars",methods.map((name,i)=>{let o=get(name,k);return [name,[[o.point,-i,name,o.low,o.high]],name==a?colors[0]:name==b?colors[1]:colors[2]]}),metrics[k],"",true);
 graph("scatter",methods.map((name,i)=>[name,[[get(name,B).point,100*get(name,F).point,name]],name==a?colors[0]:name==b?colors[1]:colors[2]]),"Bill · CU","Admitted fulfillment %");
 put("table",table(["Method","Return CU","Bill CU","Energy %","Completion %","Offered energy %","Offered completion %","Unmet kWh","Conflict","Inference ms/day"],
 methods.map(m=>[m,fmt(get(m,R).point),fmt(get(m,B).point),pct(get(m,F).point),pct(get(m,C).point),pct(get(m,"all_offer_fulfillment").point),pct(get(m,"all_offer_completion_rate").point),fmt(get(m,"unmet_kwh").point),pct(get(m,"contention").point),fmt(cell.inference[m]*1000)])));
 put("dist",table(["Method","Estimate","Interval","Day mean","Median","Day SD","Block SD","Missing rows","Missing draws","Worst return day"],methods.map(m=>{
 let z=stats[m].metrics[k];return [m,fmt(z.ci.point,4),range(z.ci),fmt(z.mean,4),fmt(z.median,4),fmt(z.sd,4),fmt(z.block_sd,4),z.missing_rows,z.ci.missing,stats[m].worst[1]]})));
 put("transfer",table(["Chargers · "+a,"0.5×","Nominal","3×","Nominal contention","Lower demand return","Higher demand return"],[1,2,3,6].map(i=>{
 const nominal=D.cells[i+"-nominal"].stats[a];return [i,...["low","nominal","high"].map(l=>fmt(D.cells[i+"-"+l].stats[a].metrics[k].ci.point,4)),pct(nominal.metrics.contention.mean),fmt(nominal.strata.low.reward),fmt(nominal.strata.high.reward)]})));
 const h=cell.hindsight;
 put("day","First "+load+" day "+h.seed+" · repetition 1 · "+a+" in green and "+b+" in orange. Each point is one quarter hour.");
 graph("profile",[a,b].map((m,i)=>[m,cell.profiles[m].map((p,t)=>[t/4,p[0],m+" · tariff "+p[1]+" · shortage "+fmt(p[2])]),colors[i],true]),"Hour","Interval-average kW");
 put("bound","Discrete search · "+h.status+". Penalized cost lower bound "+fmt(h.lower)+" CU, proven minimum "+fmt(h.cost)+" CU. Delivery upper bound "+fmt(h.upper)+" kWh, proven maximum "+fmt(h.delivery)+" kWh. A dash leaves the discrete optimum unresolved. Exact equality of an executable schedule and a certified bound can also prove an optimum.");
}

const recipes=["Adam 0.001 · 128 × 128 ReLU · Huber 1 · replay 512 · warm-up 32 · batch 16 · frequency 4 · sync 8 · ε 0.8 → 0.1 over 192 decisions",
"Adam 0.0003","Linear decay over 40% of training","Constant ε 0.30","Huber 10","Replay 4096 · warm-up 128","Batch 32","Copy every 32 updates","64 × 64 ReLU","Half-squared loss","Every 8 decisions","SGD 0.001","Adam 0.003","Warm-up 128"];
put("chosen","Locked after finalist validation · "+D.selected.join(" and ")+". C00 remains the reference. Only final daily return per charger determined score. Eligibility requires positive aggregate delivery per size.");
options("stage",["Screen","Finalist","Confirmation"]);options("algorithm",{dqn:"DQN",double_dqn:"Double DQN"});
options("measure",{reward:"Return CU",bill:"Bill CU",td:"Mean absolute TD",loss:"Loss"});
function search(){
 const stage=$( "stage").selectedIndex,algo=v("algorithm"),fits=D.fits.filter(f=>f.stage==stage&&f.agent==algo);
 options("candidate",[...new Set(fits.map(f=>f.code))]);options("trainSize",[...new Set(fits.map(f=>f.n))]);
 options("rep",[...new Set(fits.map(f=>f.j+1))]);
 let f=fits.find(f=>f.code==v("candidate")&&f.n==v("trainSize")&&f.j+1==v("rep"));
 put("recipe",f.code+" · "+recipes[+f.code.slice(1)]+"<br><small>All changes are relative to C00 · "+recipes[0]+"</small>");
 put("ranks",stage==2?"Locked confirmation. No ranking or tuning.":table(["Candidate","Score","Block SD","Pooled fulfillment","Eligible","Setting"],D.ledger[stage][algo].map(r=>[r.code,fmt(r.score),fmt(r.sd),pct(r.pooled),r.eligible?"Yes":"No",recipes[+r.code.slice(1)]])));
 const measure=v("measure"),end=f.points.at(-1).day;
 graph("learning",[[f.code,f.points.map(p=>[p.day,p[measure],f.code]),colors[0],true]],"Training day",measure);
 graph("validation",[[f.code,[[end/2,f.frozen.half[R],"Half"],[end,f.frozen.nominal[R],"Final"]],colors[1],true]],"Training day","CU/day");
 put("diagnostics",table(["Updates","Target copies","Peak |Q|","Peak |TD|","Peak gradient norm","Fit s","Process peak MiB"],[[f.updates,f.copies,fmt(f.peak.max_abs_q),fmt(f.peak.max_abs_td),fmt(f.peak.gradient_norm),fmt(f.seconds),fmt(f.rss/1048576,1)]]));
}
put("fits",table(["Fit · zero-based block","Half return","Final return","Bill","Energy %","Completion %","Unmet","Peak |TD|","Peak norm","Training s","Total s"],D.fits.map(f=>[f.job,fmt(f.frozen.half[R]),fmt(f.frozen.nominal[R]),fmt(f.frozen.nominal[B]),pct(f.frozen.nominal[F]),pct(f.frozen.nominal[C]),fmt(f.frozen.nominal.unmet_kwh),fmt(f.peak.max_abs_td),fmt(f.peak.gradient_norm),fmt(f.train),fmt(f.seconds)])));
document.querySelectorAll("select").forEach(s=>s.addEventListener("change",s.closest("#search")?search:compare));
put("audit","Analysis SHA-256 · <code>__HASH__</code>");compare();search();
</script></html>"""


def render(data: dict, digest: str) -> str:
    """Embed the verified numeric payload without external scripts or requests."""
    payload = canonical(data).replace("<", "\\u003c")
    return TEMPLATE.replace("__HASH__", digest).replace("__DATA__", payload)


def main() -> None:
    with session() as clock:
        source = verified_manifest("experiments.balanced_report")
        data = checked("analysis")
        checksum = provenance.digest(ROOT/"analysis.json")
        page = render(data, checksum)
        path = ROOT/"report.html"
        if not path.exists():
            publish(path, page)
        if path.read_text() != page:
            raise ArithmeticError("HTML payload mismatch")
        if not (ROOT/"report_source.json").exists():
            lock("report_source", source)
        else:
            provenance.verify(checked("report_source"))
        print(lock("report", dict(html=provenance.digest(path), analysis=checksum)))
        clock.boundary()


if __name__ == "__main__":
    main()
