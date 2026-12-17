// Views consume only precomputed and verified records.
options("size", ["1","2","3","6"], "2");
options("load", {nominal:"1× nominal",low:"0.5× transfer",high:"3× transfer"});
options("metric",metrics);
options("agent",D.learned,"Double C00");
const P=D.primary;
put("headline",cards([["Δ CU / point / day",P?fmt(P.point):"Unresolved"],
  ["Descriptive 95% interval",P?range(P):"Incomplete panel"],
  ["Completed / planned",D.fits.length+" / "+D.counts.attempts],
  ["Statistical training days",D.counts.training.toLocaleString("en-US")]]));
const units=(x,key)=>["utilization","grid_use","contention",F,C,"all_offer_fulfillment",
  "all_offer_completion_rate"].includes(key)?pct(x):fmt(x);
put("decision",P?"Both anchors completed every required shared-grid block.":
  "The planned comparison is unresolved. Missing C00 blocks prevent an aggregate estimate. The selected settings remain secondary. See <a href='#stability'>failure rates and thresholds</a>.");
put("failureRates",table(["Configuration","1 charger","2 chargers","3 chargers","6 chargers","Failure rate"],
 D.learned.map(a=>{
   const counts=[1,2,3,6].map(n=>5-D.cells[n+"-nominal"].stats[a].ids.length);
   return [a,...counts.map(k=>k+" / 5"),pct(counts.reduce((x,y)=>x+y)/20)];
 })));
function differences(n,a) {
 const comparison=D.cells[n+"-nominal"].pairs[a+" | LST"];
 const show=k=>{
   const ci=comparison?.metrics[k], s=(k==C||k==F)?100:1;
   if(ci?.low==null)return "—";
   return [ci.point,ci.low,ci.high].map(p=>fmt(p*s,1)).reduce((p,l,i)=>p+(i==1?" [":", ")+l)+"]";
 };
 return [n+" · "+a,show(R),show(B),show(F),show(C),comparison?.service??"Incomplete"];
}
put("overview",table(["Station · C01 vs LST","Δ Return","Δ Bill","Δ Energy","Δ Completion","Service"],
 [1,2,3,6].flatMap(n=>D.selected.map(a=>differences(n,a)))));
const blocks=z=>z.ids.map(i=>i+1).join(", ")||"none";
function compare(){
  const n=v("size"),load=v("load"),cell=D.cells[n+"-"+load],a=v("agent"),k=v("metric"),
        stats=cell.stats, pairs=cell.pairs,
        get=(name,key)=>stats[name].metrics?.[key].ci??{point:null,low:null};
  options("other",Object.keys(pairs).filter(s=>s.startsWith(a+" | ")).map(s=>s.split(" | ")[1]),
          v("other")||"DQN C00");
  const b=v("other"),pair=pairs[a+" | "+b],d=pair?.metrics[k];
  put("contrast",'<p class="notice"><b>'+a+" − "+b+" · "+metrics[k]+'</b> &nbsp; '+
   (pair?fmt(d.point,4)+' &nbsp; 95% '+range(d)+' &nbsp; Service · '+pair.service+
   ' &nbsp; Supported savings · '+(pair.saving?"Yes":"No"):
   "Unresolved · the planned panel is incomplete. No paired estimate or service claim.")+'</p>'+
   '<p class="muted">Green · '+a+' &nbsp; Orange · '+b+
   '. Rate differences use fractions. A star marks conditional means for successful fits only. No interval is shown for missing blocks.</p>');
  put("compareTitle",metrics[k]+" · 95% intervals");
  const color=m=>m==a?colors[0]:m==b?colors[1]:colors[2];
  const visible=b.endsWith(" half")?[...methods,b]:methods;
  graph("bars",visible.filter(m=>get(m,k).point!=null).map((name,i)=>{
    const o=get(name,k);return [name,[[o.point,-i,name+(!stats[name].complete?"*":""),o.low,o.high]],color(name)];
  }),metrics[k],"",true);
  graph("scatter",visible.filter(m=>get(m,F).point!=null).map(name=>
    [name,[[get(name,B).point,100*get(name,F).point,name]],color(name)]),"Bill · CU","Admitted fulfillment %");
  const label=m=>m+(stats[m].complete?"":" *");
  put("table",table(["Method","Blocks","Return CU","Bill CU","Energy %","Completion %","Offered energy %","Offered completion %","Unmet kWh","Conflict","Inference ms/day"],
    visible.map(m=>[label(m),blocks(stats[m]),fmt(get(m,R).point),fmt(get(m,B).point),
      pct(get(m,F).point),pct(get(m,C).point),pct(get(m,"all_offer_fulfillment").point),
      pct(get(m,"all_offer_completion_rate").point),fmt(get(m,"unmet_kwh").point),
      pct(get(m,"contention").point),cell.inference[m]==null?"—":fmt(cell.inference[m]*1000)])));
  put("dist",table(["Method","Estimate","Interval","Day mean","Median","Day SD","Block SD","Missing rows","Missing draws","Worst return day"],visible.map(m=>{
    const z=stats[m].metrics?.[k];return z?[label(m),fmt(z.ci.point,4),range(z.ci),fmt(z.mean,4),
     fmt(z.median,4),fmt(z.sd,4),fmt(z.block_sd,4),z.missing_rows,z.ci.missing??"—",
     stats[m].worst[1]]:[label(m),...Array(9).fill("—")];
  })));
  put("transfer",table(["Chargers · "+a,"0.5×","Nominal","3×","Nominal contention","Low demand return","High demand return"],[1,2,3,6].map(i=>{
    const nominal=D.cells[i+"-nominal"].stats[a];return [i+(nominal.complete?"":" *"),
      ...["low","nominal","high"].map(l=>units(D.cells[i+"-"+l].stats[a].metrics?.[k].ci.point,k)),
      pct(nominal.metrics?.contention.mean),fmt(nominal.strata?.low.reward),fmt(nominal.strata?.high.reward)];
  }))+'<p class="muted">Low and high demand returns split nominal days below and at or above median offered kWh per charger.</p>');
  const h=cell.hindsight;
  put("day","First "+load+" day "+h.seed+" · block 1 · "+a+" in green and "+b+" in orange. Each point is one quarter hour.");
  if(cell.profiles[a]&&cell.profiles[b]){
    graph("profile",[a,b].map((m,i)=>[m,cell.profiles[m].map((p,t)=>[t/4,p[0],m+" · tariff "+p[1]+" · shortage "+fmt(p[2])]),colors[i],true]),"Hour","Interval-average kW");
  }else put("profile","Block 1 did not complete for this comparison.");
  put("bound","Discrete search · "+h.status+". Penalized cost lower bound "+fmt(h.lower)+
    " CU, proven minimum "+fmt(h.cost)+" CU. Delivery upper bound "+fmt(h.upper)+
    " kWh, proven maximum "+fmt(h.delivery)+" kWh. A dash indicates an unresolved objective. A feasible schedule attaining the certified bound also proves optimality.");
}
put("chosen","Locked after finalist validation · "+D.selected.join(" and ")+
 ". C00 remains the reference. Scores are final return per charger over complete panels passing the stability and service checks. SD is across training blocks.");
options("stage",["Screen","Finalist","Confirmation"]);
options("algorithm",{dqn:"DQN",double_dqn:"Double DQN"});
options("measure",{reward:"Return CU",bill:"Bill CU",td:"Mean absolute TD",loss:"Loss"});
function search(){
  const stage=$("stage").selectedIndex,algo=v("algorithm"),
        rows=[...D.fits,...D.failures].filter(f=>f.stage==stage&&(f.agent||f.algorithm)==algo);
  options("candidate",[...new Set(rows.map(f=>f.code))].sort());
  options("trainSize",[...new Set(rows.map(f=>f.n))]);
  options("rep",[...new Set(rows.map(f=>f.j+1))]);
  const f=rows.find(f=>f.code==v("candidate")&&f.n==v("trainSize")&&f.j+1==v("rep"));
  put("recipe",f.code+" · "+recipes[+f.code.slice(1)]+"<br><small>Changes relative to C00 · "+recipes[0]+"</small>");
  let ranks=stage==2?[]:D.ledger[stage][algo].map(r=>[r.code,fmt(r.score),fmt(r.sd),pct(r.pooled),r.eligible?"Yes":"No",recipes[+r.code.slice(1)]]);
  if(stage==1)for(const code of new Set(rows.filter(r=>r.cause).map(r=>r.code)))ranks.push([code,"—","—","—","Disqualified",recipes[+code.slice(1)]]);
  put("ranks",stage==2?"Locked confirmation. No ranking or tuning.":table(["Candidate","Score","Block SD","Pooled fulfillment","Eligible","Setting"],ranks));
  if(f.cause){
    put("learning","Fit failed on day "+f.days+". See the stability record.");
    put("validation","No full-budget estimate.");
    put("diagnostics","This attempt remains in the denominator.");
    return;
  }
  const measure=v("measure"),end=f.points.at(-1).day;
  graph("learning",[[f.code,f.points.map(p=>[p.day,p[measure],f.code]),colors[0],true]],"Training day",measure);
  graph("validation",[[f.code,[[end/2,f.frozen.half[R],"Half"],[end,f.frozen.nominal[R],"Final"]],colors[1],true]],"Training day","CU/day");
  put("diagnostics",table(["Updates","Target copies","Peak |Q|","Peak |TD|","Peak gradient norm","Fit s","Process peak MiB"],[[f.updates,f.copies,fmt(f.peak.max_abs_q),fmt(f.peak.max_abs_td),fmt(f.peak.gradient_norm),fmt(f.seconds),fmt(f.rss/1048576,1)]]));
}
put("failures",table(["Assignment · zero-based block","Day","Trigger","Peak |Q|","Peak |TD|","Peak norm"],D.failures.map(f=>{
 const p=f.cause.peaks;return [f.job,f.days,Object.keys(f.cause.triggers||{}).join(", ")||f.cause.category,fmt(p?.max_abs_q),fmt(p?.max_abs_td),fmt(p?.gradient_norm)];
})));
graph("growth",["q","masked"].map((k,i)=>[k,D.forensic.map(p=>[p.day,p[k],k]),colors[i],true]),"Day","Maximum Q · CU");
graph("norms",[["norm",D.forensic.map(p=>[p.day,p.norm,"Norm"]),colors[0],true]],"Day","Parameter norm");
put("runtime",table(["Points","Completed","Failed","Train s / success","Total s / success","Peak MiB"],[1,2,3,6].map(n=>{
 const fs=D.fits.filter(x=>x.stage==2&&x.n==n), bad=D.failures.filter(x=>x.stage==2&&x.n==n);
 const avg=k=>fs.length?fmt(fs.reduce((a,x)=>a+x[k],0)/fs.length):"—";
 return [n,fs.length,bad.length,avg("train"),avg("seconds"),fs.length?fmt(Math.max(...fs.map(x=>x.rss))/1048576,1):"—"];
})));
document.querySelectorAll("select").forEach(s=>s.addEventListener("change",s.closest("#search")?search:compare));
put("audit","Analysis SHA-256 · <code>__HASH__</code>");compare();search();
