"""Independent audit of a completed Phase 6 archive (or extracted results folder).

No simulation or training. Checks frozen lock, exact paired row design,
accounting and independently recomputes the saved summary and bootstrap.
Requires standard library and either NumPy or the existing CPU PyTorch.
Usage: python -P phase6_independent_audit.py path/to/phase6_final.zip
"""
from __future__ import annotations

import hashlib
import json
import math
import sys
import zipfile
from collections import defaultdict
from pathlib import Path
from random import Random
from statistics import fmean

APPROVED = "8306a5a7bbe2e9378ff540f3cd2dce9529218fb692128d52e8bbe2f84e220884"
SIZES=(2,3,6)
METHODS=("dqn","double_dqn","Immediate","FCFS","EDF","LST","Price-Aware","Random")
REPEATED={"dqn","double_dqn","Random"}
METRICS=("return_CU","bill_CU","unserved_kWh","missed_sessions")
DRAWS=10_000


def sha(b):
    return hashlib.sha256(b).hexdigest()


def require(ok,why):
    if not ok:
        raise AssertionError(why)


def close(a,b):
    if a is None or b is None:
        return a is None and b is None
    return math.isclose(a,b,rel_tol=1e-10,abs_tol=1e-9)


def json_bytes(x):
    return json.dumps(x,sort_keys=True,separators=(",",":"),allow_nan=False).encode()


def compare(a,b,path=""):
    if isinstance(a,dict):
        require(isinstance(b,dict) and set(a)==set(b),f"Keys differ: {path}")
        for k in a:compare(a[k],b[k],path+"/"+str(k))
    elif isinstance(a,(int,float)) and not isinstance(a,bool):
        require(close(a,b),f"Numeric mismatch at {path}: {a} != {b}")
    else:
        require(a==b,f"Mismatch at {path}")


def read_files(path):
    if path.is_dir():
        return {name:(path/name).read_bytes() for name in
                ("lock.json","execution_start.json","episodes.jsonl","analysis.json","complete.json")}
    with zipfile.ZipFile(path) as z:
        require(z.testzip() is None,"ZIP CRC error")
        names=[n for n in z.namelist() if not n.endswith("/")]
        require(len(names)==5,"Unexpected final archive contents")
        files={Path(n).name:z.read(n) for n in names}
        require(set(files)=={"lock.json","execution_start.json","episodes.jsonl","analysis.json","complete.json"},"Unexpected archive files")
        return files


def metric_values(r,n):
    # Compute unserved energy independently from offered energy and battery gain.
    return (r["cumulative_reward"]/n,r["electricity_cost"]/n,
            (r["offered_requested_kwh"]-r["battery_gain_kwh"])/n,
            (r["offered"]-r["completed"])/n)


def point_summary(rows,n):
    count=len(rows)
    total=lambda k:sum(r[k] for r in rows)
    offer=total("offered"); admit=total("admitted")
    gain=total("battery_gain_kwh"); completed=total("completed")
    denominator=total("offered_requested_kwh")
    admitted_energy=total("admitted_requested_kwh")
    return dict(count=count,mean={k:fmean(metric_values(r,n)[i] for r in rows)
                                  for i,k in enumerate(METRICS)},
                offered=offer,admitted=admit,completed=completed,
                rejection=total("rejected"),
                all_offer_fulfillment=gain/denominator if denominator else None,
                admitted_fulfillment=gain/admitted_energy if admitted_energy else None,
                all_offer_completion=completed/offer if offer else None,
                admitted_completion=completed/admit if admit else None)


def contrasts(panel, ids):
    # Independent array shape (block, day, metric); same common ID across sizes.
    differences={}
    for a,b in [("double_dqn","LST"),("dqn","LST"),("double_dqn","dqn")]:
        differences[a+" minus "+b]=[
            [[fmean(metric_values(panel[n,a,j,s],n)[k] -
                     metric_values(panel[n,b,j if b in REPEATED else 0,s],n)[k]
                     for n in SIZES) for k in range(4)] for s in ids] for j in range(5)]
    return differences


def bootstrap_all(contrasts, count):
    rng=Random(61002)
    block_counts=[]; day_counts=[]
    for _ in range(DRAWS):
        bc=[0]*5; dc=[0]*count
        for _ in range(5):bc[rng.randrange(5)]+=1
        for _ in range(count):dc[rng.randrange(count)]+=1
        block_counts.append(bc);day_counts.append(dc)
    try:
        import numpy as np
        B=np.array(block_counts,dtype=np.float64)/5
        D=np.array(day_counts,dtype=np.float64)/count
        sorted_draws={}
        for name,values in contrasts.items():
            # Equivalent crossed weighting, independent contraction order.
            X=np.asarray(values,dtype=np.float64)
            left=(B @ X.reshape(5,count*4)).reshape(DRAWS,count,4)
            sorted_draws[name]=np.sort((left*D[:,:,None]).sum(axis=1),axis=0)
        backend="NumPy independent contraction"
    except ModuleNotFoundError:
        import torch
        torch.set_num_threads(1)
        B=torch.tensor(block_counts,dtype=torch.float64)/5
        D=torch.tensor(day_counts,dtype=torch.float64)/count
        sorted_draws={}
        for name,values in contrasts.items():
            X=torch.tensor(values,dtype=torch.float64)
            left=(B @ X.reshape(5,count*4)).reshape(DRAWS,count,4)
            sorted_draws[name]=(left*D[:,:,None]).sum(dim=1).sort(dim=0).values
        backend="PyTorch independent contraction"
    rank=lambda p:math.ceil(p*DRAWS)-1
    stats={}
    for name,values in contrasts.items():
        draws=sorted_draws[name]
        stats[name]={key:dict(point=fmean(r[k] for block in values for r in block),
                             low=float(draws[rank(.025),k]),
                             high=float(draws[rank(.975),k]),
                             simultaneous_upper=float(draws[rank(1-.05/3),k]))
                     for k,key in enumerate(METRICS)}
    return stats,backend


def audit(path):
    files=read_files(path)
    lock=json.loads(files["lock.json"])
    start=json.loads(files["execution_start.json"])
    complete=json.loads(files["complete.json"])
    saved=json.loads(files["analysis.json"])
    require(sha(files["lock.json"])==APPROVED==start["approved_lock_sha256"],"Approved lock mismatch")
    require(complete["analysis_sha256"]==sha(files["analysis.json"]),"Analysis hash mismatch")
    require(complete["log_sha256"]==saved["log_sha256"]==sha(files["episodes.jsonl"]),"Ledger hash mismatch")
    require(0<complete["elapsed_seconds"]<=lock["max_elapsed_seconds"] and
            len(files["episodes.jsonl"])<lock["storage_bytes"],"Resource limit violation")
    require(lock["sizes"]==list(SIZES) and lock["nominal_only"] and
            lock["expected_policy_days"]==15360 and
            lock["service"]["max_extra_unserved_kWh"]==lock["service"]["max_extra_missed_sessions"]==0,
            "Locked design drift")
    ids=list(range(10000,35400));Random(46017).shuffle(ids);ids=ids[25144:]
    require(len(ids)==256 and sha(json_bytes(ids))==lock["seed_manifest"]["ordered_ids_sha256"],
            "Reserved metadata mismatch")
    require({(m["size"],m["algorithm"],m["block"]) for m in lock["models"]}==
            {(n,a,j) for n in SIZES for a in ("dqn","double_dqn") for j in range(5)}
            and len(lock["models"])==30, "Missing frozen policy")
    rows=[]; panel={}; groups=defaultdict(list); inputs={}
    for line in files["episodes.jsonl"].splitlines():
        r=json.loads(line);rows.append(r)
        n,a,j,s=[r[k] for k in ("size","method","block","seed")]
        key=(n,a,j,s)
        require(n in SIZES and a in METHODS and j in (range(5) if a in REPEATED else (0,))
                and s in ids and key not in panel,"Unexpected/duplicate row")
        panel[key]=r;groups[n,a].append(r)
        require(inputs.setdefault((n,s),r["inputs"])==r["inputs"],"Exogenous input mismatch")
        require(len(r["actions"])==r["transitions"]==96 and all(type(v)==int and 0<=v<3**n for v in r["actions"]),"Invalid action/day")
        require(r["capacity_violations"]==0 and close(r["max_excess_kw"],0),"Capacity violation")
        require(close(r["cumulative_reward"],-r["electricity_cost"]-5*r["unmet_kwh"])
                and close(r["discounted_return"],r["cumulative_reward"]),"Reward identity")
        require(close(r["grid_energy_kwh"],r["battery_gain_kwh"]+r["loss_kwh"])
                and close(r["admitted_requested_kwh"],r["battery_gain_kwh"]+r["unmet_kwh"])
                and close(r["offered_requested_kwh"],r["admitted_requested_kwh"]+r["rejected_requested_kwh"])
                and close(r["all_offer_unmet_kwh"],r["unmet_kwh"]+r["rejected_requested_kwh"]),"Energy accounting")
        require(r["offered"]==r["admitted"]+r["rejected"] and
                r["admitted"]==r["departed"] and r["departed"]==r["completed"]+r["incomplete"],
                "Session accounting")
        require(all(v is None or not isinstance(v,float) or math.isfinite(v)
                    for v in r.values()),"Nonfinite numeric result")
    planned={(n,a,j,s) for n in SIZES for a in METHODS
             for j in (range(5) if a in REPEATED else (0,)) for s in ids}
    require(set(panel)==planned and len(rows)==complete["rows"]==saved["rows"]==15360,
            "Incomplete final ledger")
    for n in SIZES:
        for a in METHODS:
            for j in (range(5) if a in REPEATED else (0,)):
                require([r["seed"] for r in groups[n,a] if r["block"]==j]==ids,
                        "Scenario order drift")
    summary={f"{n}/{a}":point_summary(rs,n) for (n,a),rs in groups.items()}
    compare(summary,saved["summary"],"summary")
    diff=contrasts(panel,ids)
    stats,backend=bootstrap_all(diff,len(ids))
    primary=stats["double_dqn minus LST"]
    compare(primary,saved["primary"],"primary")
    compare({k:v for k,v in stats.items() if k!="double_dqn minus LST"},saved["secondary"],"secondary")
    saving=(primary["bill_CU"]["simultaneous_upper"]<0 and
            all(primary[k]["simultaneous_upper"]<=0 for k in ("unserved_kWh","missed_sessions")))
    require(saving==saved["saving_without_service_loss"],"Service gate mismatch")
    out=dict(status="PASS",policy_days=len(rows),unique_scenario_ids=len(ids),
             matched_size_days=len(inputs),frozen_models=len(lock["models"]),
             capacity_violations=sum(r["capacity_violations"] for r in rows),
             checked_action_ids=sum(len(r["actions"]) for r in rows),
             elapsed_seconds=complete["elapsed_seconds"],bootstrap_replicates=DRAWS,
             bootstrap_backend=backend,approved_lock_sha256=APPROVED,
             ledger_sha256=sha(files["episodes.jsonl"]),analysis_sha256=sha(files["analysis.json"]),
             evaluator_sha256=lock["evaluator_sha256"],
             summary_recomputed=True,primary_and_secondary_intervals_recomputed=True,
             saving_without_service_loss=saving,
             limitation="Audit verifies recorded daily aggregates and action ID ranges, not independent interval-by-interval replay or current source files.")
    return out,summary,stats,rows,diff,ids,lock


if __name__=="__main__":
    path=Path(sys.argv[1]) if len(sys.argv)>1 else Path("results/demonstrations/phase6_final")
    result,*_=audit(path)
    print(json.dumps(result,indent=2))
