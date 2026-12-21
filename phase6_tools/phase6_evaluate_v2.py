"""Phase 6 evaluator. Default CLI only dry-runs on nonreserved development days.

The final mode is intentionally gated by an externally approved lock digest.
No training, model selection or historical evidence writes.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import platform
import sys
from dataclasses import asdict, replace
from pathlib import Path
from random import Random
from statistics import fmean
from time import monotonic

PROJECT = Path.cwd()
ROOT = PROJECT / "results/demonstrations/deep_amended"
CANDIDATE = PROJECT / "phase6_lock_candidate.json"
SOURCE = Path(__file__).resolve()
SIZES = (2, 3, 6)
ALGOS = ("dqn", "double_dqn")
BASELINES = ("Immediate", "FCFS", "EDF", "LST", "Price-Aware")
DEV_IDS = (108, 109)
EXPECTED = 15_360
STORAGE_LIMIT = 250_000_000
BOOT = 10_000
BOOT_SEED = 61002
ANCHORS = {
    "selection": "323a8a6744e8d92b6e8059fd2b01cd8812bbfe5c72dc437f7f6cde3459cb3b0a",
    "confirmation": "58fcd2fd3d2ee82b2c03a7e2f48fe466296fbf6150d1b7c8eb4431a2c0d05587",
    "outcomes": "faa8b9c5b7fad7759693d8e5ef2188cb5f5cb898dd89d8f2f673692bac3f49ce",
}
METRICS = ("return_CU", "bill_CU", "unserved_kWh", "missed_sessions")


def require(ok, why):
    if not ok:
        raise ValueError(why)


def canonical(x):
    return json.dumps(x, sort_keys=True, separators=(",", ":"), allow_nan=False)


def digest(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def load(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_new(path, obj):
    with Path(path).open("x", encoding="utf-8", newline="\n") as f:
        f.write(canonical(obj) + "\n")
        f.flush()
        os.fsync(f.fileno())


def initialize():
    global torch, NetworkSpec, FrozenPolicy, features_tensor, StationFeatureEncoder
    global vehicle_limits, SimulationConfig, ArrivalModel, ChargingStationEnv
    global generate_prices, run_episode, episode_record, reconcile, BASE, RandomPolicy
    global phase5_seeds, historical_panel, partitions
    require(ROOT.is_dir() and (PROJECT/"src/ev_charging").is_dir(),
            "Run from the project root, using the tested Linux/WSL environment.")
    sys.path[:0] = [str(PROJECT/"src"), str(PROJECT)]
    from ev_charging.agents.dqn import torch, features_tensor
    from ev_charging.agents.network import NetworkSpec
    from ev_charging.agents.features import StationFeatureEncoder, vehicle_limits
    from ev_charging.config import SimulationConfig
    from ev_charging.deep_episode import reconcile
    from ev_charging.environment.arrivals import ArrivalModel
    from ev_charging.environment.station import ChargingStationEnv
    from ev_charging.environment.tariffs import generate_prices
    from ev_charging.evaluation.deep_frozen import FrozenPolicy
    from ev_charging.evaluation.frozen import episode_record
    from ev_charging.recording import run_episode
    from ev_charging.policies import RandomPolicy
    from ev_charging.provenance import phase5_seeds
    from experiments.balanced_scoring import BASE, panel as historical_panel
    from experiments.tabular_design import partitions
    require(torch is not None, "PyTorch missing; use the earlier working ev-venv.")
    require(platform.system() == "Linux", "Use the Linux/WSL ev-venv for consistent evaluation.")
    require(tuple(BASE) == BASELINES, "Unexpected baseline catalogue")
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(61000)


def environment():
    return dict(python=platform.python_version(), torch=str(torch.__version__),
                system=platform.system(), machine=platform.machine(),
                threads=torch.get_num_threads(),
                interop_threads=torch.get_num_interop_threads(),
                deterministic=torch.are_deterministic_algorithms_enabled())


def sealed(name, expected=None):
    path = ROOT/(name+".json")
    h = digest(path)
    require(h == (ROOT/(name+".sha256")).read_text().strip(),
            "Broken manifest seal: "+name)
    require(expected is None or h == expected, "Historical digest drift: "+name)
    return load(path), h


def registry():
    selected, _ = sealed("selection", ANCHORS["selection"])
    conf, ch = sealed("confirmation", ANCHORS["confirmation"])
    outcomes, _ = sealed("outcomes", ANCHORS["outcomes"])
    require(selected["selected"] == {a:"C01" for a in ALGOS}, "Selection drift")
    require(conf["parent"] == ANCHORS["selection"] and outcomes["parent"] == ch,
            "Manifest parent drift")
    jobs = {r["name"]:r for r in conf["jobs"]}
    models = []
    for n in SIZES:
        for a in ALGOS:
            for j in range(5):
                name = f"confirm-{a}-C01-{n}-{j}"
                r, h = sealed(name, outcomes["fits"][name])
                require(not r["failure"] and name not in outcomes["failed"]
                        and r["stage"] == ch and r["days"] == 768
                        and r["job"] == jobs[name], "Missing eligible model: "+name)
                path = ROOT/name/"nominal.json"
                require(digest(path) == r["files"]["nominal.json"], "Checkpoint drift: "+name)
                models.append(dict(name=name, size=n, algorithm=a, block=j,
                                   config=r["job"]["config"],
                                   evaluation_seed=r["seeds"]["evaluation"],
                                   manifest=h, sha256=r["files"]["nominal.json"]))
    require(len(models)==30,"Incomplete shared-grid panel")
    return models


def seed_metadata():
    # Metadata only: never construct a station for these IDs here.
    split = partitions()
    require(len(split.test) == 256 and len(set(split.test)) == 256
            and len(split.training) == 25000 and len(split.validation) == 144,
            "Unexpected original partition")
    expected = json.loads(canonical(asdict(split)))
    matches = []
    for name in ("tabular_step46","tabular_step47","tabular_step47_verified"):
        p = PROJECT/"results/demonstrations"/name/"partitions.json"
        if not p.exists():
            continue
        m = p.parent/"manifest.json"
        require(load(p) == expected, "Stored partition drift: "+name)
        require(m.is_file() and load(m)["split_hash"] == digest(p),
                "Missing or mismatched partition anchor: "+name)
        matches.append({"path":str(p.relative_to(PROJECT)),"sha256":digest(p),
                        "manifest_sha256":digest(m)})
    require(matches,"No archived partitions.json with matching manifest found")
    require(not set(split.test).intersection(range(10000)) and
            not set(split.test).intersection(range(60000,80000)),
            "Overlap with development or Phase 5")
    return split.test, {
        "count":256,"ordered_ids_sha256":hashlib.sha256(canonical(split.test).encode()).hexdigest(),
        "verified_archives":matches}


def source_hashes():
    files = sorted(p for top in ("src","experiments") for p in
                   (PROJECT/top).rglob("*.py") if p.is_file())
    require(files, "No project sources found")
    files += [PROJECT/"pyproject.toml", PROJECT/"requirements-torch-linux-x86_64.txt"]
    require(all(p.is_file() for p in files), "Missing project or Linux environment file")
    return {str(p.relative_to(PROJECT)):digest(p) for p in files}


def frozen(entry):
    n = entry["size"]
    c = entry["config"]
    require(c["chargers"]==n and c["learning_rate"]==0.0003, "Wrong C01 setting")
    spec = NetworkSpec(8+10*n,3**n,tuple(c["hidden"]),c["activation"],
                       seed=phase5_seeds(c["master"],c["run"])["initialization"])
    file=ROOT/entry["name"]/"nominal.json"
    text=file.read_text(encoding="utf-8")
    return FrozenPolicy(spec,text,entry["sha256"],entry["evaluation_seed"])


class Access:
    """Reject every nonassigned seed before generating simulator inputs."""
    def __init__(self, role, ids, approved=False):
        require(role in ("development","final") and ids, "Invalid phase")
        if role=="development":
            require(all(type(s) is int and 0<=s<10000 for s in ids),
                    "Development guard: reserved or nondevelopment ID")
        else:
            require(approved and len(ids)==256 and len(set(ids))==256,
                    "Final access not authorized")
        self.role=role
        self.ids=frozenset(ids)

    def check(self, seed):
        require(type(seed) is int and seed in self.ids, "Seed outside approved partition")


def day(n, seed, model, stream, access):
    access.check(seed)
    cfg=replace(SimulationConfig.for_station(n), random_seed=seed)
    offers=ArrivalModel(demand_multiplier=1.0).generate(cfg)
    prices=generate_prices(cfg)
    identity=canonical([asdict(cfg),[asdict(v) for v in offers],prices])
    env=ChargingStationEnv(cfg,offers,prices)
    # Keep original validation stream convention for development parity;
    # final namespace is distinct and locked.
    role="validation" if access.role=="development" else "phase6-final"
    rng=Random(f"ev-eval-v1/{stream}/{role}/{seed}")
    ties=near=0
    selection=0.0
    if isinstance(model,str):
        obj=RandomPolicy(rng.getrandbits(64)) if model=="Random" else BASE[model]()
        obj.reset()
    else:
        encoder=StationFeatureEncoder(env.public_info)

    def choose(obs,info):
        nonlocal ties,near,selection
        start=monotonic()
        if isinstance(model,str):
            action=obj.select_action(obs,info)
        else:
            require(info==encoder.public_info,"Public station drift")
            result=model.select(features_tensor(encoder.encode(obs)),
                                torch.tensor(obs.action_mask),rng)
            action=result.action
            ties+=len(result.maximizers)>1
            near+=bool(result.near_ties)
        require(obs.action_mask[action],"Infeasible action")
        selection+=monotonic()-start
        return action

    with torch.no_grad():
        trace=run_episode(env,choose)
    record=episode_record(trace,0,0,{})
    contention=opportunities=0
    for row in trace.intervals:
        reconcile(row.info,row.reward,cfg)
        caps=vehicle_limits(row.before,env.public_info)
        kw=sum(max(p for p in cfg.power_levels_kw if p<=cap) for cap in caps)
        contention+=kw>cfg.grid_capacity_kw
        opportunities+=len(row.before.feasible_actions)>1
    active=sum(i!=0 for i in record.actions)
    metrics=dict(**record.metrics,seed=seed, actions=list(record.actions),
                 inputs=hashlib.sha256(identity.encode()).hexdigest(),
                 ties=ties,near=near,contention=contention/96,
                 opportunities=opportunities,active=active,
                 utilization=active/opportunities if opportunities else None,
                 grid_use=record.metrics["grid_energy_kwh"]/(24*cfg.grid_capacity_kw))
    require(metrics["capacity_violations"]==0,"Capacity violation")
    if seed==70300: # Only historical parity contract; never used by Phase 6.
        metrics["profile"]=[[r.info.average_kw,r.info.price_per_kwh,
                             r.info.departure_shortage_kwh] for r in trace.intervals]
    return metrics,selection


def panels(entries):
    for n in SIZES:
        for entry in entries:
            if entry["size"]==n:
                pol=frozen(entry)
                yield n,entry["algorithm"],entry["block"],pol,pol.evaluation_seed
        for b in BASELINES:
            yield n,b,0,b,phase5_seeds(5708,200)["evaluation"]
        for j in range(5):
            yield n,"Random",j,"Random",phase5_seeds(5708,200+j)["evaluation"]


def unchanged(model, pol):
    if isinstance(pol,FrozenPolicy):
        require(model.to_json()==pol.text and
                all(not x.requires_grad and x.grad is None for x in model.parameters()),
                "Frozen checkpoint was changed")


def point_values(r,n):
    return [r["cumulative_reward"]/n,r["electricity_cost"]/n,
            r["all_offer_unmet_kwh"]/n,(r["offered"]-r["completed"])/n]


def collect_diffs(data, a,b, ids):
    # Shared block IDs deliberately paired across methods AND sizes.
    require(all((n,m,j,s) in data for n in SIZES for m in (a,b)
                for j in (range(5) if m in ALGOS or m=="Random" else (0,))
                for s in ids),"Incomplete paired contrast")
    result=[]
    for j in range(5):
        block=[]
        for s in ids:
            row=[0.0]*4
            for n in SIZES:
                ka=j if a in ALGOS or a=="Random" else 0
                kb=j if b in ALGOS or b=="Random" else 0
                u=point_values(data[n,a,ka,s],n)
                v=point_values(data[n,b,kb,s],n)
                for k in range(4):
                    row[k]+=(u[k]-v[k])/len(SIZES)
            block.append(row)
        result.append(block)
    return result


def paired_interval(diffs, draws=BOOT):
    count=len(diffs[0])
    require(len(diffs)==5 and count and all(len(x)==count for x in diffs),
            "Invalid block/day array")
    x=torch.tensor(diffs,dtype=torch.float64)
    require(x.isfinite().all().item(),"Nonfinite paired metric")
    original=x.mean(dim=(0,1))
    rng=Random(BOOT_SEED)
    outputs=[]
    for start in range(0,draws,250):
        bb=[]; dd=[]
        for _ in range(min(250,draws-start)):
            b=[0]*5; d=[0]*count
            for _ in range(5): b[rng.randrange(5)]+=1
            for _ in range(count): d[rng.randrange(count)]+=1
            bb.append(b); dd.append(d)
        B=torch.tensor(bb,dtype=torch.float64)/5
        D=torch.tensor(dd,dtype=torch.float64)/count
        outputs.append(torch.einsum("bi,bj,ijk->bk",B,D,x))
    q=torch.cat(outputs).sort(dim=0).values
    rank=lambda p: min(draws-1,max(0,math.ceil(p*draws)-1))
    return {k:dict(point=original[i].item(),low=q[rank(.025),i].item(),
                   high=q[rank(.975),i].item(),
                   simultaneous_upper=q[rank(1-.05/3),i].item())
            for i,k in enumerate(METRICS)}


def lock_state(entries, meta):
    return dict(phase="6",status="candidate_requires_explicit_owner_approval",
                sizes=list(SIZES),nominal_only=True,
                primary="double_dqn minus LST, mean CU per charger-day",
                secondary=["dqn minus LST","double_dqn minus dqn",
                           "other baselines descriptive"],
                models=entries,seed_manifest=meta,environment=environment(),
                evaluator_sha256=digest(SOURCE),sources=source_hashes(),
                phase5_anchors=ANCHORS,expected_policy_days=EXPECTED,
                service=dict(max_extra_unserved_kWh=0,max_extra_missed_sessions=0,
                             claim="simultaneous one-sided 95% upper bounds <= 0 for both service losses and < 0 for bill"),
                bootstrap=dict(draws=BOOT,seed=BOOT_SEED,shared_day_and_block_indices=True),
                storage_bytes=STORAGE_LIMIT)


def dry_run(entries, ids, meta):
    require(not CANDIDATE.exists(),"Candidate already exists; preserve it and review its status before another run")
    access=Access("development",DEV_IDS)
    try:
        access.check(ids[0])
    except ValueError:
        pass
    else:
        raise AssertionError("Development guard failed")
    try:
        Access("final",ids)
    except ValueError:
        pass
    else:
        raise AssertionError("Approval guard failed")
    fake=[[[1.,2.,3.,4.] for _ in range(3)] for _ in range(5)]
    for i,key in enumerate(METRICS,1):
        stat=paired_interval(fake,250)[key]
        require(all(math.isclose(v,i,abs_tol=1e-12) for v in stat.values()),
                "Bootstrap constant-array check failed")
    seen={}; rows=0
    started=monotonic()
    # 60 policies x 2 development days. Compare each to the original evaluator.
    for n,a,j,pol,stream in panels(entries):
        model=pol.restore() if isinstance(pol,FrozenPolicy) else pol
        expected,_=historical_panel(n,DEV_IDS,"nominal",pol,j,lambda:None,development=True)
        for i,s in enumerate(DEV_IDS):
            actual,_=day(n,s,model,stream,access)
            require(actual==expected[i],f"Development parity mismatch: {n}/{a}/{j}/{s}")
            key=n,s
            require(seen.setdefault(key,actual["inputs"])==actual["inputs"],"Unpaired input")
            rows+=1
        unchanged(model,pol)
    require(rows==120,"Dry-run day count drift")
    elapsed=monotonic()-started
    estimate=elapsed*EXPECTED/(rows*2) # dual replay per dry-run row
    candidate=lock_state(entries,meta)
    candidate.update(dry_run={"rows":rows,"parity":"exact","seconds":elapsed,
                              "development_guard":True,"approval_guard":True,
                              "bootstrap_fixture":True},
                     estimated_final_seconds=estimate,
                     max_elapsed_seconds=max(1800,math.ceil(5*estimate)))
    write_new(CANDIDATE,candidate)
    print("DRY RUN OK:",rows,"development policy-days")
    print("Reserved IDs:",meta["count"],"(metadata only; no reserved day constructed)")
    print("Evaluation estimate (seconds):",round(estimate))
    print("Candidate lock SHA-256:",digest(CANDIDATE))
    print("Created:",CANDIDATE.name)
    print("STOP - waiting for explicit approval. No final evaluation performed.")


def final_run(entries,ids,meta,approved_hash):
    require(approved_hash==digest(CANDIDATE),"Approval hash mismatch")
    lock=load(CANDIDATE)
    for k,v in lock_state(entries,meta).items():
        require(lock.get(k)==v,"Locked evidence changed: "+k)
    require(lock["dry_run"]["rows"]==120 and lock["dry_run"]["parity"]=="exact",
            "Missing completed dry-run")
    art=PROJECT/"results/demonstrations/phase6_final"
    require(not art.exists(),"Final run folder already exists; no automatic repeat")
    access=Access("final",ids,approved=True)
    art.mkdir()
    write_new(art/"lock.json",lock)
    write_new(art/"execution_start.json",{"approved_lock_sha256":approved_hash})
    started=monotonic(); seen={}; data={}; rows=0
    log=art/"episodes.jsonl"
    try:
        with log.open("x",encoding="utf-8",newline="\n") as out:
            for n,a,j,pol,stream in panels(entries):
                model=pol.restore() if isinstance(pol,FrozenPolicy) else pol
                for s in ids:
                    require(monotonic()-started<lock["max_elapsed_seconds"],"Locked time limit")
                    require(out.tell()<STORAGE_LIMIT-1_000_000,"Locked storage limit")
                    record,duration=day(n,s,model,stream,access)
                    require(seen.setdefault((n,s),record["inputs"])==record["inputs"],
                            "Unmatched final input")
                    key=(n,a,j,s)
                    require(key not in data,"Duplicate final record")
                    data[key]=record
                    out.write(canonical(dict(size=n,method=a,block=j,
                                             selection_seconds=duration,**record))+"\n")
                    out.flush()
                    rows+=1
                unchanged(model,pol)
                os.fsync(out.fileno())
                print(f"FINAL {n} / {a} / block {j}: {rows}/{EXPECTED}",flush=True)
        require(rows==EXPECTED,"Incomplete final evaluation")
        primary=paired_interval(collect_diffs(data,"double_dqn","LST",ids))
        secondary={a+" minus "+b:paired_interval(collect_diffs(data,a,b,ids))
                   for a,b in [("dqn","LST"),("double_dqn","dqn")]}
        claims=all(primary[k]["simultaneous_upper"]<=0 for k in ("unserved_kWh","missed_sessions")) and primary["bill_CU"]["simultaneous_upper"]<0
        summary={}
        for n in SIZES:
            for a in (*ALGOS,*BASELINES,"Random"):
                records=[v for (size,method,j,s),v in data.items() if size==n and method==a]
                denom=sum(r["offered_requested_kwh"] for r in records)
                offered=sum(r["offered"] for r in records)
                admitted=sum(r["admitted"] for r in records)
                admitted_kwh=sum(r["admitted_requested_kwh"] for r in records)
                gain=sum(r["battery_gain_kwh"] for r in records)
                complete=sum(r["completed"] for r in records)
                summary[f"{n}/{a}"]=dict(
                    count=len(records),
                    mean={k:fmean(point_values(r,n)[i] for r in records)
                          for i,k in enumerate(METRICS)},
                    offered=offered,admitted=admitted,completed=complete,
                    rejection=sum(r["rejected"] for r in records),
                    all_offer_fulfillment=gain/denom if denom else None,
                    admitted_fulfillment=gain/admitted_kwh if admitted_kwh else None,
                    all_offer_completion=complete/offered if offered else None,
                    admitted_completion=complete/admitted if admitted else None)
        write_new(art/"analysis.json",dict(primary=primary,secondary=secondary,
                   saving_without_service_loss=claims,summary=summary,
                   primary_direction="Double DQN C01 minus LST; per charger-day",
                   other_baselines="descriptive",rows=rows,log_sha256=digest(log)))
        write_new(art/"complete.json",{"rows":rows,"elapsed_seconds":monotonic()-started,
                  "analysis_sha256":digest(art/"analysis.json"),"log_sha256":digest(log)})
        print("FINAL EVALUATION COMPLETE; independent report verification still required.")
    except BaseException as exc:
        write_new(art/"failure.json",dict(rows=rows,error=type(exc).__name__,
                                         detail=str(exc),elapsed_seconds=monotonic()-started))
        raise


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--approved-final-lock",default=None,
                   help="Only after explicit owner approval of candidate SHA-256")
    args=p.parse_args()
    initialize()
    entries=registry()
    ids,meta=seed_metadata()
    if args.approved_final_lock is None:
        dry_run(entries,ids,meta)
    else:
        final_run(entries,ids,meta,args.approved_final_lock)


if __name__=="__main__":
    try:
        main()
    except Exception as exc:
        print("PHASE 6 STOP:",type(exc).__name__,str(exc),flush=True)
        raise SystemExit(1)
