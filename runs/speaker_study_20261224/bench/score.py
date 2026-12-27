"""One-to-one matching of changes in routed voices against independent listening notes."""
import hashlib
import json
from functools import lru_cache
from pathlib import Path
import numpy as np
from nir.runmeta import run_meta


def changes(windows, first_only=False):
    previous = None
    events = []
    for w in windows:
        spans = w["spans"][:1] if first_only else w["spans"]
        for i, span in enumerate(spans):
            assert span["start_s"] is not None
            if previous is not None and previous != span["voice"]:
                events.append(dict(t=round(4*(w["seq"]-1)+span["start_s"],4),
                                   seq=w["seq"],within=bool(i),voice=span["voice"]))
            previous = span["voice"]
    return events


def match(ref, pred, tol):
    # Maximize number matched, then minimize total absolute time error.
    @lru_cache(None)
    def solve(i,j):
        if i==len(ref) or j==len(pred):
            return ()
        options=[solve(i+1,j),solve(i,j+1)]
        if abs(ref[i]-pred[j])<=tol+1e-8:
            options.append(((i,j),)+solve(i+1,j+1))
        return min(options,key=lambda pairs:(-len(pairs),sum(abs(ref[a]-pred[b]) for a,b in pairs)))
    return solve(0,0)


def score(events, labels, tol):
    ref = [t for t,_ in labels["turns"]]
    times = [e["t"] for e in events]
    assert times == sorted(times) and ref == sorted(ref)
    pairs = match(ref,times,tol)
    matched = [dict(ref_s=ref[i],prediction_s=times[j],delta_s=round(times[j]-ref[i],4),
                    within=events[j]["within"]) for i,j in pairs]
    misses = [t for i,t in enumerate(ref) if i not in {a for a,_ in pairs}]
    surplus = [t for j,t in enumerate(times) if j not in {b for _,b in pairs}]
    ignored = [t for t in surplus if any(a<=t<=b for a,b,_ in labels["exclude"])]
    fp = [t for t in surplus if t not in ignored]
    interior = [t for t in ref if min(t%4,4-t%4)>tol+1e-8]
    hits_inside = [p for p in matched if p["ref_s"] in interior]
    counts = dict(tp=len(matched),fn=len(misses),fp=len(fp),ignored=len(ignored),
                  interior_ref=len(interior),interior_tp=len(hits_inside),
                  within_predictions=sum(e["within"] for e in events),
                  within_matched=sum(p["within"] for p in matched))
    return dict(counts=counts,events=events,matched=matched,misses=misses,false_alarms=fp,
                unscored=ignored,interior_refs=interior)


def stats(values):
    return dict(n=len(values),mean=float(np.mean(values)),median=float(np.median(values)),
                p95=float(np.percentile(values,95)),total=float(sum(values)))


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    labels=read("annotations.json")
    tol=labels["tolerance_s"]
    runs=read("reports/runs.json")
    paced=read("reports/paced.json")
    assert paced["paced"] and not runs["paced"]
    for raw in (paced,runs):
        assert raw["annotations_sha256"]==sha("annotations.json")
        assert raw["window_s"]==4 and set(raw["tracks"])==set(labels["tracks"])
        assert all(sha(path)==digest for path,digest in raw["code_sha256"].items())
        assert all(sha(t["file"])==t["sha256"] for t in raw["tracks"].values())
    assert runs["meta"]["cam_sha256"]==paced["meta"]["cam_sha256"]
    out=dict(meta=run_meta(method="AM_speaker_event_matching",ollama="unused",
                           measurement=runs["meta"],scorer_sha256=sha(__file__)),
             tolerance_s=tol,policy="one-to-one max cardinality then min absolute error; unpaired predictions inside excluded intervals ignored",
             tracks={},totals={},cost_ms={})
    costs={}
    paced_delays=[]
    for name,lbl in labels["tracks"].items():
        raw=runs["tracks"][name]["runs"]
        track=out["tracks"][name]=dict(methods={},cost_ms={})
        for method in dict.fromkeys(r["method"] for r in raw):
            reps=[r for r in raw if r["method"]==method]
            windows=reps[0]["windows"]
            assert len(reps)>=2 and all(r["queue"]["dropped_windows"]==0 for r in reps)
            events=changes(windows)
            assert all(changes(r["windows"])==events for r in reps)
            if method=="single":
                assert not events
            track["methods"][method]=score(events,lbl,tol)
            if method!="single":
                track["methods"][method+"_first_only"]=score(changes(windows, True),lbl,tol)
            elapsed=[w["processing_ms"] for r in reps for w in r["windows"] if w["audio_s"]==4]
            track["cost_ms"][method]=stats(elapsed)
            costs.setdefault(method,[]).extend(elapsed)
        real=paced["tracks"][name]["runs"][0]
        real_events=changes(real["windows"])
        track["paced_matches_batch"]=real_events==track["methods"][real["method"]]["events"]
        track["methods"]["paced_"+real["method"]]=score(real_events,lbl,tol)
        accepted=track["methods"]["paced_"+real["method"]]["matched"]
        for pair in accepted:
            ev=next(e for e in real_events if e["t"]==pair["prediction_s"])
            pair["ready_after_reference_s"]=real["windows"][ev["seq"]-1]["ready_s"]-pair["ref_s"]
        latency=[(w["ready_s"]-4*(w["seq"]-1))*1000 for w in real["windows"] if w["audio_s"]==4]
        track["paced"]=dict(windows=len(real["windows"]),dropped=real["queue"]["dropped_windows"],
                            from_nominal_window_start_ms=stats(latency))
        paced_delays.extend(latency)
    for method in track["methods"]:
        rows=[t["methods"][method]["counts"] for t in out["tracks"].values()]
        out["totals"][method]={k:sum(r[k] for r in rows) for k in rows[0]}
    out["cost_ms"]={method:stats(v) for method,v in costs.items()}
    out["paced_from_nominal_start_ms"]=stats(paced_delays)
    out["repetitions"]=len(reps)
    out["hashes"]={p:sha(p) for p in ("annotations.json","reports/runs.json","reports/paced.json")}
    print(json.dumps(out,ensure_ascii=False,allow_nan=False,indent=2))


if __name__=="__main__":
    main()
