"""Reconcile gaps between measured TP layer envelopes with host and queue events."""
import base64
import gzip
import json
import math
import re
from bisect import bisect_right
from pathlib import Path
from statistics import median

ROOT = Path(__file__).resolve().parent


def analyze(d):
    idx = {name:i for i,name in enumerate(d["step_columns"])}
    actions = d["actions"]
    traces = [r["steps"] for r in d["requests"]]
    changes = d["queue"]
    times = [p[0] for p in changes]
    occupied = [bool(sum(p[1:])) for p in changes]
    ingress=sorted(s[idx["ingress"]] for steps in traces for s in steps)
    areas = [0.]
    for i in range(1,len(times)):
        areas.append(areas[-1] + (times[i]-times[i-1])*occupied[i-1])

    def ready_area(t):
        j=bisect_right(times,t)-1
        return areas[j]+(t-times[j])*occupied[j] if j>=0 else 0.

    selected = []
    for g in d["gaps"]:
        if g["kind"]!="internal":
            continue
        a,b = (actions[g[key]] for key in ("left","right"))
        if a["cycle"]==b["cycle"]:
            continue
        assert a["stage"]=="B" and a["cycle"]+1==b["cycle"]
        start,end = g["start"],g["end"]
        egress=max(traces[r][s][idx["egress"]] for r,s in a["members"])
        stages = [("B_to_available",a["available"]),("available_to_retire",a["retire"]),
                  ("retire_to_last_send",egress),("last_send_to_prep",b["prep"]),
                  ("freeze_plan",b["freeze"]),("build_tables",b["submit"]),("submit_to_device",end)]
        assert a["retire"]<=egress<=b["prep"]<=b["freeze"]<=b["submit"]
        fields,ready={},{}
        t=start
        for label,stamp in stages:
            cutoff=max(t,min(end,stamp))
            fields[label]=cutoff-t
            ready[label]=ready_area(cutoff)-ready_area(t)
            t=cutoff
        assert abs(sum(fields.values())-(end-start))<1e-6
        assert abs(sum(ready.values())-g["ready_ms"])<1e-5
        # The interval after prior egress but before the new freeze can include
        # both receipt of the selected input and a wait for the host controller.
        chunk=d["actions"][g["right"]]
        j=g["right"]
        while actions[j]["stage"]!="B":
            j+=1
        members=actions[j]["members"]
        first=min((traces[r][s][idx["enqueued"]],r,s) for r,s in members)
        _,r,s=first
        step=traces[r][s]
        prev_first=g["left"]
        while prev_first and actions[prev_first-1]["cycle"]==a["cycle"]:
            prev_first-=1
        previous=actions[prev_first:g["left"]+1]
        reclaim={}
        pre_first_ingress=None
        if a["group_submit"]:
            t=max(start,min(end,a["available"]))
            h=max(t,min(end,a["retire"]))
            for label,stamp in [("until_launch_rpc_returns",a["returned"]),
                                ("launch_return_to_first_retire",previous[0]["retire"]),
                                ("first_to_last_retire",a["retire"])]:
                u=max(t,min(h,stamp))
                reclaim[label]=u-t
                t=u
            assert abs(sum(reclaim.values())-fields["available_to_retire"])<1e-6
            lo=max(start,min(end,max(a["available"],a["returned"])))
            hi=max(lo,min(end,previous[0]["retire"]))
            arrivals=ingress[bisect_right(ingress,lo):bisect_right(ingress,hi)]
            pre_first_ingress=dict(count=len(arrivals),span_ms=hi-lo,
                                   after_first_ingress_ms=hi-arrivals[0] if arrivals else 0.)
        l=max(start,min(end,egress))
        h=max(l,min(end,b["prep"]))
        t=l
        follow={}
        # First selected step to enter a queue, regardless of cut.
        for label,k in [("before_upload","upload"),("upload_to_ingress","ingress"),
                        ("ingress_to_enqueued","enqueued"),("after_first_enqueued",None)]:
            u=max(t,min(h,step[idx[k]] if k else h))
            follow[label]=u-t
            t=u
        selected.append(dict(cycle=b["cycle"],gap=end-start,start=start,end=end,
            fields=fields,ready=ready,first_selected=follow,reclaim=reclaim,previous_stages=len(previous),
            pre_first_ingress=pre_first_ingress,
            graph_pair=bool(a["group_submit"] and b["group_submit"]), next_graph=b["group_submit"],
            prev_retire_minus_B=a["retire"]-start,first_start_minus_submit=end-b["submit"],
            available_minus_B=a["available"]-start,retire_minus_available=a["retire"]-a["available"],
            next_stage=chunk["stage"],prev_size=len(a["members"]),next_size=len(members)))
    assert abs(sum(v["gap"] for v in selected)/1000-d["measurements"]["between_cycle_gaps_s"])<1e-6

    def summarize(rows):
        ordered=sorted(rows,key=lambda r:r["gap"])
        def total_group(k):
            return {f:sum(r[k][f] for r in rows)/1000 for f in rows[0][k]}
        return dict(count=len(rows),seconds=sum(r["gap"] for r in rows)/1000,
            p50_ms=median(r["gap"] for r in rows),p95_ms=ordered[math.ceil(.95*len(rows))-1]["gap"],
            fields_s=total_group("fields"),queue_nonempty_s=total_group("ready"),
            first_selected_s=total_group("first_selected"),
            median_example=ordered[len(rows)//2],max_example=ordered[-1])
    host_checks={}
    for k in ("prev_retire_minus_B","first_start_minus_submit","available_minus_B","retire_minus_available"):
        neg=[r[k] for r in selected if r[k]<0]
        host_checks[k]=dict(negative=len(neg),sum_negative_ms=sum(neg),min_ms=min(neg,default=0))
    graph=[r for r in selected if r["reclaim"]]
    reclaim={k:sum(r["reclaim"][k] for r in graph)/1000 for k in graph[0]["reclaim"]}
    ingress_stats={}
    for has_ingress in (False,True):
        windows=[r["pre_first_ingress"] for r in graph if bool(r["pre_first_ingress"]["count"])==has_ingress]
        ingress_stats[str(has_ingress)]=dict(n=len(windows),s=sum(w["span_ms"] for w in windows)/1000,
            p50_ms=median(w["span_ms"] for w in windows),after_first_ingress_s=sum(w["after_first_ingress_ms"] for w in windows)/1000)
    by_count={}
    for n in range(1,5):
        sample=[r for r in graph if r["previous_stages"]==n]
        by_count[n]=dict(count=len(sample),p50_gap_ms=median(r["gap"] for r in sample),
                         p50_available_to_retire_ms=median(r["fields"]["available_to_retire"] for r in sample),
                         p50_first_to_last_retire_ms=median(r["reclaim"]["first_to_last_retire"] for r in sample))
    return dict(all=summarize(selected),graph_pair=summarize([r for r in selected if r["graph_pair"]]),
                previous_graph_count=len(graph),previous_graph_reclaim_s=reclaim,previous_graph_by_stage_count=by_count,
                first_retire_ingress=ingress_stats,
                host_clock_checks=host_checks, clock_error_us_max=d["summary"]["clock_error_us_max"],
                decode_step_ms=d["summary"]["step_ms"]["decode"])


if __name__=="__main__":
    html=(ROOT/"masked-1k-timeline.html").read_bytes()
    out={}
    for rep in (1,2):
        payload=re.search(rb'id="masked-'+str(rep).encode()+rb'">([^<]+)</script>',html)[1]
        out[f"R{rep}"]=analyze(json.loads(gzip.decompress(base64.b64decode(payload))))
    (ROOT/"cycle-gap-analysis.json").write_text(json.dumps(out,indent=2),encoding="utf8")
