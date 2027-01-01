"""Verify in memory. Never serialize traces, expert tables or token data."""
import json

def require(ok,message):
    if not ok:raise ValueError(message)

def check_dense_counts(r,steps):
    require(not r.get('attention_detail') and not r.get('attention_host'),"Unexpected sparse execution")
    timing=r["timeline"]["other"]["core_seconds"]
    require(len(timing)==160*steps and all(sum(t[0]==gpu for t in timing)==80*steps for gpu in (0,1))
            and len(r["expert_counts"])==72*steps,"Missing full-attention calls or native route counts")
    n=r["plan"]['geometry']['N']
    require(all(len(row[3])==8 and all(len(head)==256 and sum(head)==8*n for head in row[3])
                for row in r["expert_counts"]),"Expected eight original experts per token per head")

def save(path,r,mode):
    p=r["plan"]
    dense=p["treatment"]=="dense"
    require(r["checked"] and r["layers"]==240 and len(r["checkpoints"])==6,"Incomplete sample")
    require(r["io"]["write_bytes"]==0,"Unexpected sampling write")
    if mode=="single":
        n=p["geometry"]["N"]
        require(len(r["lanes"])==1 and r["core_calls"]==960 and len(r["expert_counts"])==216
                and len(r["steps"])==6 and len(r["allocated"])==1,"Incomplete single-card run")
        for idx,(rnd,layer,device,items) in enumerate(r["expert_counts"]):
            require((rnd,layer,device)==(idx//36+1,idx%36+2,0) and len(items)==16
                    and all(len(head)==256 and (sum(head)==8*n if dense else 0<sum(head)<=8*n)
                            for head in items),"Single-card expert count mismatch")
        require((dense or r["route_fusion"]["route_heads"]==3456),
                "Unexpected single-card routing path")
    elif dense:
        check_dense_counts(r,6)
    else:
        calls=r["timeline"]["other"]["p1"]["calls"]
        require(len(calls)==6 and all(v["mode"]=="f190" and v["mid"]==288 and v["edge"]==16 for v in calls),
                "Not the expected Flash execution path")
    fields=("checked","interval","layers","seed","plan","seconds")
    summary={k:r[k] for k in fields}
    summary.update(schedule=6,steps_done=len(r["checkpoints"]),text={"sha256":r["text"]["sha256"]})
    for k in ("audio","video"):
        summary[k]={"hash":r[k]["hash"]}
    path.write_text(json.dumps(summary,allow_nan=False,separators=(",",":")),"utf8")
