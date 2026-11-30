"""
real_pilot_reeval_check.py -- is the pilot's learnability the same under delay when it is scored with re-evaluated
predictions? (direct check of the invariance used in the framework section)

For four pilot lengths and the three delays, OzaBag's minority-class recall on the pilot is computed (a) from the
re-evaluated predictions of the delayed runs, (b) from the predictions made at arrival in the same runs, and
(c) from the no-delay runs; each is correlated (Spearman, 12 datasets) with OOB's gain on the rest of the stream.
Needs the cache written by real_pilot_length.py. Output: results/tables/revision/real_pilot_reeval_check.csv
"""
import os, sys, glob, numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import real_final as rf, real_framework as fw, real_pilot_length as pl
if __name__ == "__main__":
    pd.set_option("display.width", 220)
    cells=[c for c in pl.build() if c["learner"] in pl.CAND and not (c["dataset"]=="AmazonEmployee" and c["learner"] in fw.HEAVY)]
    D={d: pl.DS([c for c in cells if c["dataset"]==d]) for d in rf.DATASETS}
    dfiles=rf._complete(rf.DELAY_DIRS, False); rfiles=rf._complete(rf.REEVAL_DIRS, True)
    def rec0(ds,h,delta):
        c=ds._counts(0,h).astype(float); m=((ds.meta.learner=="OzaBag")&(ds.meta.delta==delta)).to_numpy()
        return (c[m,0]/c[m,1]).mean()
    rows=[]
    for d in rf.DATASETS:
        gtf=[p for b,p in dfiles.items() if rf.CFG.parse(b)["group"]==d and rf.CFG.parse(b)["learner"]=="OzaBag" and rf.CFG.parse(b)["sweep"]==0][0]
        g=pd.read_parquet(gtf,columns=["t_arrival","true_class"]).drop_duplicates("t_arrival").sort_values("t_arrival")
        order=pd.Series(np.arange(len(g)),index=g.t_arrival.to_numpy()); gt=g.set_index("t_arrival").true_class
        mino=int((gt==1).mean()<0.5)
        ref={}
        for b,p in rfiles.items():
            m=rf.CFG.parse(b)
            if m["group"]!=d or m["learner"]!="OzaBag": continue
            df=pd.read_parquet(p,columns=["t_arrival","arrival_pred","refined_pred"])
            df["rank"]=df.t_arrival.map(order); df["tc"]=df.t_arrival.map(gt)
            ref.setdefault(m["sweep"],[]).append(df)
        ds=D[d]
        for unit,v in (("minority",100),("minority",200),("share",5),("share",10)):
            h=ds.special.get((unit,v))
            if not h or h>ds.n/2: continue
            rest=ds.seg(h,ds.n).g
            r={"dataset":d,"pilot":"%s %g"%(unit,v),"gain_rest":rest["OOB"]-rest["OzaBag"],"no_delay_run":rec0(ds,h,0.0)}
            for de,lst in ref.items():
                a=[];q=[]
                for df in lst:
                    s=df[(df["rank"]<h)&(df.tc==mino)]
                    q.append((s.refined_pred==mino).mean()); a.append((s.arrival_pred==mino).mean())
                r["reeval_%g"%de]=np.mean(q); r["arrival_%g"%de]=np.mean(a)
            rows.append(r)
    t=pd.DataFrame(rows)
    t.round(4).to_csv(rf.TAB/"real_pilot_reeval_check.csv",index=False)
    for pil,sub in t.groupby("pilot",sort=False):
        print("\n=== pilot:",pil,"===")
        print("max |re-evaluated recall - no-delay-run recall| over datasets:", {c: round((sub[c]-sub.no_delay_run).abs().max(),4) for c in sub if c.startswith("reeval")})
        out={}
        for c in ["no_delay_run"]+[c for c in sub if c.startswith(("reeval","arrival"))]:
            n,r,p=pl.spear(sub[c].reset_index(drop=True),sub.gain_rest.reset_index(drop=True)); out[c]="%.2f (p=%.3f)"%(r,p)
        print("Spearman with OOB gain on the rest:", out)
    print("\nper dataset, pilot = minority 200:\n", t[t.pilot=="minority 200"].drop(columns="pilot").round(3).to_string(index=False))
