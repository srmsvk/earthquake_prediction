"""Create prediction files for a new sequence using the fitted Mw-family proxy."""
from pathlib import Path
import argparse, json, re
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
MW_TYPES = {"mw", "mwc", "mwb", "mwr", "mww"}
WINDOWS = {"T1": (0.0, 24.0), "T2": (24.0, 72.0), "T3": (72.0, 168.0)}
FEATURES = ["main_mag", "depth", "early_n", "early_max_mw"]

def parse_time(s):
    return pd.to_datetime(str(s), errors="raise")

def fit_ridge(X, y, alpha=10.0):
    X=np.asarray(X,float); y=np.asarray(y,float)
    mu=np.nanmean(X,axis=0); mu=np.where(np.isfinite(mu),mu,0.0)
    Xi=np.where(np.isfinite(X),X,mu); sd=Xi.std(axis=0); sd[sd==0]=1.0
    Z=(Xi-mu)/sd; A=np.column_stack([np.ones(len(Z)),Z])
    P=np.diag([0.0]+[alpha]*X.shape[1]); beta=np.linalg.solve(A.T@A+P,A.T@y)
    return mu,sd,beta

def predict_ridge(model,x):
    mu,sd,beta=model; x=np.asarray(x,float); x=np.where(np.isfinite(x),x,mu)
    return float(np.r_[1.0,(x-mu)/sd]@beta)

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--case",required=True,help="Case JSON; see examples/new_case_template.json")
    ap.add_argument("--windows",default="T1,T2",help="T1,T2 or T3; T1 and T2 are output together")
    ap.add_argument("--out",default=str(ROOT/"submission"))
    args=ap.parse_args(); case=json.loads(Path(args.case).read_text(encoding="utf-8"))
    sid=str(case["mainshock_id"])
    if not re.fullmatch(r"\d{14}",sid): raise ValueError("mainshock_id must be YYYYMMDDhhmmss")
    if not str(case.get("time_basis", "")).strip(): raise ValueError("Set time_basis and use it consistently for ID, issue_time, and catalog timestamps")
    if str(case.get("mainshock_mag_type", "")).lower() not in MW_TYPES:
        raise ValueError("mainshock_mag_type must identify an Mw-family value for this model")
    origin=pd.to_datetime(sid,format="%Y%m%d%H%M%S"); issue=parse_time(case["issue_time"])
    asof=(issue-origin).total_seconds()/3600
    if asof<0 or asof>72: raise ValueError("issue_time must be from mainshock through 72h")
    windows=[w.strip().upper() for w in args.windows.split(",") if w.strip()]
    if any(w not in WINDOWS for w in windows): raise ValueError("windows must be T1,T2,T3")
    if ({"T1","T2"}&set(windows)) and asof>24: raise ValueError("T1/T2 must be issued within 24h")
    if "T1" in windows and asof>=24: raise ValueError("T1 ends at 24h; T1 must be issued before the window closes")
    if "T3" in windows and asof>72: raise ValueError("T3 must be issued within 72h")
    if case.get("submission_mag_type","Mw").lower()!="mw":
        raise ValueError("Fitted model supports Mw-family proxy only; Ms needs separate calibration")

    tr=pd.read_csv(RESULTS/"training_features.csv",dtype={"sequence_id":str})
    chosen=json.loads((RESULTS/"selected_models.json").read_text(encoding="utf-8"))
    obs=pd.read_csv(case["observed_catalog_csv"])
    req={"Date","Time","Mag","MagType"}
    if not req.issubset(obs.columns): raise ValueError(f"catalog needs columns {sorted(req)}")
    obs["dt"]=[parse_time(f"{d} {t}") for d,t in zip(obs.Date,obs.Time)]
    obs["hours"]=(obs.dt-origin).dt.total_seconds()/3600
    obs=obs[(obs.hours>0)&(obs.hours<=asof)]
    out=Path(args.out); out.mkdir(parents=True,exist_ok=True); audit=[]
    for w in windows:
        lo,hi=WINDOWS[w]; train=tr[(tr.window==w)&tr.y_mag.notna()&tr.y_time.notna()]
        if train.empty: raise ValueError(f"No complete training labels for {w}")
        cutoff=min(asof,{"T1":0.0,"T2":24.0,"T3":72.0}[w])
        early=obs[obs.hours<=cutoff]
        mwe=early[early.MagType.astype(str).str.lower().isin(MW_TYPES)]
        em=pd.to_numeric(mwe.Mag,errors="coerce").max()
        x=np.array([float(case["mainshock_mag"]),float(case["depth_km"]) if case.get("depth_km") not in (None,"") else np.nan,len(early),float(em) if pd.notna(em) else np.nan],float)
        outputs={}
        for target,ycol in [("mag","y_mag"),("time","y_time")]:
            method=chosen[w]["magnitude" if target=="mag" else "time"]
            y=pd.to_numeric(train[ycol],errors="coerce").to_numpy(float)
            if method=="median":
                value=float(np.nanmedian(y if target=="mag" else np.log(y.clip(1e-3))))
                if target=="time": value=float(np.exp(value))
            else:
                yy=y if target=="mag" else np.log(y.clip(1e-3))
                value=predict_ridge(fit_ridge(train[FEATURES].to_numpy(float),yy),x)
                if target=="time": value=float(np.exp(value))
            outputs[target]=value
        predmag=max(0,outputs["mag"])
        # Keep the point time inside the target window and after issue time when possible.
        lower_hour=max(int(lo)+1, int(np.floor(asof))+1)
        upper_hour=int(hi)
        if lower_hour>upper_hour:
            raise ValueError(f"No future whole-hour timestamp remains inside {w} at this issue time")
        pred_hour=int(np.clip(round(outputs["time"]),lower_hour,upper_hour))
        event_time=origin+pd.Timedelta(hours=pred_hour)
        line=f"{sid} {float(case['lon']):.2f} {float(case['lat']):.2f} {float(case['mainshock_mag']):.1f} {predmag:.1f} (Mw) {event_time.strftime('%Y%m%d%H')}"
        filename=f"{sid}-T1-T2.csv" if w in {"T1","T2"} else f"{sid}-T3.csv"
        audit.append({"window":w,"line":line,"file":filename,"issue_hours":asof,"feature_cutoff_hours":cutoff,
                      "model_mag":chosen[w]["magnitude"],"model_time":chosen[w]["time"],"proxy":"largest observed Mw-family event"})
    if ("T1" in windows or "T2" in windows) and not {"T1","T2"}.issubset(windows):
        raise ValueError("Request T1 and T2 together to create the required two-row file")
    by={r["window"]:r for r in audit}
    if "T1" in by:
        (out/f"{sid}-T1-T2.csv").write_text(by["T1"]["line"]+"\n"+by["T2"]["line"]+"\n",encoding="utf-8")
    if "T3" in by: (out/f"{sid}-T3.csv").write_text(by["T3"]["line"]+"\n",encoding="utf-8")
    pd.DataFrame([{k:v for k,v in r.items() if k!="line"} for r in audit]).to_csv(out/f"{sid}-prediction_audit.csv",index=False,encoding="utf-8-sig")
    print(f"Created {len(windows)} forecast row(s) in {out}; inspect audit and verify time basis before use.")

if __name__=="__main__": main()
