"""Validate competition-format forecast files before manual upload."""
from pathlib import Path
import argparse, re
import pandas as pd

PATTERN=re.compile(r"^(\d{14}) (-?\d+\.\d{2}) (-?\d+\.\d{2}) (\d+\.\d) (\d+\.\d) \((Mw|Ms)\) (\d{10})$")
BOUNDS={"T1":(0,24),"T2":(24,72),"T3":(72,168)}

def read_rows(path,expected,issue=None):
    lines=Path(path).read_text(encoding="utf-8-sig").splitlines()
    if len(lines)!=expected: raise ValueError(f"{path}: expected {expected} row(s), found {len(lines)}")
    result=[]
    for n,line in enumerate(lines,1):
        m=PATTERN.fullmatch(line.strip())
        if not m: raise ValueError(f"{path}:{n}: format mismatch: {line}")
        sid,lon,lat,mainmag,predmag,magtype,dt=m.groups()
        when=pd.to_datetime(dt,format="%Y%m%d%H")
        origin=pd.to_datetime(sid,format="%Y%m%d%H%M%S")
        if issue is not None and when <= issue: raise ValueError(f"{path}:{n}: predicted occurrence is not after issue time")
        hours=(when-origin).total_seconds()/3600
        window="T1" if expected==2 and n==1 else "T2" if expected==2 else "T3"
        lo,hi=BOUNDS[window]
        if not (lo < hours <= hi): raise ValueError(f"{path}:{n}: predicted time {hours:.2f}h outside {window}")
        result.append((sid,window,when,magtype))
    return result

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--directory",required=True)
    ap.add_argument("--mainshock-id",required=True)
    ap.add_argument("--windows",default="T1,T2,T3")
    ap.add_argument("--issue-time",help="Issue timestamp in the same time basis as mainshock ID; checks deadlines")
    a=ap.parse_args(); base=Path(a.directory); sid=a.mainshock_id
    requested={x.strip().upper() for x in a.windows.split(",") if x.strip()}
    if a.issue_time:
        issue=pd.to_datetime(a.issue_time,errors="raise")
        origin=pd.to_datetime(sid,format="%Y%m%d%H%M%S")
        asof=(issue-origin).total_seconds()/3600
        if asof<0: raise ValueError("issue time precedes mainshock")
        if {"T1","T2"}&requested and asof>24: raise ValueError("T1/T2 submitted later than 24h")
        if "T1" in requested and asof>=24: raise ValueError("T1 issue time must precede the 24h window end")
        if "T3" in requested and asof>72: raise ValueError("T3 submitted later than 72h")
    if "T1" in requested or "T2" in requested:
        if not {"T1","T2"}.issubset(requested): raise ValueError("T1 and T2 must be validated as a pair")
        rows=read_rows(base/f"{sid}-T1-T2.csv",2,issue if a.issue_time else None)
        if [r[1] for r in rows]!=["T1","T2"]: raise ValueError("T1-T2 rows are out of order")
        if any(r[0]!=sid for r in rows): raise ValueError("mainshock ID mismatch")
    if "T3" in requested:
        rows=read_rows(base/f"{sid}-T3.csv",1,issue if a.issue_time else None)
        if rows[0][1]!="T3" or rows[0][0]!=sid: raise ValueError("T3 row ID/window mismatch")
    print("Format and window-time checks passed. This does not verify scientific accuracy or competition scoring.")

if __name__=="__main__": main()
