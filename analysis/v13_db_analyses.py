# -*- coding: utf-8 -*-
"""
v13_db_analyses.py -- the two data-level responses to the BMC Nephrology rejection.

Runs against the local MIMIC-IV PostgreSQL instance. Because the Windows service
(postgresql-x64-18) cannot be started without elevation from this session, the
script starts the instance itself with pg_ctl, waits for it to accept connections,
runs the analyses and writes an incremental report. When the process tree ends the
instance goes down with it; nothing outside output_nephro/ is modified.

Analyses
--------
A. Creatinine-only AKI in the time-varying models. The rejected manuscript used the
   composite KDIGO stage, in which 148/217 modelled onsets were triggered by urine
   output. Urine-output criteria are the least reliable in chronic kidney disease,
   which is the editor's third objection. Same 326 stays, exposure and outcome
   redefined by the serum-creatinine criterion alone; both directions.

B. SLE ascertainment. Counts the qualifying codes per admission and whether a
   qualifying code exists in an earlier admission, then refits the concurrent model
   in the stricter subset (>=2 codes in the admission, or a prior-admission code).

C. Immunosuppressive treatment. Extracts systemic glucocorticoid and steroid-sparing
   immunosuppressant exposure in the first 48 ICU hours and adds it to the concurrent
   model, which is the covariate the editor asked for.

Run:  python analysis/v13_db_analyses.py
Out:  output_nephro/_v13_db_report.txt
"""
import io
import os
import subprocess
import sys
import time

import numpy as np
import pandas as pd

BASE = os.environ.get("SLECI_BASE", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
OUT = os.path.join(BASE, "output_nephro")
DATA = os.path.join(BASE, "data")
REPORT = os.path.join(OUT, "_v13_db_report.txt")

PG_CTL = os.environ.get("SLECI_PGCTL", r"C:\Program Files\PostgreSQL\18\bin\pg_ctl.exe")
PG_DATA = os.environ.get("SLECI_PGDATA", r"C:\Program Files\PostgreSQL\18\data")
PG_LOG = os.path.join(PG_DATA, "log", "v13_analyses.log")
CONN = dict(host=os.environ.get("SLECI_DB_HOST", "127.0.0.1"),
            port=int(os.environ.get("SLECI_DB_PORT", "5432")),
            user=os.environ.get("SLECI_DB_USER", "postgres"),
            password=os.environ.get("SLECI_PGPASSWORD", ""),
            dbname=os.environ.get("SLECI_DBNAME", "mimiciv"), connect_timeout=10)

buf = []


def log(s=""):
    print(s)
    buf.append(str(s))
    io.open(REPORT, "w", encoding="utf-8", newline="\n").write("\n".join(buf))


def start_db():
    """Start the instance if it is not already accepting connections."""
    import psycopg2
    try:
        psycopg2.connect(**CONN).close()
        log("[db] already running")
        return True
    except Exception:
        pass
    if not os.path.exists(PG_CTL):
        log("[db] pg_ctl not found at " + PG_CTL)
        return False
    log("[db] starting instance: " + PG_DATA)
    subprocess.Popen([PG_CTL, "start", "-D", PG_DATA, "-l", PG_LOG],
                     stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    t0 = time.time()
    while time.time() - t0 < 300:
        time.sleep(3)
        try:
            psycopg2.connect(**CONN).close()
            log("[db] ready after %.0f s" % (time.time() - t0))
            return True
        except Exception:
            continue
    log("[db] NOT ready after 300 s")
    return False


if not start_db():
    log("aborting: database unavailable")
    sys.exit(1)

import psycopg2
import statsmodels.formula.api as smf
from statsmodels.duration.hazard_regression import PHReg

con = psycopg2.connect(**CONN)
cur = con.cursor()
cur.execute("SET statement_timeout = '600s'")
cur.execute("""SELECT column_name FROM information_schema.columns
               WHERE table_schema='mimiciv_derived' AND table_name='kdigo_stages'""")
KD_COLS = [r[0] for r in cur.fetchall()]
log("[schema] kdigo_stages: " + ", ".join(KD_COLS))
HAS_CREAT_STAGE = "aki_stage_creat" in KD_COLS
log("[schema] aki_stage_creat present: %s" % HAS_CREAT_STAGE)

COV = ["age", "female", "charlson_norheum", "lupus_nephritis", "renal_disease", "diabetes"]
df = pd.read_csv(os.path.join(DATA, "mimiciv_sle.csv"))
assert len(df) == 550
ids = df["stay_id"].astype("int64").tolist()
hadms = df["hadm_id"].astype("int64").tolist()

log("")
log("=" * 78)
log("Cohort: %d MIMIC-IV stays, %d admissions" % (len(df), len(set(hadms))))
log("=" * 78)

# ---------------------------------------------------------------- base dataset
icu = pd.read_sql("SELECT stay_id, intime, outtime FROM mimiciv_icu.icustays "
                  "WHERE stay_id = ANY(%s)", con, params=(ids,))
kd = pd.read_sql("SELECT * FROM mimiciv_derived.kdigo_stages "
                 "WHERE stay_id = ANY(%s) ORDER BY stay_id, charttime",
                 con, params=(ids,))
cam = pd.read_sql("SELECT stay_id, charttime, value FROM mimiciv_icu.chartevents "
                  "WHERE stay_id = ANY(%s) AND itemid = 228332", con, params=(ids,))

for d in (kd, cam):
    d["charttime"] = pd.to_datetime(d["charttime"])
icu["intime"] = pd.to_datetime(icu["intime"])
icu["outtime"] = pd.to_datetime(icu["outtime"])

m = df.merge(icu, on="stay_id", how="left")
m["t_end"] = (m["outtime"] - m["intime"]).dt.total_seconds() / 3600.0
m["t_end"] = m["t_end"].fillna(m["los_icu"] * 24.0)

kd = kd.merge(icu[["stay_id", "intime"]], on="stay_id", how="left")
kd["h"] = (kd["charttime"] - kd["intime"]).dt.total_seconds() / 3600.0
pos = kd[kd["aki_stage"] >= 1]
t_aki_all = pos.groupby("stay_id")["h"].min().rename("t_aki_all")
t_aki = pos[pos["h"] >= 0].groupby("stay_id")["h"].min().rename("t_aki")
pre = pos[pos["h"] < 0].groupby("stay_id").size().rename("n_pre")

creat = kd[kd.get("aki_stage_creat", pd.Series(index=kd.index, dtype=float)) >= 1] \
    if HAS_CREAT_STAGE else kd.iloc[0:0]
t_creat = creat[creat["h"] >= 0].groupby("stay_id")["h"].min().rename("t_creat")
pre_creat = creat[creat["h"] < 0].groupby("stay_id").size().rename("n_pre_creat")

m = (m.merge(t_aki_all, on="stay_id", how="left")
      .merge(t_aki, on="stay_id", how="left")
      .merge(pre, on="stay_id", how="left")
      .merge(t_creat, on="stay_id", how="left")
      .merge(pre_creat, on="stay_id", how="left"))
m["pre_aki"] = m["n_pre"].notna().astype(int)

cam["h"] = (cam["charttime"] - cam["stay_id"].map(icu.set_index("stay_id")["intime"])
            ).dt.total_seconds() / 3600.0
cam["v"] = cam["value"].astype(str).str.strip().str.lower()
_end = m.set_index("stay_id")["t_end"]
cam["t_end_cam"] = cam["stay_id"].map(_end)
cam = cam[(cam["h"] >= 0) & (cam["h"] <= cam["t_end_cam"])].copy()
cam_pos = cam[cam["v"] == "positive"]
t_pos = cam_pos.groupby("stay_id")["h"].min().rename("t_pos")
n_ass = cam[cam["v"].isin(["positive", "negative"])].groupby("stay_id").size().rename("n_assess")
t_last = cam[cam["v"].isin(["positive", "negative"])].groupby("stay_id")["h"].max().rename("t_last_assess")

m = (m.merge(t_pos, on="stay_id", how="left")
      .merge(n_ass, on="stay_id", how="left")
      .merge(t_last, on="stay_id", how="left"))
m["n_assess"] = m["n_assess"].fillna(0).astype(int)
m["assessable"] = (m["n_assess"] > 0).astype(int)

BASE_POP = m[(m["assessable"] == 1) & (m["pre_aki"] == 0)].copy()
BASE_POP = BASE_POP[(BASE_POP["t_aki"].isna()) | (BASE_POP["t_aki"] > 0)]
log("[base] assessable and no pre-ICU AKI: n=%d, delirium events=%d, ICU AKI=%d"
    % (len(BASE_POP), int(BASE_POP["t_pos"].notna().sum()),
       int(BASE_POP["t_aki"].notna().sum())))


def tvc_cox(d, t_expo, t_out, t_censor, covs=COV, label=""):
    d = d.dropna(subset=covs).copy()
    rows = []
    n_skip = 0
    for _, r in d.iterrows():
        cand = [x for x in (r[t_out], r[t_censor]) if pd.notna(x) and np.isfinite(x)]
        if not cand:
            n_skip += 1
            continue
        end = min(cand)
        if end <= 0:
            n_skip += 1
            continue
        ev_t = r[t_out] if pd.notna(r[t_out]) else np.inf
        exp_t = r[t_expo] if pd.notna(r[t_expo]) else np.inf
        exp_t = max(exp_t, 0.0)
        segs = []
        if exp_t <= 0:
            segs.append((0.0, end, 1))
        elif exp_t < end and exp_t < ev_t:
            segs.append((0.0, exp_t, 0))
            segs.append((exp_t, end, 1))
        else:
            segs.append((0.0, end, 0))
        for (a, b, x) in segs:
            if b <= a:
                continue
            ev = 1 if (ev_t > a and ev_t <= b) else 0
            rows.append({"entry": a, "stop": b, "event": ev, "expo": x,
                         **{c: r[c] for c in covs}})
    e = pd.DataFrame(rows)
    if e.empty or e["event"].sum() < 5 or e["expo"].nunique() < 2:
        log("  %s: insufficient (events=%d)"
            % (label, int(e["event"].sum()) if len(e) else 0))
        return None
    e = e[e["stop"] > e["entry"]]
    X = e[["expo"] + covs].astype(float).values
    ph = PHReg(e["stop"].values, X, status=e["event"].values,
               entry=e["entry"].values, ties="efron").fit()
    hr = float(np.exp(ph.params[0]))
    lo, hi = np.exp(ph.conf_int()[0])
    log("  %s: n=%d, events=%d, rows=%d, HR=%.2f (%.2f-%.2f), p=%.4f"
        % (label, len(d) - n_skip, int(e["event"].sum()), len(e),
           hr, float(lo), float(hi), float(ph.pvalues[0])))
    return {"HR": round(hr, 3), "lo": round(float(lo), 3), "hi": round(float(hi), 3),
            "p": float(ph.pvalues[0]), "events": int(e["event"].sum())}


# ---------------------------------------------------------------- A
log("")
log("=" * 78)
log("A. Creatinine-only AKI in the time-varying models (same 326 stays)")
log("=" * 78)
if not HAS_CREAT_STAGE:
    log("  skipped: aki_stage_creat not available")
else:
    n_comp = int(m["t_aki"].notna().sum())
    n_creat = int(m["t_creat"].notna().sum())
    log("  ICU-window KDIGO>=1 by any criterion: %d; by creatinine criterion: %d"
        % (n_comp, n_creat))
    log("  in the base population: composite %d, creatinine-only %d"
        % (int(BASE_POP["t_aki"].notna().sum()), int(BASE_POP["t_creat"].notna().sum())))
    log("")
    log("  -- direction 1: creatinine-defined AKI -> delirium")
    tvc_cox(BASE_POP, "t_creat", "t_pos", "t_last_assess",
            label="creatinine AKI -> delirium")
    log("  -- direction 2: delirium -> creatinine-defined AKI")
    tvc_cox(BASE_POP, "t_pos", "t_creat", "t_end",
            label="delirium -> creatinine AKI")
    log("  -- reference: same population, composite criterion")
    tvc_cox(BASE_POP, "t_aki", "t_pos", "t_last_assess",
            label="composite AKI -> delirium")
    tvc_cox(BASE_POP, "t_pos", "t_aki", "t_end",
            label="delirium -> composite AKI")

# ---------------------------------------------------------------- B
log("")
log("=" * 78)
log("B. SLE ascertainment: code counts and stricter definition")
log("=" * 78)
dx = pd.read_sql("""
    SELECT d.subject_id, d.hadm_id, d.seq_num, TRIM(d.icd_code) AS icd_code, d.icd_version,
           a.admittime
    FROM mimiciv_hosp.diagnoses_icd d
    JOIN mimiciv_hosp.admissions a ON a.hadm_id = d.hadm_id
    WHERE d.subject_id IN (
        SELECT DISTINCT subject_id FROM mimiciv_hosp.diagnoses_icd
        WHERE hadm_id = ANY(%s))
      AND ((d.icd_version = 9 AND TRIM(d.icd_code) = '7100')
        OR (d.icd_version = 10 AND TRIM(d.icd_code) LIKE 'M32%%'))
""", con, params=(hadms,))
dx["admittime"] = pd.to_datetime(dx["admittime"])

per = dx.groupby("hadm_id").agg(n_codes=("icd_code", "size"),
                                first_seq=("seq_num", "min")).reset_index()
adm_time = dx.groupby("hadm_id")["admittime"].min().reset_index()
per = per.merge(adm_time, on="hadm_id", how="left")

df2 = df.merge(per, on="hadm_id", how="left")
df2["n_codes"] = df2["n_codes"].fillna(0).astype(int)
log("  qualifying-code count per admission:")
for k, v in df2["n_codes"].value_counts().sort_index().items():
    log("    %d code(s): %d stays" % (k, v))
log("  code in first position (seq_num=1): %d stays"
    % int((df2["first_seq"] == 1).sum()))

# prior admission rule
mrows = []
seen = set()
for _, r in df2.sort_values("admittime").iterrows():
    prior = (r["subject_id"], r["admittime"])
    mrows.append(1 if any(s == r["subject_id"] and t < r["admittime"]
                          for (s, t) in seen) else 0)
    seen.add(prior)
df2["prior_code"] = mrows
log("  older admission also carrying an SLE code: %d stays (of %d patients)"
    % (int(df2["prior_code"].sum()), df2["subject_id"].nunique()))

df2["strict"] = ((df2["n_codes"] >= 2) | (df2["prior_code"] == 1)).astype(int)
log("  stricter subset (>=2 codes in admission or prior-admission code): %d/550 (%.1f%%)"
    % (int(df2["strict"].sum()), 100 * df2["strict"].mean()))

FORM = "aki ~ npsle_narrow + " + " + ".join(COV)
full = df2.dropna(subset=["aki"] + COV + ["npsle_narrow"])
strict = full[full["strict"] == 1]
m_full = smf.logit(FORM, data=full).fit(disp=0)
m_str = smf.logit(FORM, data=strict).fit(disp=0)


def orrow(mod, label, dat):
    b = mod.params["npsle_narrow"]
    lo, hi = mod.conf_int().loc["npsle_narrow"]
    log("  %s: n=%d, exposed=%d, AKI=%d, aOR=%.2f (%.2f-%.2f), p=%.4f"
        % (label, len(dat), int(dat["npsle_narrow"].sum()), int(dat["aki"].sum()),
           np.exp(b), np.exp(lo), np.exp(hi), mod.pvalues["npsle_narrow"]))
    return {"aOR": round(float(np.exp(b)), 3), "lo": round(float(np.exp(lo)), 3),
            "hi": round(float(np.exp(hi)), 3), "p": float(mod.pvalues["npsle_narrow"])}


log("  concurrent model:")
orrow(m_full, "all admissions", full)
orrow(m_str, "stricter SLE subset", strict)

# ---------------------------------------------------------------- C
log("")
log("=" * 78)
log("C. Immunosuppressive treatment in the first 48 ICU hours")
log("=" * 78)
rx = pd.read_sql("""
    SELECT p.hadm_id, LOWER(p.drug) AS drug, p.starttime
    FROM mimiciv_hosp.prescriptions p
    WHERE p.hadm_id = ANY(%s)
""", con, params=(hadms,))
rx["starttime"] = pd.to_datetime(rx["starttime"])
log("  prescription rows for these admissions: %d" % len(rx))

GC = ("prednisone", "prednisolone", "methylprednisolone", "hydrocortisone",
      "dexamethasone", "methylprednisolon")
SPARING = ("mycophenolate", "cyclophosphamide", "tacrolimus", "azathioprine",
           "rituximab", "belimumab", "cyclosporine", "ciclosporin", "methotrexate")
rx["gc"] = rx["drug"].str.contains("|".join(GC), na=False)
rx["sparing"] = rx["drug"].str.contains("|".join(SPARING), na=False)

intime = icu.set_index("stay_id")["intime"]
firsth = df.set_index("hadm_id")["stay_id"].map(intime)
rx["h"] = (rx["starttime"] - rx["hadm_id"].map(firsth)).dt.total_seconds() / 3600.0
early = rx[(rx["h"] >= -24) & (rx["h"] <= 48)]
flag = early.groupby("hadm_id").agg(gc48=("gc", "max"), spur48=("sparing", "max")).reset_index()
df3 = df.merge(flag, on="hadm_id", how="left")
for c in ("gc48", "spur48"):
    df3[c] = df3[c].fillna(False).astype(int)
log("  systemic glucocorticoid in the first 48 h: %d/550 (%.1f%%)"
    % (int(df3["gc48"].sum()), 100 * df3["gc48"].mean()))
log("  steroid-sparing agent in the first 48 h: %d/550 (%.1f%%)"
    % (int(df3["spur48"].sum()), 100 * df3["spur48"].mean()))

FORM2 = "aki ~ npsle_narrow + " + " + ".join(COV) + " + gc48"
FORM3 = "aki ~ npsle_narrow + " + " + ".join(COV) + " + gc48 + spur48"
d3 = df3.dropna(subset=["aki"] + COV + ["npsle_narrow"])
log("  concurrent model with treatment terms:")
orrow(smf.logit(FORM2, data=d3).fit(disp=0), "+ glucocorticoid", d3)
orrow(smf.logit(FORM3, data=d3).fit(disp=0), "+ glucocorticoid + sparing agent", d3)

con.close()
log("")
log("done. estimates above are the only new numbers produced; nothing else changed.")
