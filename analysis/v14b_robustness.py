# -*- coding: utf-8 -*-
"""
v14b_robustness.py -- the three pre-specified robustness checks for the burden finding
(addendum v14b in output_nephro/analysis_plan_v14.md).

R1 informative denominator
R2 48 h landmark
R3 proportional-odds assumption

Rebuilds the 326-stay cohort, writes a reusable analysis table (_v14_pop.csv) and
_v14_robustness.txt + results_v14b.json.

Run:  python analysis/v14b_robustness.py
"""
import io
import json
import os
import subprocess
import sys
import time

import numpy as np
import pandas as pd
from scipy import stats as sps

BASE = os.environ.get("SLECI_BASE", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
OUT = os.path.join(BASE, "output_nephro")
DATA = os.path.join(BASE, "data")
REPORT = os.path.join(OUT, "_v14_robustness.txt")
JSON = os.path.join(OUT, "results_v14b.json")
POPCSV = os.path.join(OUT, "_v14_pop.csv")

PG_CTL = os.environ.get("SLECI_PGCTL", r"C:\Program Files\PostgreSQL\18\bin\pg_ctl.exe")
PG_DATA = os.environ.get("SLECI_PGDATA", r"C:\Program Files\PostgreSQL\18\data")
PG_LOG = os.path.join(PG_DATA, "log", "v14b.log")
CONN = dict(host=os.environ.get("SLECI_DB_HOST", "127.0.0.1"),
            port=int(os.environ.get("SLECI_DB_PORT", "5432")),
            user=os.environ.get("SLECI_DB_USER", "postgres"),
            password=os.environ.get("SLECI_PGPASSWORD", ""),
            dbname=os.environ.get("SLECI_DBNAME", "mimiciv"), connect_timeout=10)

COV = ["age", "female", "charlson_norheum", "lupus_nephritis", "renal_disease", "diabetes"]
buf, RES = [], {}


def log(s=""):
    print(s)
    buf.append(str(s))
    io.open(REPORT, "w", encoding="utf-8", newline="\n").write("\n".join(buf))


def start_db():
    import psycopg2
    try:
        psycopg2.connect(**CONN).close()
        log("[db] already running")
        return True
    except Exception:
        pass
    log("[db] starting instance")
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
    sys.exit(1)

import psycopg2
import statsmodels.api as sm
import statsmodels.formula.api as smf
from statsmodels.discrete.discrete_model import MNLogit
from statsmodels.miscmodels.ordinal_model import OrderedModel

con = psycopg2.connect(**CONN)
cur = con.cursor()
cur.execute("SET statement_timeout = '900s'")

df = pd.read_csv(os.path.join(DATA, "mimiciv_sle.csv"))
ids = df["stay_id"].astype("int64").tolist()

icu = pd.read_sql("SELECT stay_id, intime, outtime FROM mimiciv_icu.icustays "
                  "WHERE stay_id = ANY(%s)", con, params=(ids,))
for c in ("intime", "outtime"):
    icu[c] = pd.to_datetime(icu[c])
icu["t_end"] = (icu["outtime"] - icu["intime"]).dt.total_seconds() / 3600.0

kd = pd.read_sql("SELECT stay_id, charttime, aki_stage FROM mimiciv_derived.kdigo_stages "
                 "WHERE stay_id = ANY(%s) ORDER BY stay_id, charttime", con, params=(ids,))
kd["charttime"] = pd.to_datetime(kd["charttime"])
kd = kd.merge(icu[["stay_id", "intime"]], on="stay_id", how="left")
kd["h"] = (kd["charttime"] - kd["intime"]).dt.total_seconds() / 3600.0
pos_kd = kd[kd["aki_stage"] >= 1]
t_aki = pos_kd[pos_kd["h"] >= 0].groupby("stay_id")["h"].min().rename("t_aki")
pre_aki = pos_kd[pos_kd["h"] < 0].groupby("stay_id").size().rename("n_pre")

cam = pd.read_sql("SELECT stay_id, charttime, value FROM mimiciv_icu.chartevents "
                  "WHERE stay_id = ANY(%s) AND itemid = 228332", con, params=(ids,))
cam["charttime"] = pd.to_datetime(cam["charttime"])
cam = cam.merge(icu[["stay_id", "intime", "t_end"]], on="stay_id", how="left")
cam["h"] = (cam["charttime"] - cam["intime"]).dt.total_seconds() / 3600.0
cam["v"] = cam["value"].astype(str).str.strip().str.lower()
cam = cam[(cam["h"] >= 0) & (cam["h"] <= cam["t_end"])]
ass = cam[cam["v"].isin(["positive", "negative"])].copy()
ass["p"] = (ass["v"] == "positive").astype(int)

base = ass.groupby("stay_id").agg(n_assess=("p", "size"), n_pos=("p", "sum"),
                                  t_last=("h", "max")).reset_index()

m = df.merge(icu[["stay_id", "intime", "outtime", "t_end"]], on="stay_id", how="left")
m = (m.merge(t_aki, on="stay_id", how="left")
      .merge(pre_aki, on="stay_id", how="left")
      .merge(base, on="stay_id", how="left"))
m["pre_aki"] = m["n_pre"].notna().astype(int)
m["n_assess"] = m["n_assess"].fillna(0).astype(int)
m["n_pos"] = m["n_pos"].fillna(0).astype(int)

POP = m[(m["n_assess"] > 0) & (m["pre_aki"] == 0)].copy()
POP = POP[(POP["t_aki"].isna()) | (POP["t_aki"] > 0)].copy()
POP = POP.dropna(subset=COV).reset_index(drop=True)
POP["aki_any"] = POP["t_aki"].notna().astype(int)
POP["burden"] = POP["n_pos"] / POP["n_assess"]
POP["freq"] = POP["n_assess"] / (POP["t_last"] / 24.0).replace(0, np.nan)


def cat_of(f):
    if pd.isna(f):
        return np.nan
    if f == 0:
        return 0
    if f <= 0.24:
        return 1
    if f < 0.5:
        return 2
    return 3


POP["bcat"] = POP["burden"].apply(cat_of)
POP = POP.dropna(subset=["bcat"]).copy()
POP["bcat"] = POP["bcat"].astype(int)

log("=" * 78)
log("v14b robustness of the burden estimate")
log("=" * 78)
log("  analysis population: %d stays | AKI %d | burden categories %s"
    % (len(POP), int(POP["aki_any"].sum()), POP["bcat"].value_counts().sort_index().to_dict()))
POP.to_csv(POPCSV, index=False)
log("  analysis table written: _v14_pop.csv")


def cOR(d, label, extra_cov=None):
    covs = COV + (extra_cov or [])
    X = d[["aki_any"] + covs].astype(float)
    try:
        om = OrderedModel(d["bcat"].astype(int), X, distr="logit").fit(
            method="bfgs", disp=False, maxiter=800)
    except Exception as e:
        log("  %-52s failed: %s" % (label, str(e)[:60]))
        return None
    b = om.params["aki_any"]
    lo, hi = om.conf_int().loc["aki_any"]
    log("  %-52s n=%3d  cOR %.2f (%.2f-%.2f)  p=%.4g"
        % (label, len(d), np.exp(b), np.exp(lo), np.exp(hi), om.pvalues["aki_any"]))
    return {"n": int(len(d)), "cOR": float(np.exp(b)), "lo": float(np.exp(lo)),
            "hi": float(np.exp(hi)), "p": float(om.pvalues["aki_any"])}


# ---------------------------------------------------------------- R1
log("")
log("=" * 78)
log("R1. Informative denominator")
log("=" * 78)
g1, g0 = POP[POP["aki_any"] == 1], POP[POP["aki_any"] == 0]
for lab, g in (("AKI", g1), ("no AKI", g0)):
    log("  %-7s n=%3d | assessments median %2.0f (IQR %.0f-%.0f) | freq/24h median %.2f | mean %.2f"
        % (lab, len(g), g["n_assess"].median(), g["n_assess"].quantile(.25),
           g["n_assess"].quantile(.75), g["freq"].median(), g["freq"].mean()))
mw = sps.mannwhitneyu(g1["n_assess"], g0["n_assess"], alternative="two-sided")
log("  assessment count: Mann-Whitney p=%.4f" % mw.pvalue)
log("  positive records: AKI median %.0f vs no-AKI median %.0f"
    % (g1["n_pos"].median(), g0["n_pos"].median()))
log("")
log("  burden gradient by assessment-count stratum:")
ter = np.quantile(POP["n_assess"], [1 / 3, 2 / 3])
POP["stratum"] = np.where(POP["n_assess"] <= ter[0], "low (1-%d)" % int(ter[0]),
                          np.where(POP["n_assess"] <= ter[1],
                                   "mid (%d-%d)" % (int(ter[0]) + 1, int(ter[1])),
                                   "high (>=%d)" % (int(ter[1]) + 1)))
for k, g in POP.groupby("stratum"):
    log("    %-14s n=%3d | AKI %3d | median burden AKI %.2f vs no %.2f"
        % (k, len(g), int(g["aki_any"].sum()),
           g[g["aki_any"] == 1]["burden"].median() if (g["aki_any"] == 1).any() else np.nan,
           g[g["aki_any"] == 0]["burden"].median() if (g["aki_any"] == 0).any() else np.nan))
    r = cOR(g, "      cOR within " + k)
    RES.setdefault("R1_strata", {})[k] = r
log("")
r_adj = cOR(POP, "cOR adjusted for assessment count", extra_cov=["n_assess"])
POP["log_n"] = np.log(POP["n_assess"])
X = POP[["aki_any"] + COV + ["log_n"]].astype(float)
om = OrderedModel(POP["bcat"], X, distr="logit").fit(method="bfgs", disp=False, maxiter=800)
b = om.params["aki_any"]; lo, hi = om.conf_int().loc["aki_any"]
log("  %-52s n=%3d  cOR %.2f (%.2f-%.2f)  p=%.4g"
    % ("cOR adjusted for log(assessment count)", len(POP), np.exp(b), np.exp(lo),
       np.exp(hi), om.pvalues["aki_any"]))
RES["R1_adj_count"] = r_adj
RES["R1_adj_logcount"] = {"n": len(POP), "cOR": float(np.exp(b)), "lo": float(np.exp(lo)),
                          "hi": float(np.exp(hi)), "p": float(om.pvalues["aki_any"])}
r_ge3 = cOR(POP[POP["n_assess"] >= 3], "cOR restricted to >=3 assessments")
RES["R1_ge3"] = r_ge3

# ---------------------------------------------------------------- R2
log("")
log("=" * 78)
log("R2. 48 h landmark -- exposure must precede every contributing assessment")
log("=" * 78)
LM = 48.0
after = ass[ass["h"] > LM].groupby("stay_id").agg(n_assess_after=("p", "size"),
                                                  n_pos_after=("p", "sum")).reset_index()
L = POP.merge(after, on="stay_id", how="left")
L["n_assess_after"] = L["n_assess_after"].fillna(0).astype(int)
L["n_pos_after"] = L["n_pos_after"].fillna(0).astype(int)
L = L[L["t_end"] > LM].copy()
log("  stays alive and still in ICU at 48 h: %d" % len(L))
L = L[L["n_assess_after"] > 0].copy()
log("  with >=1 CAM-ICU assessment after 48 h: %d | AKI within 48 h: %d"
    % (len(L), int((L["t_aki"].notna() & (L["t_aki"] <= LM)).sum())))
L["aki48"] = (L["t_aki"].notna() & (L["t_aki"] <= LM)).astype(int)
L["burden_after"] = L["n_pos_after"] / L["n_assess_after"]
L["bcat_after"] = L["burden_after"].apply(cat_of)
log("  burden after the landmark: median %.2f (AKI48 %.2f, no %.2f)"
    % (L["burden_after"].median(),
       L[L["aki48"] == 1]["burden_after"].median(),
       L[L["aki48"] == 0]["burden_after"].median()))
log("  category distribution after landmark: "
    + str(L["bcat_after"].value_counts().sort_index().to_dict()))


def cOR_land(d, label):
    d = d.dropna(subset=["bcat_after"])
    X = d[["aki48"] + COV].astype(float)
    try:
        om = OrderedModel(d["bcat_after"].astype(int), X, distr="logit").fit(
            method="bfgs", disp=False, maxiter=800)
    except Exception as e:
        log("  %-52s failed: %s" % (label, str(e)[:60]))
        return None
    b = om.params["aki48"]; lo, hi = om.conf_int().loc["aki48"]
    log("  %-52s n=%3d  cOR %.2f (%.2f-%.2f)  p=%.4g"
        % (label, len(d), np.exp(b), np.exp(lo), np.exp(hi), om.pvalues["aki48"]))
    return {"n": int(len(d)), "cOR": float(np.exp(b)), "lo": float(np.exp(lo)),
            "hi": float(np.exp(hi)), "p": float(om.pvalues["aki48"])}


Lk = L.dropna(subset=["bcat_after"]).copy()
log("")
r_lm = cOR_land(Lk, "landmark main (AKI <=48 h vs no AKI <=48 h)")
RES["R2_landmark"] = r_lm
Lk2 = Lk[~((Lk["aki48"] == 0) & (Lk["t_aki"].notna()) & (Lk["t_aki"] > LM))].copy()
log("  sensitivity: excluding %d controls with AKI after 48 h -> n=%d"
    % (len(Lk) - len(Lk2), len(Lk2)))
r_lm2 = cOR_land(Lk2, "landmark, late-AKI controls removed")
RES["R2_landmark_strict"] = r_lm2

log("")
log("  R1 x R2 cross: does the denominator still drive the landmark estimate?")
Lk["log_nafter"] = np.log(Lk["n_assess_after"])
for lab, cov_extra in (("adjust for assessment count after landmark", ["n_assess_after"]),
                       ("adjust for log assessment count after landmark", ["log_nafter"])):
    Xl = Lk[["aki48"] + COV + cov_extra].astype(float)
    try:
        oml = OrderedModel(Lk["bcat_after"].astype(int), Xl, distr="logit").fit(
            method="bfgs", disp=False, maxiter=800)
        b = oml.params["aki48"]; lo, hi = oml.conf_int().loc["aki48"]
        log("  %-52s n=%3d  cOR %.2f (%.2f-%.2f)  p=%.4g"
            % (lab, len(Lk), np.exp(b), np.exp(lo), np.exp(hi), oml.pvalues["aki48"]))
        RES.setdefault("R2_adjusted", {})[lab] = {
            "n": int(len(Lk)), "cOR": float(np.exp(b)), "lo": float(np.exp(lo)),
            "hi": float(np.exp(hi)), "p": float(oml.pvalues["aki48"])}
    except Exception as e:
        log("  %-52s failed: %s" % (lab, str(e)[:60]))
Lk3 = Lk[Lk["n_assess_after"] >= 3].copy()
r_lm3 = cOR_land(Lk3, "landmark restricted to >=3 assessments after 48 h")
RES["R2_ge3"] = r_lm3

# ---------------------------------------------------------------- R3
log("")
log("=" * 78)
log("R3. Proportional-odds assumption")
log("=" * 78)
POP["bcat"] = POP["bcat"].astype(int)
cuts = {}
for k in (1, 2, 3):
    y = (POP["bcat"] >= k).astype(int)
    Xk = sm.add_constant(POP[["aki_any"] + COV].astype(float))
    try:
        mm = sm.Logit(y, Xk).fit(disp=0)
        b = mm.params["aki_any"]
        ci = mm.conf_int().loc["aki_any"]
        cuts[k] = {"coef": float(b), "OR": float(np.exp(b)),
                   "lo": float(np.exp(ci[0])), "hi": float(np.exp(ci[1])),
                   "p": float(mm.pvalues["aki_any"])}
        log("  cut-point >=%d : log OR %.3f (OR %.2f, %.2f-%.2f), p=%.4g"
            % (k, b, np.exp(b), np.exp(ci[0]), np.exp(ci[1]), mm.pvalues["aki_any"]))
    except Exception as e:
        log("  cut-point >=%d failed: %s" % (k, str(e)[:60]))
RES["R3_cutpoints"] = {str(k): v for k, v in cuts.items()}
if len(cuts) >= 2:
    vals = [v["coef"] for v in cuts.values()]
    spread = max(vals) - min(vals)
    log("  log-scale spread across cut-points: %.3f  (|spread| < 0.4 supports proportional odds)"
        % spread)
    RES["R3_spread"] = float(spread)

log("")
log("  multinomial model (category 0 as reference, no PO assumption):")
Xm = sm.add_constant(POP[["aki_any"] + COV].astype(float))
try:
    mn = MNLogit(POP["bcat"], Xm).fit(disp=0, maxiter=800)
    names = list(Xm.columns)
    j = names.index("aki_any")
    P = np.atleast_2d(np.asarray(mn.params, dtype=float))
    if P.shape[0] != len(names):
        P = P.T
    S = np.atleast_2d(np.asarray(mn.bse, dtype=float))
    if S.shape[0] != len(names):
        S = S.T
    classes = sorted(POP["bcat"].unique())[1:]
    for i, cls in enumerate(classes[:P.shape[1]]):
        b = float(P[j, i])
        se = float(S[j, i])
        pv = float(2 * (1 - sps.norm.cdf(abs(b / se))))
        log("    %d vs 0: OR %.2f (%.2f-%.2f), p=%.4g"
            % (cls, np.exp(b), np.exp(b - 1.96 * se), np.exp(b + 1.96 * se), pv))
        RES.setdefault("R3_multinomial", {})["%d_vs_0" % cls] = {
            "OR": float(np.exp(b)), "lo": float(np.exp(b - 1.96 * se)),
            "hi": float(np.exp(b + 1.96 * se)), "p": pv}
except Exception as e:
    log("    multinomial failed: %s" % str(e)[:90])

con.close()
with io.open(JSON, "w", encoding="utf-8") as f:
    json.dump(RES, f, indent=2, ensure_ascii=False, default=float)
log("")
log("done. results_v14b.json written.")
