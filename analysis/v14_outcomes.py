# -*- coding: utf-8 -*-
"""
v14_outcomes.py -- analysis plan v14, parts A (mediation), B (recurrent episodes),
C (burden), D (cause-specific, competing risk deferred to R).

All specifications are those frozen in output_nephro/analysis_plan_v14.md.
Nothing here may be replaced after seeing a result; infeasible specifications
are reported as infeasible.

Run:  python analysis/v14_outcomes.py
Out:  output_nephro/_v14_outcomes.txt, output_nephro/results_v14.json,
      output_nephro/_v14_competing_input.csv (for the R Fine-Gray step)
"""
import io
import json
import os
import subprocess
import sys
import time

import numpy as np
import pandas as pd

BASE = os.environ.get("SLECI_BASE", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
OUT = os.path.join(BASE, "output_nephro")
DATA = os.path.join(BASE, "data")
REPORT = os.path.join(OUT, "_v14_outcomes.txt")
JSON = os.path.join(OUT, "results_v14.json")

PG_CTL = os.environ.get("SLECI_PGCTL", r"C:\Program Files\PostgreSQL\18\bin\pg_ctl.exe")
PG_DATA = os.environ.get("SLECI_PGDATA", r"C:\Program Files\PostgreSQL\18\data")
PG_LOG = os.path.join(PG_DATA, "log", "v14_outcomes.log")
CONN = dict(host=os.environ.get("SLECI_DB_HOST", "127.0.0.1"),
            port=int(os.environ.get("SLECI_DB_PORT", "5432")),
            user=os.environ.get("SLECI_DB_USER", "postgres"),
            password=os.environ.get("SLECI_PGPASSWORD", ""),
            dbname=os.environ.get("SLECI_DBNAME", "mimiciv"), connect_timeout=10)

RNG = np.random.default_rng(20261209)
buf = []
RES = {}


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
    log("aborting: database unavailable")
    sys.exit(1)

import psycopg2
import statsmodels.formula.api as smf
from statsmodels.duration.hazard_regression import PHReg

con = psycopg2.connect(**CONN)
cur = con.cursor()
cur.execute("SET statement_timeout = '900s'")

COV = ["age", "female", "charlson_norheum", "lupus_nephritis", "renal_disease", "diabetes"]
df = pd.read_csv(os.path.join(DATA, "mimiciv_sle.csv"))
assert len(df) == 550
ids = df["stay_id"].astype("int64").tolist()
hadms = df["hadm_id"].astype("int64").tolist()

# ------------------------------------------------------------------ rebuild cohort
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
cam_ass = cam[cam["v"].isin(["positive", "negative"])]
cam_pos = cam[cam["v"] == "positive"]

t_pos = cam_pos.groupby("stay_id")["h"].min().rename("t_pos")
n_ass = cam_ass.groupby("stay_id").size().rename("n_assess")
n_pos = cam_pos.groupby("stay_id").size().rename("n_pos_rec")
t_last = cam_ass.groupby("stay_id")["h"].max().rename("t_last_assess")

# mediators: first occurrence inside the ICU window
med_t = {}
for tab, name, tcol in [("mimiciv_derived.vasoactive_agent", "vaso", "starttime"),
                        ("mimiciv_derived.ventilation", "vent", "starttime"),
                        ("mimiciv_derived.sepsis3", "sepsis", "suspected_infection_time")]:
    d = pd.read_sql("SELECT stay_id, %s AS t FROM %s WHERE stay_id = ANY(%%s)"
                    % (tcol, tab), con, params=(ids,))
    d["t"] = pd.to_datetime(d["t"], errors="coerce")
    d = d.dropna(subset=["t"]).merge(icu[["stay_id", "intime"]], on="stay_id", how="left")
    d["h"] = (d["t"] - d["intime"]).dt.total_seconds() / 3600.0
    med_t[name] = d.groupby("stay_id")["h"].min()

adm = pd.read_sql("""SELECT hadm_id, deathtime FROM mimiciv_hosp.admissions
                     WHERE hadm_id = ANY(%s)""", con, params=(hadms,))
adm["deathtime"] = pd.to_datetime(adm["deathtime"])

m = (df.merge(icu[["stay_id", "intime", "outtime", "t_end"]], on="stay_id", how="left")
       .merge(adm, on="hadm_id", how="left")
       .merge(t_aki, on="stay_id", how="left")
       .merge(pre_aki, on="stay_id", how="left")
       .merge(t_pos, on="stay_id", how="left")
       .merge(n_ass, on="stay_id", how="left")
       .merge(n_pos, on="stay_id", how="left")
       .merge(t_last, on="stay_id", how="left"))
for k, v in med_t.items():
    m = m.merge(v.rename("t_" + k), on="stay_id", how="left")

m["pre_aki"] = m["n_pre"].notna().astype(int)
m["n_assess"] = m["n_assess"].fillna(0).astype(int)
m["assessable"] = (m["n_assess"] > 0).astype(int)
m["t_death_icu"] = np.where(
    m["deathtime"].notna() & (m["deathtime"] >= m["intime"]) & (m["deathtime"] <= m["outtime"]),
    (m["deathtime"] - m["intime"]).dt.total_seconds() / 3600.0, np.nan)

POP = m[(m["assessable"] == 1) & (m["pre_aki"] == 0)].copy()
POP = POP[(POP["t_aki"].isna()) | (POP["t_aki"] > 0)].copy()
POP = POP.dropna(subset=COV).reset_index(drop=True)

log("=" * 78)
log("v14 outcomes -- cohort rebuilt to match v13")
log("=" * 78)
log("  base population: %d stays | delirium %d | ICU AKI %d | ICU death %d"
    % (len(POP), int(POP["t_pos"].notna().sum()), int(POP["t_aki"].notna().sum()),
       int(POP["t_death_icu"].notna().sum())))


# ------------------------------------------------------------------ generic TV Cox
def build_rows(d, expos, t_out, t_censor, covs=COV):
    rows = []
    for _, r in d.iterrows():
        cand = [x for x in (r[t_out], r[t_censor]) if pd.notna(x) and np.isfinite(x)]
        if not cand:
            continue
        end = min(cand)
        if end <= 0:
            continue
        ev_t = r[t_out] if pd.notna(r[t_out]) else np.inf
        et = {}
        for e in expos:
            v = r[e]
            et[e] = max(float(v), 0.0) if (pd.notna(v) and np.isfinite(v)) else np.inf
        cuts = sorted(set([0.0, end] + [t for t in et.values() if 0 < t < end]))
        for i in range(len(cuts) - 1):
            a, b = cuts[i], cuts[i + 1]
            if b <= a:
                continue
            st = {e: (1 if et[e] <= a else 0) for e in expos}
            ev = 1 if (ev_t > a and ev_t <= b) else 0
            rows.append({"entry": a, "stop": b, "event": ev, **st,
                         **{c: r[c] for c in covs}, "sid": int(r["stay_id"])})
    return pd.DataFrame(rows)


def fit_tv(d, expos, t_out, t_censor, label="", quiet=False):
    e = build_rows(d, expos, t_out, t_censor)
    if e.empty or e["event"].sum() < 5 or any(e[x].nunique() < 2 for x in expos):
        if not quiet:
            log("  %-46s infeasible (events=%d)"
                % (label, int(e["event"].sum()) if len(e) else 0))
        return None
    e = e[e["stop"] > e["entry"]]
    X = e[expos + COV].astype(float).values
    ph = PHReg(e["stop"].values, X, status=e["event"].values,
               entry=e["entry"].values, ties="efron").fit()
    out = {}
    for i, x in enumerate(expos):
        hr = float(np.exp(ph.params[i]))
        lo, hi = np.exp(ph.conf_int()[i])
        out[x] = {"HR": hr, "lo": float(lo), "hi": float(hi), "p": float(ph.pvalues[i])}
        if not quiet:
            log("  %-46s n=%d events=%d  %s HR=%.2f (%.2f-%.2f) p=%.4f"
                % (label, len(d), int(e["event"].sum()), x, hr, float(lo), float(hi),
                   float(ph.pvalues[i])))
    out["_events"] = int(e["event"].sum())
    return out


# ================================================================== A
log("")
log("=" * 78)
log("A. Mediation -- feasibility first (plan A requires AKI -> mediator -> delirium)")
log("=" * 78)

have_aki = POP["t_aki"].notna()
log("  among %d stays with ICU AKI, mediator timing relative to AKI onset:" % int(have_aki.sum()))
med_timing = {}
for k in ("vaso", "vent", "sepsis"):
    col = "t_" + k
    both = POP[have_aki & POP[col].notna()]
    lag = (both[col] - both["t_aki"]).values
    n_pre = int((lag < 0).sum())
    n_0_24 = int(((lag >= 0) & (lag <= 24)).sum())
    n_gt24 = int((lag > 24).sum())
    med_timing[k] = {"both": int(len(both)), "pre": n_pre, "post24": n_0_24, "post_gt24": n_gt24}
    log("    %-7s both=%3d | before AKI %3d (%.0f%%) | 0-24h after %3d | >24h after %3d"
        % (k, len(both), n_pre, 100.0 * n_pre / max(len(both), 1), n_0_24, n_gt24))
RES["mediator_timing"] = med_timing

log("")
log("  -> a mediator that could carry the effect must follow the exposure. Only the")
log("     0-24 h column qualifies, and it holds %d / %d / %d stays respectively."
    % (med_timing["vaso"]["post24"], med_timing["vent"]["post24"],
       med_timing["sepsis"]["post24"]))

n_med_post = int(sum(1 for _, r in POP[have_aki].iterrows()
                     for k in ("vaso", "vent", "sepsis")
                     if pd.notna(r["t_" + k]) and 0 <= (r["t_" + k] - r["t_aki"]) <= 24))
log("  stays with any mediator newly arising 0-24 h after AKI: %d" % n_med_post)

log("")
log("  A.2 difference method on the v13 ladder (total vs direct, same 326 stays)")
TE = fit_tv(POP, ["t_aki"], "t_pos", "t_last_assess", "TE  KDIGO composite, 6 covariates")
DE3 = fit_tv(POP, ["t_aki", "t_vaso", "t_vent", "t_sepsis"], "t_pos", "t_last_assess",
             "DE  + vasopressor, ventilation, sepsis (time-varying)")

if TE and DE3:
    ln_te, ln_de = np.log(TE["t_aki"]["HR"]), np.log(DE3["t_aki"]["HR"])
    pm = (ln_te - ln_de) / ln_te if ln_te != 0 else np.nan
    log("  point estimate: ln TE=%.3f  ln DE=%.3f  PM=%.1f%%" % (ln_te, ln_de, 100 * pm))
    RES["difference_method"] = {"hr_te": TE["t_aki"]["HR"], "hr_de": DE3["t_aki"]["HR"],
                                "pm": float(pm)}

    n_boot = 300
    log("  bootstrap (%d replays, stays resampled) ..." % n_boot)
    t0 = time.time()
    bs = []
    n = len(POP)
    for b in range(n_boot):
        d = POP.iloc[RNG.integers(0, n, n)].reset_index(drop=True)
        r1 = fit_tv(d, ["t_aki"], "t_pos", "t_last_assess", quiet=True)
        r3 = fit_tv(d, ["t_aki", "t_vaso", "t_vent", "t_sepsis"], "t_pos", "t_last_assess",
                    quiet=True)
        if r1 and r3 and r1["t_aki"]["HR"] > 0 and r3["t_aki"]["HR"] > 0:
            lt, ld = np.log(r1["t_aki"]["HR"]), np.log(r3["t_aki"]["HR"])
            if lt != 0:
                bs.append((lt - ld) / lt)
    bs = np.array(bs)
    if len(bs) >= 50:
        lo, hi = np.percentile(bs, [2.5, 97.5])
        log("  bootstrap PM: %.1f%% (95%% CI %.1f%% to %.1f%%), successful replays %d/%d, %.0f s"
            % (100 * pm, 100 * lo, 100 * hi, len(bs), n_boot, time.time() - t0))
        RES["difference_method"]["pm_lo"] = float(lo)
        RES["difference_method"]["pm_hi"] = float(hi)
        RES["difference_method"]["n_boot"] = int(len(bs))
    else:
        log("  bootstrap failed: only %d usable replays" % len(bs))

# ================================================================== B
log("")
log("=" * 78)
log("B. Recurrent delirium episodes (24 h rule, Andersen-Gill counting process)")
log("=" * 78)

epi = {}
for sid, g in cam_pos.sort_values("charttime").groupby("stay_id"):
    t = np.sort(g["h"].values)
    eps = [t[0]]
    for i in range(1, len(t)):
        if t[i] - t[i - 1] >= 24.0:
            eps.append(t[i])
    epi[int(sid)] = eps

POP["n_epi"] = POP["stay_id"].map(lambda s: len(epi.get(int(s), [])))
POP["n_epi"] = POP["n_epi"].fillna(0).astype(int)
log("  episodes inside the base population: total %d over %d stays with >=1 episode"
    % (int(POP["n_epi"].sum()), int((POP["n_epi"] > 0).sum())))
log("  distribution: " + str(POP.loc[POP["n_epi"] > 0, "n_epi"].value_counts()
                             .sort_index().to_dict()))
log("  first-episode stays %d -> all episodes %d (%.2fx)"
    % (int(POP["t_pos"].notna().sum()), int(POP["n_epi"].sum()),
       POP["n_epi"].sum() / max(POP["t_pos"].notna().sum(), 1)))

# counting-process rows: each interval ends at an episode or at censoring
rows = []
for _, r in POP.iterrows():
    sid = int(r["stay_id"])
    censor = r["t_last_assess"]
    if pd.isna(censor) or censor <= 0:
        continue
    eps = [t for t in epi.get(sid, []) if 0 < t <= censor]
    bounds = [0.0] + eps + [float(censor)]
    t_ak = r["t_aki"] if pd.notna(r["t_aki"]) else np.inf
    for i in range(len(bounds) - 1):
        a, b = bounds[i], bounds[i + 1]
        if b <= a:
            continue
        ev = 1 if i < len(eps) else 0
        cuts = sorted(set([a, b] + ([t_ak] if a < t_ak < b else [])))
        for j in range(len(cuts) - 1):
            aa, bb = cuts[j], cuts[j + 1]
            if bb <= aa:
                continue
            ev_j = ev if j == len(cuts) - 2 else 0
            rows.append({"id": sid, "start": aa, "stop": bb, "event": ev_j,
                         "expo": 1 if t_ak <= aa else 0,
                         **{c: r[c] for c in COV}})
AG = pd.DataFrame(rows)
log("  counting-process rows: %d | episodes %d | exposed intervals %d"
    % (len(AG), int(AG["event"].sum()), int((AG["expo"] == 1).sum())))

if AG["event"].sum() >= 20 and AG["expo"].nunique() > 1:
    from lifelines import CoxTimeVaryingFitter

    def fit_ag(blocks, renumber=False):
        d = pd.concat(blocks, ignore_index=True)
        if renumber:
            d["uid"] = np.repeat(np.arange(len(blocks)), [len(b) for b in blocks])
            idc = "uid"
        else:
            idc = "id"
        d["event"] = d["event"].astype(int)
        ctv = CoxTimeVaryingFitter()
        ctv.fit(d, id_col=idc, start_col="start", stop_col="stop",
                event_col="event", show_progress=False)
        return ctv

    blocks = [g for _, g in AG.groupby("id", sort=False)]
    ctv = fit_ag(blocks, renumber=False)
    hr = float(np.exp(ctv.params_["expo"]))
    log("  Andersen-Gill point estimate: HR=%.2f (model SE %.2f-%.2f), episodes=%d, rows=%d"
        % (hr, float(np.exp(ctv.confidence_intervals_.loc["expo"].iloc[0])),
           float(np.exp(ctv.confidence_intervals_.loc["expo"].iloc[1])),
           int(AG["event"].sum()), len(AG)))

    n_boot = 300
    log("  cluster bootstrap over stays (%d replays) ..." % n_boot)
    t0 = time.time()
    bsh = []
    nb = len(blocks)
    for b in range(n_boot):
        idx = RNG.integers(0, nb, nb)
        sub = [blocks[i] for i in idx]
        try:
            m2 = fit_ag(sub, renumber=True)
            bsh.append(float(np.exp(m2.params_["expo"])))
        except Exception:
            continue
    bsh = np.array(bsh)
    if len(bsh) >= 100:
        lo, hi = np.percentile(bsh, [2.5, 97.5])
        log("  Andersen-Gill, stay-cluster bootstrap: HR=%.2f (%.2f-%.2f), replays %d/%d, %.0f s"
            % (hr, lo, hi, len(bsh), n_boot, time.time() - t0))
        RES["recurrent"] = {"HR": hr, "lo": float(lo), "hi": float(hi),
                            "episodes": int(AG["event"].sum()), "rows": len(AG),
                            "n_boot": int(len(bsh)), "ci": "stay-cluster bootstrap"}
    else:
        log("  bootstrap failed: %d usable replays" % len(bsh))
        RES["recurrent"] = {"HR": hr, "episodes": int(AG["event"].sum()), "rows": len(AG),
                            "ci": "model SE only"}
else:
    log("  infeasible: too few episodes or no exposed variation")

# ================================================================== C
log("")
log("=" * 78)
log("C. Delirium burden (positive fraction of CAM-ICU assessments)")
log("=" * 78)
POP["n_pos_rec"] = POP["n_pos_rec"].fillna(0).astype(int)
POP["burden"] = POP["n_pos_rec"] / POP["n_assess"].replace(0, np.nan)
POP["aki_any"] = POP["t_aki"].notna().astype(int)


def burden_cat(f):
    if pd.isna(f):
        return np.nan
    if f == 0:
        return 0
    if f <= 0.24:
        return 1
    if f < 0.5:
        return 2
    return 3


POP["bcat"] = POP["burden"].apply(burden_cat)
log("  burden category distribution (base population): "
    + str(POP["bcat"].value_counts().sort_index().to_dict()))
log("  median burden %.2f, IQR %.2f-%.2f" % (POP["burden"].median(),
                                             POP["burden"].quantile(.25),
                                             POP["burden"].quantile(.75)))

dc = POP.dropna(subset=["bcat"]).copy()
dc["bcat"] = dc["bcat"].astype(int)
if dc["bcat"].nunique() >= 3:
    from statsmodels.miscmodels.ordinal_model import OrderedModel
    Xc = dc[["aki_any"] + COV].astype(float)
    om = OrderedModel(dc["bcat"], Xc, distr="logit").fit(method="bfgs", disp=False,
                                                         maxiter=500)
    b = om.params["aki_any"]
    lo, hi = om.conf_int().loc["aki_any"]
    log("  proportional-odds: cumulative OR per burden step = %.2f (%.2f-%.2f), p=%.4f, n=%d"
        % (np.exp(b), np.exp(lo), np.exp(hi), om.pvalues["aki_any"], len(dc)))
    RES["burden"] = {"cOR": float(np.exp(b)), "lo": float(np.exp(lo)), "hi": float(np.exp(hi)),
                     "p": float(om.pvalues["aki_any"]), "n": int(len(dc))}

    # observed burden by AKI status, for the table
    log("  burden by AKI status:")
    for k, g in dc.groupby("aki_any"):
        log("    AKI=%d: n=%d, median %.2f, mean %.2f, >=50%% %d"
            % (k, len(g), g["burden"].median(), g["burden"].mean(),
               int((g["bcat"] == 3).sum())))
    RES["burden_by_aki"] = {int(k): {"n": int(len(g)), "median": float(g["burden"].median()),
                                     "mean": float(g["burden"].mean()),
                                     "ge50": int((g["bcat"] == 3).sum())}
                            for k, g in dc.groupby("aki_any")}
else:
    log("  infeasible: fewer than 3 burden categories")

# ================================================================== D
log("")
log("=" * 78)
log("D. Competing risk: death in ICU")
log("=" * 78)
log("  ICU deaths in the base population: %d" % int(POP["t_death_icu"].notna().sum()))

PD = POP.copy()
PD["censor_cs"] = PD[["t_last_assess", "t_death_icu"]].min(axis=1)
csz = fit_tv(PD, ["t_aki"], "t_pos", "censor_cs",
             "cause-specific (death censored at death)")
if csz:
    RES["cause_specific"] = csz["t_aki"]

out = PD[["stay_id", "t_pos", "t_last_assess", "t_death_icu", "t_aki", "aki_any"] + COV].copy()
out.to_csv(os.path.join(OUT, "_v14_competing_input.csv"), index=False)
log("  competing-risk input written: _v14_competing_input.csv (%d rows)" % len(out))

con.close()

with io.open(JSON, "w", encoding="utf-8") as f:
    json.dump(RES, f, indent=2, ensure_ascii=False, default=float)

log("")
log("=" * 78)
log("done. results_v14.json written.")
log("=" * 78)
