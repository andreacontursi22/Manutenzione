"""
feature_extraction_rul.py  -  PHME 2026: tabella unica e causale di feature per la stima RUL.

Input : BASE_DIR/Train/Train_k/*Closing*.csv (+ *RUL*.csv)   BASE_DIR/Test/Test_k/*Closing*.csv
Output: OUT_DIR/features_cycle.(parquet|csv.gz)  tabella ciclo-per-ciclo, TUTTI i cicli (no campionamento 1:5)
        OUT_DIR/betas_regime.json                beta di detrending pooled sul solo Train
        OUT_DIR/run_table.csv                    una riga per run (regime, cluster VBUS, n_cicli) per GroupKFold

Causalita' (zero leakage): ogni feature al ciclo t usa solo cicli <= t.
- baseline = mediana expanding per i primi K cicli validi, poi mediana fissa dei primi K
- beta_regime stimati SOLO su Train (primi BETA_K cicli di ogni run), riusati identici sul Test
- rolling = finestre all'indietro
- le colonne 'rul' e 'eol_frac' sono TARGET/analisi: mai usarle come feature
"""
import json
import os
import re
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

# ================== CONFIG (come in thermal_analysis_v3.py) ==================
_SCRIPT_DIR = Path(__file__).resolve().parent
_LOCAL_DATA = _SCRIPT_DIR / "DATA_Challenge-PHME-2026"
_FALLBACK_DATA = Path(r"C:\Users\contu\Desktop\MAGISTRALE\Manutenzione\DATA_Challenge-PHME-2026")
BASE_DIR = Path(os.environ["PHME_DATA_DIR"]) if "PHME_DATA_DIR" in os.environ else (
    _LOCAL_DATA if _LOCAL_DATA.is_dir() else _FALLBACK_DATA
)
OUT_DIR = _SCRIPT_DIR / "features_rul"
OUT_DIR.mkdir(parents=True, exist_ok=True)

K_CAUSAL = 20          # baseline iniziale causale (primi K cicli validi)
VEL_THR = None         # None = gap massimo sul solo Train (~3.91)
VBUS_THR = 0.12        # soglia cluster VBUS sag (basso 0.04-0.06 / alto 0.18-0.19)
ROLL_WIN = 30          # finestra rolling causale
BETA_K = 200           # cicli iniziali (solo Train) per stimare i beta di detrending; con K=20 dT e' quasi rumore
MAX_WORKERS = 4        # numero di processi paralleli

# indici colonna (16 colonne, ';', nessun header)
T, PREF, PFBK, VREF, VFBK, HALL, ENC, VBUS, MTEMP, IA, IB, IC, DTEMP, VA, VB, VC = range(16)
BASE_FEATS = ["i_rms", "v_rms", "p", "temp"]            # grandezze per cui si fa baseline/detrending
ROLL_FEATS = ["i_rms", "v_rms", "p", "vbus_sag", "max_pos_err", "r_I", "r_V", "r_P",
              "t_comm", "i_int_pre", "vel_peak_amp", "i_slope", "i_final"]


# --------------------------------------------------------------------------- feature intra-ciclo
def cycle_feats(a):
    """a: array (n_campioni, 16) di un ciclo Closing -> dict di feature scalari."""
    tt = a[:, T] - a[0, T]
    dt = float(np.median(np.diff(tt))) if len(tt) > 2 and np.median(np.diff(tt)) > 0 else 1 / 2000
    vref = np.abs(a[:, VREF])
    m = vref > 0.1                                        # maschera attiva |VEL_REF| > 0.1
    if m.sum() < 10:
        m[:] = True
    I = np.sqrt((a[:, [IA, IB, IC]] ** 2).sum(1))         # ||I(t)||_2
    V = np.sqrt((a[:, [VA, VB, VC]] ** 2).sum(1))
    P = (a[:, [IA, IB, IC]] * a[:, [VA, VB, VC]]).sum(1)
    vb = a[:, VBUS][m]

    f = {
        "vel_ref_max": vref.max(),
        "i_rms": np.sqrt((I[m] ** 2).mean()),
        "v_rms": np.sqrt((V[m] ** 2).mean()),
        "p": P[m].mean(),
        "temp": a[:, DTEMP].mean(),                       # DRV_PROT_TEMP: confondente termico, NON indice di usura
        "vbus_mean": vb.mean(),
        "vbus_sag": np.percentile(vb, 95) - vb.min(),     # allineato a thermal_analysis_v3 / eda_rul_bridge
        "max_pos_err": np.abs(a[:, PREF] - a[:, PFBK]).max(),
    }

    # --- Hall e picco di velocita' (regime Veloce)
    ch = np.flatnonzero(np.diff(a[:, HALL]) != 0)
    f["hall_start"], f["hall_end"] = a[0, HALL], a[-1, HALL]
    f["hall_transitions"] = len(ch)
    f["t_comm"] = tt[ch[0] + 1] if len(ch) else np.nan
    vf = np.abs(a[:, VFBK])
    amp = vf.max()
    f["vel_peak_amp"] = amp
    if amp > 1e-6:
        f["vel_peak_t"] = tt[vf.argmax()]
        f["vel_peak_w"] = (vf > 0.5 * amp).sum() * dt
    else:
        f["vel_peak_t"] = f["vel_peak_w"] = np.nan
    f["i_int_pre"] = (I[: ch[0] + 1].sum() * dt) if len(ch) else np.nan   # integrale corrente pre-commutazione

    # --- rampa di corrente (regime Lento)
    f["i_slope"] = np.polyfit(tt[m], I[m], 1)[0]
    f["i_final"] = I[m][-20:].mean()
    return f


def load_run(run_dir):
    """Ritorna DataFrame (una riga per ciclo Closing) con feature grezze e RUL se presente."""
    run_dir = Path(run_dir)
    files = {}
    for p in run_dir.glob("*Closing*.csv"):
        m = re.search(r"_(\d+)_Closing", p.name, re.I)
        files[int(m.group(1)) if m else len(files)] = p
    ids = sorted(files)
    rows = []
    for i in ids:
        a = pd.read_csv(files[i], sep=";", header=None, dtype=np.float32, engine="c").to_numpy().astype(np.float64)
        r = cycle_feats(a)
        r["cycle"] = i
        rows.append(r)
    df = pd.DataFrame(rows)

    rul_f = list(run_dir.glob("*RUL*.csv"))
    if rul_f:
        r = pd.read_csv(rul_f[0], header=None).iloc[:, 0].to_numpy()
        n = len(df)
        if len(r) == n:
            df["rul"] = r
        elif len(r) in (2 * n, 2 * n - 1):               # una riga per file: C,O,C,O,... (2n-1 se la run finisce con Closing)
            df["rul"] = r[::2]                           # i Closing sono le posizioni pari
        else:
            print(f"[WARN] {run_dir.name}: {len(r)} valori RUL vs {n} cicli Closing -> RUL non assegnata")
    return df


def _load(args):
    split, d = args
    df = load_run(d)
    df.insert(0, "run", d.name)
    df.insert(1, "split", split)
    print(f"{d.name}: {len(df)} cicli", flush=True)
    return df


# --------------------------------------------------------------------------- baseline causale e detrending
def causal_baseline(s, k):
    exp = s.expanding().median()
    fixed = s.iloc[:k].median()
    return exp.where(np.arange(len(s)) < k, fixed)


def add_baseline(df, k):
    """df: una run, gia' senza ciclo 1, ordinata. Aggiunge d_<feat> = feat - baseline causale."""
    for c in BASE_FEATS:
        df["d_" + c] = df[c] - causal_baseline(df[c].reset_index(drop=True), k).to_numpy()
    return df


def fit_betas(train_runs, k, skip_start=4, max_frac=0.15):
    """
    beta_regime pooled sul solo Train: pendenza sui livelli centrati (mediana)
    nei primi min(k, max_frac * N) cicli validi dopo skip_start (escl. transitorio di avvio
    e limitato su run corte per evitare confondimento con degrado precoce).
    """
    betas = {}
    for reg, g in train_runs.groupby("regime"):
        num = {"I": 0.0, "V": 0.0, "P": 0.0}
        den = 0.0
        for _, r in g.groupby("run"):
            n_end = min(k, max(K_CAUSAL, int(max_frac * len(r))))
            h = r.iloc[skip_start:n_end]
            if len(h) < 10:
                continue
            dT = (h["temp"] - h["temp"].median()).to_numpy()
            den += (dT ** 2).sum()
            for n, c in (("I", "i_rms"), ("V", "v_rms"), ("P", "p")):
                num[n] += (dT * (h[c] - h[c].median()).to_numpy()).sum()
        betas[reg] = {n: float(num[n] / den) if den > 0 else 0.0 for n in num}
    return betas


def add_residuals(df, betas):
    b = betas[df["regime"].iloc[0]]
    df["r_I"] = df["d_i_rms"] - b["I"] * df["d_temp"]
    df["r_V"] = df["d_v_rms"] - b["V"] * df["d_temp"]
    df["r_P"] = df["d_p"] - b["P"] * df["d_temp"]
    return df


def add_rolling(df, win):
    x = pd.Series(np.arange(len(df), dtype=float), index=df.index)
    for c in ROLL_FEATS:
        s = df[c]
        r = s.rolling(win, min_periods=5)
        df[f"{c}_mean"] = r.mean()
        df[f"{c}_std"] = r.std()
        df[f"{c}_slope"] = r.cov(x) / x.rolling(win, min_periods=5).var()
    return df


# --------------------------------------------------------------------------- main
def main():
    jobs = [(s, d) for s in ("Train", "Test") for d in sorted(BASE_DIR.joinpath(s).glob(f"{s}_*"),
            key=lambda p: int(re.findall(r"\d+", p.name)[-1]))]
    if not jobs:
        raise FileNotFoundError(f"Nessuna cartella run trovata in {BASE_DIR}")

    print(f"Avvio feature_extraction_rul su {len(jobs)} run (jobs={MAX_WORKERS})...")
    with Pool(MAX_WORKERS) as pool:
        runs = pool.map(_load, jobs)

    # esclusione ciclo 1 anomalo
    runs = [r.sort_values("cycle").iloc[1:].reset_index(drop=True) for r in runs]
    all_ = pd.concat(runs, ignore_index=True)

    # regime: VEL_REF max sui primi K cicli validi; soglia dal gap massimo sul SOLO Train
    rv = all_.groupby(["split", "run"]).apply(lambda g: g["vel_ref_max"].iloc[:K_CAUSAL].median(), include_groups=False)
    tr = np.sort(rv["Train"].to_numpy())
    gap = int(np.argmax(np.diff(tr)))
    thr = VEL_THR if VEL_THR is not None else float((tr[gap] + tr[gap + 1]) / 2)
    print(f"\nsoglia regime = {thr:.2f}")
    reg = {(s, r): ("Veloce" if v > thr else "Lento") for (s, r), v in rv.items()}
    all_["regime"] = [reg[(s, r)] for s, r in zip(all_["split"], all_["run"])]

    # baseline causale per run
    parts = []
    for (s, r), g in all_.groupby(["split", "run"], sort=False):
        parts.append(add_baseline(g.reset_index(drop=True), K_CAUSAL))
    all_ = pd.concat(parts, ignore_index=True)

    # beta pooled sul Train e residui r_I / r_V / r_P
    betas = fit_betas(all_[all_["split"] == "Train"], BETA_K)
    with open(OUT_DIR / "betas_regime.json", "w", encoding="utf-8") as f_out:
        json.dump(betas, f_out, indent=2)
    print("beta_regime:", json.dumps(betas))
    parts = [add_residuals(g.copy(), betas) for _, g in all_.groupby(["split", "run"], sort=False)]
    all_ = pd.concat(parts, ignore_index=True)

    # rolling causali
    all_ = pd.concat([add_rolling(g.copy(), ROLL_WIN) for _, g in all_.groupby(["split", "run"], sort=False)],
                     ignore_index=True)

    # metadati di run strettamente causali (vbus_cluster expanding su 1..K, poi fisso) + indici di analisi
    vbus_base = all_.groupby(["split", "run"], sort=False)["vbus_sag"].transform(
        lambda s: causal_baseline(s.reset_index(drop=True), K_CAUSAL).to_numpy()
    )
    all_["vbus_cluster"] = np.where(vbus_base > VBUS_THR, "alto", "basso")
    all_["strata"] = all_["regime"] + "_" + all_["vbus_cluster"]
    all_["n_cycles"] = all_.groupby(["split", "run"])["cycle"].transform("size")
    all_["pos_in_run"] = all_.groupby(["split", "run"]).cumcount() + 1
    all_["warmup"] = all_["pos_in_run"] <= K_CAUSAL          # baseline ancora in costruzione
    all_["eol_frac"] = all_["pos_in_run"] / all_["n_cycles"] # SOLO analisi (usa la lunghezza totale)

    run_table = (all_.groupby(["split", "run"])
                 .agg(regime=("regime", "first"), vbus_cluster=("vbus_cluster", "last"),
                      strata=("strata", "last"), n_cycles=("n_cycles", "first")).reset_index())
    run_table.to_csv(OUT_DIR / "run_table.csv", index=False)

    try:
        all_.to_parquet(OUT_DIR / "features_cycle.parquet", index=False)
        dest = "features_cycle.parquet"
    except Exception:
        all_.to_csv(OUT_DIR / "features_cycle.csv.gz", index=False)
        dest = "features_cycle.csv.gz"
    print(f"\nsalvato {dest} in {OUT_DIR}: {all_.shape[0]} righe x {all_.shape[1]} colonne")
    print(run_table.groupby(["split", "strata"]).size())


if __name__ == "__main__":
    main()
