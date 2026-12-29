from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
import re
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.optimize import curve_fit
from scipy.stats import pearsonr, t as student_t

# ================== CONFIG ==================
BASE_DIR = Path(r"C:\Users\contu\Desktop\MAGISTRALE\Manutenzione\DATA_Challenge-PHME-2026")
OUT_DIR = BASE_DIR.parent / "analisi_termica_magistrale_v3"
OUT_DIR.mkdir(parents=True, exist_ok=True)

SAMPLE_STEP = 5          # 1 ciclo ogni 5 per alta risoluzione e tempi rapidi
VEL_THRESH = 0.1         # maschera attiva |VEL_REF| > soglia
K_HEALTHY_FRAC = 0.15    # frazione iniziale sana SOLO per analisi offline (diversa da K=20 della pipeline causale)
MIN_HEALTHY_PTS = 15     # se len(ts) < 15, usa l'intera run (documentato in summary)
MAX_WORKERS = None       # None = tutti i core

FILE_RE = re.compile(r"^F_(\d+)_(\d+)_(Closing|Opening)\.csv$", re.IGNORECASE)
COLS = [
    "Time", "POS_REF", "POS_FBK", "VEL_REF", "VEL_FBK",
    "FBK_DIGHALL", "FBK_DIGENC1", "DRV_PROT_VBUS", "MOT_PROT_TEMP",
    "FBK_CUR_A", "FBK_CUR_B", "FBK_CUR_C", "DRV_PROT_TEMP",
    "FBK_VOL_A", "FBK_VOL_B", "FBK_VOL_C",
]

plt.rcParams.update({
    "figure.dpi": 150,
    "savefig.dpi": 300,
    "axes.grid": True,
    "grid.alpha": 0.3,
    "font.size": 9.5,
})


def _folder_sort_key(path: Path) -> tuple[int, str]:
    m = re.search(r"(\d+)$", path.name)
    return (int(m.group(1)), path.name) if m else (10**9, path.name)


def _list_closing_files(folder: Path) -> list[tuple[int, Path]]:
    out = []
    for f in folder.glob("F_*_*.csv"):
        if f.name.lower().endswith("_rul.csv"):
            continue
        m = FILE_RE.match(f.name)
        if m and m.group(3).lower() == "closing":
            out.append((int(m.group(2)), f))
    out.sort(key=lambda x: x[0])
    return out


def _rc_model(t: np.ndarray, t_inf: float, dt: float, tau: float) -> np.ndarray:
    """Modello termico del 1° ordine: T(t) = T_inf - dT * exp(-t / tau)."""
    return t_inf - dt * np.exp(-t / np.maximum(tau, 1e-6))


def _fit_thermal_tau(cycles: np.ndarray, temps: np.ndarray) -> tuple[float, float, float, float]:
    """Ritorna (T_inf, dT, tau, R2_fit). NaN se il fit non converge."""
    if len(cycles) < 12 or (np.max(temps) - np.min(temps)) < 0.2:
        return np.nan, np.nan, np.nan, np.nan

    t_norm = cycles - cycles[0]
    t_inf0 = float(np.percentile(temps, 95))
    t0 = float(np.percentile(temps[:5], 50))
    dt0 = max(t_inf0 - t0, 0.5)
    tau0 = float(max(10.0, 0.2 * t_norm[-1]))

    try:
        popt, _ = curve_fit(
            _rc_model, t_norm, temps,
            p0=[t_inf0, dt0, tau0],
            bounds=([temps.min() - 5, -5, 1.0], [temps.max() + 20, 50.0, t_norm[-1] * 5.0]),
            maxfev=5000,
        )
        y_hat = _rc_model(t_norm, *popt)
        ss_res = np.sum((temps - y_hat) ** 2)
        ss_tot = np.sum((temps - temps.mean()) ** 2)
        r2 = float(1.0 - ss_res / ss_tot) if ss_tot > 0 else np.nan
        return float(popt[0]), float(popt[1]), float(popt[2]), r2
    except Exception:
        return np.nan, np.nan, np.nan, np.nan


def _ols_with_ci(X: np.ndarray, y: np.ndarray, col_idx: int = 1) -> tuple[np.ndarray, float, float, float]:
    """OLS con IC 95% per il coefficiente `col_idx` (pinv per robustezza a collinearità)."""
    n, p = X.shape
    coef, _, _, _ = np.linalg.lstsq(X, y, rcond=None)
    yhat = X @ coef
    resid = y - yhat
    ss_res = float(np.sum(resid ** 2))
    ss_tot = float(np.sum((y - y.mean()) ** 2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else np.nan

    if n > p:
        s2 = ss_res / (n - p)
        cov = s2 * np.linalg.pinv(X.T @ X)
        se = float(np.sqrt(max(cov[col_idx, col_idx], 0.0)))
        t_crit = float(student_t.ppf(0.975, df=n - p))
        ci_half = t_crit * se
    else:
        ci_half = np.nan
    return coef, r2, float(coef[col_idx] - ci_half), float(coef[col_idx] + ci_half)


def _process_single_run(args: tuple[str, str, int]) -> tuple[dict, pd.DataFrame]:
    split, folder_str, step = args
    folder = Path(folder_str)
    closing = _list_closing_files(folder)
    if not closing:
        return {}, pd.DataFrame()

    sampled = closing[::step]
    if closing[-1] not in sampled:
        sampled.append(closing[-1])

    rows = []
    for seq, f_path in sampled:
        df = pd.read_csv(f_path, sep=";", header=None, names=COLS)
        vel_ref = df["VEL_REF"].to_numpy(dtype=np.float64)
        mask = np.abs(vel_ref) > VEL_THRESH
        if mask.sum() < 10:
            warnings.warn(f"[{folder.name}] mask attiva < 10 campioni al ciclo {seq}, fallback a tutti i campioni")
            mask = np.ones(len(df), dtype=bool)

        cur = df[["FBK_CUR_A", "FBK_CUR_B", "FBK_CUR_C"]].to_numpy(dtype=np.float64)
        vol = df[["FBK_VOL_A", "FBK_VOL_B", "FBK_VOL_C"]].to_numpy(dtype=np.float64)
        vbus = df["DRV_PROT_VBUS"].to_numpy(dtype=np.float64)
        temp = df["DRV_PROT_TEMP"].to_numpy(dtype=np.float64)
        pos_err = (df["POS_REF"] - df["POS_FBK"]).to_numpy(dtype=np.float64)

        cur_a = cur[mask]
        vol_a = vol[mask]
        vel_a = np.abs(vel_ref[mask])
        vbus_a = vbus[mask]

        i_norm_rms = float(np.sqrt(np.mean(np.sum(cur_a ** 2, axis=1))))
        v_norm_rms = float(np.sqrt(np.mean(np.sum(vol_a ** 2, axis=1))))
        p_active = float(np.mean(np.sum(vol_a * cur_a, axis=1)))
        r_eq_norm = float(p_active / (i_norm_rms ** 2 + 1e-9))

        vbus_nom = float(np.percentile(vbus_a, 95))
        vbus_sag_active = float(vbus_nom - np.min(vbus_a))
        i_peak_full_cycle = float(np.max(np.sqrt(np.sum(cur ** 2, axis=1))))

        rows.append({
            "split": split,
            "run_id": folder.name,
            "cycle_idx": seq,
            "temp_mean": float(np.mean(temp)),
            "vel_ref_abs_mean": float(np.mean(vel_a)),
            "vel_ref_max": float(np.max(np.abs(vel_ref))),
            "i_norm_rms": i_norm_rms,
            "v_norm_rms": v_norm_rms,
            "p_active": p_active,
            "r_eq_norm": r_eq_norm,
            "vbus_mean": float(np.mean(vbus_a)),
            "vbus_sag_active": vbus_sag_active,
            "i_peak_full_cycle": i_peak_full_cycle,
            "pos_err_abs_max": float(np.max(np.abs(pos_err))),
        })

    ts = pd.DataFrame(rows).sort_values("cycle_idx").reset_index(drop=True)
    vel_c1 = float(ts["vel_ref_max"].iloc[0])

    t_inf, dt_val, tau, r2_rc = _fit_thermal_tau(
        ts["cycle_idx"].to_numpy(dtype=float),
        ts["temp_mean"].to_numpy(dtype=float),
    )

    d_temp = ts["temp_mean"].diff().dropna()
    d_cur = ts["i_norm_rms"].diff().dropna()
    d_vol = ts["v_norm_rms"].diff().dropna()
    r_dt_di = float(d_temp.corr(d_cur)) if len(d_temp) > 5 else np.nan
    r_dt_dv = float(d_temp.corr(d_vol)) if len(d_temp) > 5 else np.nan

    n_h = min(max(MIN_HEALTHY_PTS, int(K_HEALTHY_FRAC * len(ts))), len(ts))
    sani = ts.iloc[:n_h]
    X_h = np.column_stack([np.ones(n_h), sani["temp_mean"], sani["vel_ref_abs_mean"]])
    coef_i, r2_i, b_ci_low, b_ci_high = _ols_with_ci(X_h, sani["i_norm_rms"].to_numpy(), col_idx=1)

    summary = {
        "split": split,
        "run_id": folder.name,
        "vel_ref_max_c1": vel_c1,
        "n_cycles": int(closing[-1][0]),
        "n_sampled": len(ts),
        "n_healthy_fit": n_h,
        "temp_start": float(ts["temp_mean"].iloc[0]),
        "temp_end": float(ts["temp_mean"].iloc[-1]),
        "temp_mean_run": float(ts["temp_mean"].mean()),
        "delta_temp": float(ts["temp_mean"].iloc[-1] - ts["temp_mean"].iloc[0]),
        "tau_cycles": tau,
        "t_inf": t_inf,
        "dt_rc_fit": dt_val,   # salvato direttamente dal curve_fit per evitare disallineamenti nel plot 1a
        "r2_rc_fit": r2_rc,
        "r_dt_di": r_dt_di,
        "r_dt_dv": r_dt_dv,
        "r2_i_healthy_fit": r2_i,
        "beta_temp_i": float(coef_i[1]),
        "beta_temp_i_ci95_low": b_ci_low,
        "beta_temp_i_ci95_high": b_ci_high,
        "r_vbus_sag_temp": float(ts["vbus_sag_active"].corr(ts["temp_mean"])),
    }
    return summary, ts


def _infer_velocity_threshold(vel_vals: np.ndarray) -> float:
    """Soglia tra i 2 regimi: punto medio del gap più ampio nei valori ordinati (solo Train)."""
    s = np.sort(vel_vals)
    if len(s) < 4:
        return 3.5
    gaps = np.diff(s)
    idx = int(np.argmax(gaps))
    return float(0.5 * (s[idx] + s[idx + 1]))


def plot_1_warmup_tau_diagnostica(summary_df: pd.DataFrame, all_ts: pd.DataFrame) -> None:
    tr_s = summary_df[(summary_df["split"] == "Train") & summary_df["r2_rc_fit"].notna()].copy()
    fig, axes = plt.subplots(2, 2, figsize=(13.2, 9.2))

    # 1a: Fit RC esemplificativo su un VERO warm-up (ΔT >= 4 °C eq., miglior R²) usando dt_rc_fit reale
    warmup_candidates = tr_s[(tr_s["delta_temp"] >= 4.0) & tr_s["dt_rc_fit"].notna()]
    if warmup_candidates.empty:
        warmup_candidates = tr_s[tr_s["delta_temp"] > 0]
    if not warmup_candidates.empty:
        best_row = warmup_candidates.sort_values("r2_rc_fit", ascending=False).iloc[0]
        ts = all_ts[(all_ts["split"] == "Train") & (all_ts["run_id"] == best_row["run_id"])]
        t_x = ts["cycle_idx"].to_numpy(dtype=float)
        t_y = ts["temp_mean"].to_numpy(dtype=float)
        y_fit = _rc_model(t_x - t_x[0], best_row["t_inf"], best_row["dt_rc_fit"], best_row["tau_cycles"])

        axes[0, 0].plot(t_x, t_y, ".", alpha=0.5, label="DRV_PROT_TEMP misurata")
        axes[0, 0].plot(
            t_x, y_fit, "r-", linewidth=2,
            label=f"Fit RC (τ={best_row['tau_cycles']:.0f}, R²={best_row['r2_rc_fit']:.2f})",
        )
        t_3tau = t_x[0] + 3 * best_row["tau_cycles"]
        if t_3tau < t_x[-1]:
            axes[0, 0].axvline(t_3tau, color="k", linestyle="--", label="3τ (fine transitorio)")
        axes[0, 0].set_title(
            f"1a. Esempio Fit RC warm-up ({best_row['run_id']}, {best_row['regime']}, ΔT=+{best_row['delta_temp']:.2f})"
        )
        axes[0, 0].set_xlabel("cycle_idx")
        axes[0, 0].set_ylabel("DRV_PROT_TEMP media")
        axes[0, 0].legend(fontsize=8)

    # 1b: Distribuzione τ per regime — solo veri warm-up (ΔT >= 4) vs run piatte/cooling in legenda
    tr_tau = tr_s[tr_s["tau_cycles"].notna() & (tr_s["tau_cycles"] < tr_s["n_cycles"] * 2)].copy()
    n_excl = len(tr_s) - len(tr_tau)
    tr_warm = tr_tau[tr_tau["delta_temp"] >= 4.0]
    tr_other = tr_tau[tr_tau["delta_temp"] < 4.0]

    for reg, col in (("Veloce", "#1f77b4"), ("Lento", "#ff7f0e")):
        sub_w = tr_warm[tr_warm["regime"] == reg]["tau_cycles"]
        if len(sub_w) > 0:
            axes[0, 1].hist(
                sub_w, bins=8, alpha=0.75, color=col, edgecolor="white",
                label=f"{reg} warm-up ΔT≥4 (n={len(sub_w)}, med={sub_w.median():.0f})",
            )
    if len(tr_other) > 0:
        axes[0, 1].hist(
            tr_other["tau_cycles"], bins=12, alpha=0.25, color="gray", edgecolor="black", linewidth=0.4,
            label=f"Piatte/cooling ΔT<4 (n={len(tr_other)}, med={tr_other['tau_cycles'].median():.0f})",
        )
    axes[0, 1].set_title(f"1b. Distribuzione τ (Train; {n_excl} escluse per τ > 2·n_cycles)")
    axes[0, 1].set_xlabel("τ [cicli]")
    axes[0, 1].set_ylabel("Numero run")
    axes[0, 1].legend(fontsize=7.8)

    # 1c: τ vs n_cycles (distinguendo warm-up con cerchio e piatte/cooling con triangolo)
    for reg, col in (("Veloce", "#1f77b4"), ("Lento", "#ff7f0e")):
        sub_w = tr_warm[tr_warm["regime"] == reg]
        sub_o = tr_other[tr_other["regime"] == reg]
        if not sub_w.empty:
            axes[1, 0].scatter(sub_w["n_cycles"], sub_w["tau_cycles"], color=col, s=55, alpha=0.9, marker="o", edgecolor="k", linewidth=0.5, label=f"{reg} (ΔT≥4)")
        if not sub_o.empty:
            axes[1, 0].scatter(sub_o["n_cycles"], sub_o["tau_cycles"], color=col, s=38, alpha=0.45, marker="^", edgecolor="k", linewidth=0.4, label=f"{reg} (ΔT<4)")
    axes[1, 0].set_title("1c. τ vs durata run (n_cycles)")
    axes[1, 0].set_xlabel("Numero di cicli (n_cycles)")
    axes[1, 0].set_ylabel("τ [cicli]")
    axes[1, 0].legend(fontsize=7.8, ncol=2)

    # 1d: τ vs R² con soglia di affidabilità
    for reg, col in (("Veloce", "#1f77b4"), ("Lento", "#ff7f0e")):
        sub_w = tr_warm[tr_warm["regime"] == reg]
        sub_o = tr_other[tr_other["regime"] == reg]
        if not sub_w.empty:
            axes[1, 1].scatter(sub_w["r2_rc_fit"], sub_w["tau_cycles"], color=col, s=55, alpha=0.9, marker="o", edgecolor="k", linewidth=0.5, label=f"{reg} (ΔT≥4)")
        if not sub_o.empty:
            axes[1, 1].scatter(sub_o["r2_rc_fit"], sub_o["tau_cycles"], color=col, s=38, alpha=0.45, marker="^", edgecolor="k", linewidth=0.4, label=f"{reg} (ΔT<4)")
    axes[1, 1].axvline(0.8, color="red", linestyle="--", linewidth=1, label="Soglia R² = 0.8")
    axes[1, 1].set_title("1d. Affidabilità fit: τ vs R²")
    axes[1, 1].set_xlabel("R² del fit RC")
    axes[1, 1].set_ylabel("τ [cicli]")
    axes[1, 1].legend(fontsize=7.8, ncol=2)

    plt.tight_layout()
    fig.savefig(OUT_DIR / "01_warmup_tau_diagnostica.png")
    plt.close(fig)


def plot_1e_tau_vs_delta_temp(summary_df: pd.DataFrame) -> None:
    """Grafico aggiuntivo: τ vs ampiezza del transitorio (delta_temp), per verificare che τ non sia confuso con l'ampiezza."""
    tr_tau = summary_df[
        (summary_df["split"] == "Train")
        & summary_df["r2_rc_fit"].notna()
        & (summary_df["tau_cycles"] < summary_df["n_cycles"] * 2)
    ]
    fig, ax = plt.subplots(figsize=(7.5, 5))
    for reg, col in (("Veloce", "#1f77b4"), ("Lento", "#ff7f0e")):
        sub = tr_tau[tr_tau["regime"] == reg]
        ax.scatter(sub["delta_temp"], sub["tau_cycles"], color=col, s=50, alpha=0.8, edgecolor="k", linewidth=0.4, label=reg)
    ax.axvline(4.0, color="gray", linestyle=":", linewidth=1, label="Soglia warm-up ΔT = 4")
    ax.set_title("1e. τ vs ampiezza transitorio ΔT (verifica di confondimento)")
    ax.set_xlabel("ΔT = temp_end − temp_start [°C eq.]")
    ax.set_ylabel("τ [cicli]")
    ax.legend(fontsize=8)
    plt.tight_layout()
    fig.savefig(OUT_DIR / "01e_tau_vs_delta_temp.png")
    plt.close(fig)


def plot_2_potenza_resistenza_vbus(all_ts: pd.DataFrame) -> None:
    """Due righe separate (Veloce sopra, Lento sotto) per eliminare l'overplotting e chiarire i valori negativi."""
    tr = all_ts[all_ts["split"] == "Train"].copy()
    fig, axes = plt.subplots(2, 3, figsize=(15.5, 8.2), sharex=True)

    for row_idx, (reg, col) in enumerate((("Veloce", "#1f77b4"), ("Lento", "#ff7f0e"))):
        sub = tr[tr["regime"] == reg]

        axes[row_idx, 0].scatter(sub["temp_mean"], sub["r_eq_norm"], s=8, alpha=0.22, color=col)
        axes[row_idx, 0].axhline(0, color="k", linestyle="--", linewidth=0.8, alpha=0.6)
        axes[row_idx, 0].set_title(f"2a. R_eq_norm = P / ||I||₂² — {reg}")
        axes[row_idx, 0].set_ylabel("R_eq_norm (conv. segno)")

        axes[row_idx, 1].scatter(sub["temp_mean"], sub["p_active"], s=8, alpha=0.22, color=col)
        axes[row_idx, 1].axhline(0, color="k", linestyle="--", linewidth=0.8, alpha=0.6)
        axes[row_idx, 1].set_title(f"2b. Potenza attiva P = Σ(v·i) — {reg}")
        axes[row_idx, 1].set_ylabel("P media (maschera attiva)")

        axes[row_idx, 2].scatter(sub["temp_mean"], sub["vbus_sag_active"], s=8, alpha=0.22, color=col)
        axes[row_idx, 2].set_title(f"2c. Voltage sag VBUS — {reg}")
        axes[row_idx, 2].set_ylabel("VBUS sag attivo [V]")

        if row_idx == 1:
            for c_i in range(3):
                axes[row_idx, c_i].set_xlabel("DRV_PROT_TEMP media")

    fig.suptitle(
        "Nota: i valori negativi in R_eq_norm e P riflettono fasi rigenerative/transitori o convenzione di segno dei sensori (non resistenza fisica negativa)",
        fontsize=9, y=0.015,
    )
    plt.tight_layout(rect=[0, 0.04, 1, 1])
    fig.savefig(OUT_DIR / "02_fisica_elettrotecnica_vs_temp.png")
    plt.close(fig)


def plot_3_temp_per_regime(summary_df: pd.DataFrame) -> None:
    tr = summary_df[summary_df["split"] == "Train"].copy()
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))

    for reg, col in (("Veloce", "#1f77b4"), ("Lento", "#ff7f0e")):
        sub = tr[tr["regime"] == reg]["temp_mean_run"]
        axes[0].hist(sub, bins=10, alpha=0.65, color=col, edgecolor="white", label=f"{reg} (n={len(sub)}, med={sub.median():.2f})")
    axes[0].set_title("3a. Distribuzione T media per regime (Train)")
    axes[0].set_xlabel("DRV_PROT_TEMP media per run")
    axes[0].set_ylabel("Numero run")
    axes[0].legend(fontsize=8)

    data_box = [tr[tr["regime"] == "Veloce"]["delta_temp"].dropna(), tr[tr["regime"] == "Lento"]["delta_temp"].dropna()]
    axes[1].boxplot(data_box, tick_labels=["Veloce", "Lento"], patch_artist=True,
                    boxprops=dict(facecolor="#cfe2f3", color="#1f77b4"))
    axes[1].set_title("3b. Escursione termica ΔT per regime")
    axes[1].set_ylabel("ΔT [°C eq.]")

    plt.tight_layout()
    fig.savefig(OUT_DIR / "03_temp_per_regime.png")
    plt.close(fig)


def plot_3c_temperature_spaghetti(summary_df: pd.DataFrame, all_ts: pd.DataFrame) -> None:
    """Spaghetti plot di temp_mean(t) per tutte le run Train (alpha basso), colorato per regime."""
    tr = all_ts[all_ts["split"] == "Train"].copy()
    fig, ax = plt.subplots(figsize=(10, 5))
    for reg, col in (("Veloce", "#1f77b4"), ("Lento", "#ff7f0e")):
        sub = tr[tr["regime"] == reg]
        for _, run_df in sub.groupby("run_id"):
            ax.plot(run_df["cycle_idx"], run_df["temp_mean"], color=col, alpha=0.18, linewidth=0.9)
        ax.plot([], [], color=col, label=f"{reg} (n_run={sub['run_id'].nunique()})")
    ax.set_title("3c. Traiettorie termiche di tutte le run Train (spaghetti plot)")
    ax.set_xlabel("cycle_idx")
    ax.set_ylabel("DRV_PROT_TEMP media")
    ax.legend(fontsize=8)
    plt.tight_layout()
    fig.savefig(OUT_DIR / "03c_temperature_spaghetti.png")
    plt.close(fig)


def plot_4_detrending_veloce_vs_lento(summary_df: pd.DataFrame, all_ts: pd.DataFrame) -> None:
    tr_s = summary_df[summary_df["split"] == "Train"].copy()
    picks = []
    for reg in ("Veloce", "Lento"):
        sub = tr_s[tr_s["regime"] == reg].sort_values("n_cycles").reset_index(drop=True)
        if not sub.empty:
            picks.append((reg, sub.iloc[len(sub) // 2]["run_id"]))

    fig, axes = plt.subplots(len(picks), 2, figsize=(13, 4.2 * len(picks)), squeeze=False)
    for row_idx, (reg, run_id) in enumerate(picks):
        ts = all_ts[(all_ts["split"] == "Train") & (all_ts["run_id"] == run_id)].sort_values("cycle_idx").reset_index(drop=True)
        n_h = min(max(MIN_HEALTHY_PTS, int(K_HEALTHY_FRAC * len(ts))), len(ts))
        sani = ts.iloc[:n_h]
        X_all = np.column_stack([np.ones(len(ts)), ts["temp_mean"], ts["vel_ref_abs_mean"]])
        X_h = X_all[:n_h]

        coef_i, _, _, _ = np.linalg.lstsq(X_h, sani["i_norm_rms"].to_numpy(), rcond=None)
        coef_v, _, _, _ = np.linalg.lstsq(X_h, sani["v_norm_rms"].to_numpy(), rcond=None)
        res_i = ts["i_norm_rms"].to_numpy() - (X_all @ coef_i)
        res_v = ts["v_norm_rms"].to_numpy() - (X_all @ coef_v)

        axes[row_idx, 0].plot(ts["cycle_idx"], res_i, color="#2ca02c", linewidth=1.2)
        axes[row_idx, 0].axvline(sani["cycle_idx"].iloc[-1], color="gray", linestyle=":", label="Fine fit sano (15% offline)")
        axes[row_idx, 0].axhline(0, color="k", linestyle="--", linewidth=0.8)
        axes[row_idx, 0].set_title(f"Residuo I — {run_id} ({reg}, mediana per durata)")
        axes[row_idx, 0].set_xlabel("cycle_idx")
        axes[row_idx, 0].set_ylabel("r_I(t) [A]")
        axes[row_idx, 0].legend(fontsize=8)

        axes[row_idx, 1].plot(ts["cycle_idx"], res_v, color="#9467bd", linewidth=1.2)
        axes[row_idx, 1].axvline(sani["cycle_idx"].iloc[-1], color="gray", linestyle=":", label="Fine fit sano (15% offline)")
        axes[row_idx, 1].axhline(0, color="k", linestyle="--", linewidth=0.8)
        axes[row_idx, 1].set_title(f"Residuo V — {run_id} ({reg}, mediana per durata)")
        axes[row_idx, 1].set_xlabel("cycle_idx")
        axes[row_idx, 1].set_ylabel("r_V(t) [V]")
        axes[row_idx, 1].legend(fontsize=8)

    plt.tight_layout()
    fig.savefig(OUT_DIR / "04_detrending_residui_veloce_vs_lento.png")
    plt.close(fig)


def plot_5_ncc_lag_per_regime(all_ts: pd.DataFrame) -> None:
    tr = all_ts[all_ts["split"] == "Train"].copy()
    lags = np.arange(-15, 16)
    fig, axes = plt.subplots(2, 2, figsize=(13, 8.5))

    def _ncc_pool(x_list: list[np.ndarray], y_list: list[np.ndarray]) -> tuple[np.ndarray, float, int]:
        n_eff = sum(len(a) for a in x_list)
        vals = []
        for lag in lags:
            xs, ys = [], []
            for a, b in zip(x_list, y_list):
                if lag > 0:
                    xs.append(a[:-lag]); ys.append(b[lag:])
                elif lag < 0:
                    xs.append(a[-lag:]); ys.append(b[:lag])
                else:
                    xs.append(a); ys.append(b)
            r, _ = pearsonr(np.concatenate(xs), np.concatenate(ys))
            vals.append(r)
        return np.array(vals), 1.96 / np.sqrt(max(n_eff, 1)), n_eff

    for row_idx, reg in enumerate(("Veloce", "Lento")):
        sub_reg = tr[tr["regime"] == reg]
        d_i_list, d_v_list, d_t_list = [], [], []
        for _, sub in sub_reg.groupby("run_id"):
            sub = sub.sort_values("cycle_idx")
            di = sub["i_norm_rms"].diff().dropna().to_numpy()
            dv = sub["v_norm_rms"].diff().dropna().to_numpy()
            dt = sub["temp_mean"].diff().dropna().to_numpy()
            if len(di) > 20:
                d_i_list.append(di); d_v_list.append(dv); d_t_list.append(dt)

        if not d_i_list:
            continue

        ncc_i, ci_i, n_i = _ncc_pool(d_i_list, d_t_list)
        ncc_v, ci_v, n_v = _ncc_pool(d_v_list, d_t_list)

        axes[row_idx, 0].bar(lags, ncc_i, color="#1f77b4", alpha=0.85, edgecolor="k", linewidth=0.35)
        axes[row_idx, 0].axhline(ci_i, color="red", linestyle="--", linewidth=1, label=f"IC 95% (±{ci_i:.3f}, N={n_i})")
        axes[row_idx, 0].axhline(-ci_i, color="red", linestyle="--", linewidth=1)
        axes[row_idx, 0].axvline(0, color="k", linewidth=0.8)
        axes[row_idx, 0].set_title(f"NCC ΔI vs ΔT — {reg} (n_run={sub_reg['run_id'].nunique()})")
        axes[row_idx, 0].set_xlabel("Lag [campioni]")
        axes[row_idx, 0].set_ylabel("Correlazione")
        axes[row_idx, 0].legend(fontsize=8)

        axes[row_idx, 1].bar(lags, ncc_v, color="#ff7f0e", alpha=0.85, edgecolor="k", linewidth=0.35)
        axes[row_idx, 1].axhline(ci_v, color="red", linestyle="--", linewidth=1, label=f"IC 95% (±{ci_v:.3f}, N={n_v})")
        axes[row_idx, 1].axhline(-ci_v, color="red", linestyle="--", linewidth=1)
        axes[row_idx, 1].axvline(0, color="k", linewidth=0.8)
        axes[row_idx, 1].set_title(f"NCC ΔV vs ΔT — {reg} (n_run={sub_reg['run_id'].nunique()})")
        axes[row_idx, 1].set_xlabel("Lag [campioni]")
        axes[row_idx, 1].set_ylabel("Correlazione")
        axes[row_idx, 1].legend(fontsize=8)

    plt.tight_layout()
    fig.savefig(OUT_DIR / "05_ncc_lag_per_regime.png")
    plt.close(fig)


def plot_5b_ncc_power_vs_temp(all_ts: pd.DataFrame) -> None:
    """NCC aggiuntiva: ΔP vs ΔT per regime (grandezza termicamente rilevante)."""
    tr = all_ts[all_ts["split"] == "Train"].copy()
    lags = np.arange(-15, 16)
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))

    for col_idx, reg in enumerate(("Veloce", "Lento")):
        sub_reg = tr[tr["regime"] == reg]
        d_p_list, d_t_list = [], []
        for _, sub in sub_reg.groupby("run_id"):
            sub = sub.sort_values("cycle_idx")
            dp = sub["p_active"].diff().dropna().to_numpy()
            dt = sub["temp_mean"].diff().dropna().to_numpy()
            if len(dp) > 20:
                d_p_list.append(dp); d_t_list.append(dt)

        if not d_p_list:
            continue

        n_eff = sum(len(a) for a in d_p_list)
        vals = []
        for lag in lags:
            xs, ys = [], []
            for a, b in zip(d_p_list, d_t_list):
                if lag > 0:
                    xs.append(a[:-lag]); ys.append(b[lag:])
                elif lag < 0:
                    xs.append(a[-lag:]); ys.append(b[:lag])
                else:
                    xs.append(a); ys.append(b)
            r, _ = pearsonr(np.concatenate(xs), np.concatenate(ys))
            vals.append(r)
        ci = 1.96 / np.sqrt(max(n_eff, 1))
        axes[col_idx].bar(lags, vals, color="#2ca02c", alpha=0.85, edgecolor="k", linewidth=0.35)
        axes[col_idx].axhline(ci, color="red", linestyle="--", linewidth=1, label=f"IC 95% (±{ci:.3f}, N={n_eff})")
        axes[col_idx].axhline(-ci, color="red", linestyle="--", linewidth=1)
        axes[col_idx].axvline(0, color="k", linewidth=0.8)
        axes[col_idx].set_title(f"NCC ΔP vs ΔT — {reg} (n_run={sub_reg['run_id'].nunique()})")
        axes[col_idx].set_xlabel("Lag [campioni]")
        axes[col_idx].set_ylabel("Correlazione")
        axes[col_idx].legend(fontsize=8)

    plt.tight_layout()
    fig.savefig(OUT_DIR / "05b_ncc_power_vs_temp.png")
    plt.close(fig)


def main() -> None:
    tasks = []
    for split in ("Train", "Test"):
        split_dir = BASE_DIR / split
        if not split_dir.is_dir():
            split_dir = BASE_DIR / split.lower()
        if not split_dir.is_dir():
            continue
        folders = sorted((p for p in split_dir.iterdir() if p.is_dir()), key=_folder_sort_key)
        for folder in folders:
            tasks.append((split, str(folder), SAMPLE_STEP))

    if not tasks:
        raise FileNotFoundError(f"Nessuna cartella run trovata in {BASE_DIR}")

    sample_files = _list_closing_files(Path(tasks[0][1]))[:3]
    print("Verifica FILE_RE (prime 3 Closing):", [(seq, p.name) for seq, p in sample_files])

    print(f"Avvio analisi termica v3 (aggiornata) su {len(tasks)} run (step={SAMPLE_STEP})...")
    summaries, ts_list = [], []
    with ProcessPoolExecutor(max_workers=MAX_WORKERS) as ex:
        futures = [ex.submit(_process_single_run, t) for t in tasks]
        for i, fut in enumerate(as_completed(futures), 1):
            s, ts = fut.result()
            if s:
                summaries.append(s)
                ts_list.append(ts)
            if i % 10 == 0 or i == len(tasks):
                print(f"  Completate {i}/{len(tasks)} run")

    summary_df = pd.DataFrame(summaries).sort_values(["split", "run_id"]).reset_index(drop=True)
    all_ts = pd.concat(ts_list, ignore_index=True)

    tr_vels = summary_df[summary_df["split"] == "Train"]["vel_ref_max_c1"].to_numpy()
    vel_thr = _infer_velocity_threshold(tr_vels)
    print(f"\nSoglia velocità derivata dai dati (gap massimo Train): {vel_thr:.3f}")

    summary_df["regime"] = np.where(summary_df["vel_ref_max_c1"] < vel_thr, "Lento", "Veloce")
    regime_map = summary_df.set_index(["split", "run_id"])["regime"].to_dict()
    all_ts["regime"] = all_ts.set_index(["split", "run_id"]).index.map(regime_map)

    summary_df.to_csv(OUT_DIR / "thermal_summary.csv", index=False)

    cols_show = [
        "delta_temp", "tau_cycles", "r2_rc_fit",
        "r_dt_di", "r_dt_dv", "r2_i_healthy_fit",
        "beta_temp_i", "r_vbus_sag_temp",
    ]
    stats_tbl = (
        summary_df.groupby(["split", "regime"])[cols_show]
        .agg(["mean", "std", "median", "min", "max"])
        .round(3)
    )
    stats_tbl.to_csv(OUT_DIR / "thermal_stats_table.csv")
    print("\n--- Riepilogo statistico completo (salvato in thermal_stats_table.csv) ---")
    print(stats_tbl.to_string())

    plot_1_warmup_tau_diagnostica(summary_df, all_ts)
    plot_1e_tau_vs_delta_temp(summary_df)
    plot_2_potenza_resistenza_vbus(all_ts)
    plot_3_temp_per_regime(summary_df)
    plot_3c_temperature_spaghetti(summary_df, all_ts)
    plot_4_detrending_veloce_vs_lento(summary_df, all_ts)
    plot_5_ncc_lag_per_regime(all_ts)
    plot_5b_ncc_power_vs_temp(all_ts)

    print(f"\nFatto! Tutti i grafici v3 aggiornati e i CSV salvati in: {OUT_DIR}")


if __name__ == "__main__":
    main()
