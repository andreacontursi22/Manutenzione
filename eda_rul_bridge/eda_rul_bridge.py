from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
import re
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import spearmanr

# ================== CONFIG ==================
BASE_DIR = Path(r"C:\Users\contu\Desktop\MAGISTRALE\Manutenzione\DATA_Challenge-PHME-2026")
OUT_DIR = BASE_DIR.parent / "eda_rul_bridge"
OUT_DIR.mkdir(parents=True, exist_ok=True)

SAMPLE_STEP = 5          # 1 ciclo ogni 5 per la serie temporale
VEL_THRESH = 0.1         # maschera attiva |VEL_REF| > soglia
K_CAUSAL = 20            # primi 20 cicli REALI per il check covariate shift Train vs Test
K_FIT_POINTS = 20        # primi 20 punti campionati (~100 cicli reali con step=5) per il fit OLS causale
MIN_HEALTHY_PTS = 15     # minimo punti per fit lineare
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


def _infer_velocity_threshold(vel_vals: np.ndarray) -> float:
    """Soglia tra i 2 regimi: punto medio del gap più ampio nei valori ordinati (solo Train)."""
    s = np.sort(vel_vals)
    if len(s) < 4:
        return 3.5
    gaps = np.diff(s)
    idx = int(np.argmax(gaps))
    return float(0.5 * (s[idx] + s[idx + 1]))


def _extract_cycle_features(f_path: Path) -> dict:
    df = pd.read_csv(f_path, sep=";", header=None, names=COLS)
    vel_ref = df["VEL_REF"].to_numpy(dtype=np.float64)
    mask = np.abs(vel_ref) > VEL_THRESH
    if mask.sum() < 10:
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
    vbus_nom = float(np.percentile(vbus_a, 95))
    vbus_sag_active = float(vbus_nom - np.min(vbus_a))

    return {
        "temp_mean": float(np.mean(temp)),
        "vel_ref_abs_mean": float(np.mean(vel_a)),
        "vel_ref_max": float(np.max(np.abs(vel_ref))),
        "i_norm_rms": i_norm_rms,
        "v_norm_rms": v_norm_rms,
        "p_active": p_active,
        "vbus_sag_active": vbus_sag_active,
        "pos_err_abs_max": float(np.max(np.abs(pos_err))),
    }


def _process_single_run(args: tuple[str, str, int]) -> tuple[dict, pd.DataFrame]:
    split, folder_str, step = args
    folder = Path(folder_str)
    closing = _list_closing_files(folder)
    if not closing:
        return {}, pd.DataFrame()

    # Campionamento per serie temporale completa
    sampled = closing[::step]
    if closing[-1] not in sampled:
        sampled.append(closing[-1])

    rows = []
    for seq, f_path in sampled:
        feats = _extract_cycle_features(f_path)
        feats["split"] = split
        feats["run_id"] = folder.name
        feats["cycle_idx"] = seq
        rows.append(feats)

    ts = pd.DataFrame(rows).sort_values("cycle_idx").reset_index(drop=True)
    n_cycles = int(closing[-1][0])
    ts["life_frac"] = (ts["cycle_idx"] - ts["cycle_idx"].iloc[0]) / max(n_cycles - ts["cycle_idx"].iloc[0], 1)
    ts["rul"] = n_cycles - ts["cycle_idx"]

    # Detrending CAUSALE sui primi K_FIT_POINTS punti campionati (~100 cicli reali con step=5)
    n_h = min(max(MIN_HEALTHY_PTS, K_FIT_POINTS), len(ts))
    sani = ts.iloc[:n_h]
    X_all = np.column_stack([np.ones(len(ts)), ts["temp_mean"], ts["vel_ref_abs_mean"]])
    X_h = X_all[:n_h]

    for col, res_col in (
        ("i_norm_rms", "r_i"),
        ("v_norm_rms", "r_v"),
        ("p_active", "r_p"),
    ):
        coef, _, _, _ = np.linalg.lstsq(X_h, sani[col].to_numpy(), rcond=None)
        ts[res_col] = ts[col].to_numpy() - (X_all @ coef)

    # Feature iniziali sui primi K_CAUSAL cicli REALI (per check covariate shift Train vs Test)
    k_files = closing[:K_CAUSAL]
    k_feats = [_extract_cycle_features(fp) for _, fp in k_files]
    k_df = pd.DataFrame(k_feats)

    summary = {
        "split": split,
        "run_id": folder.name,
        "path": folder_str,
        "n_cycles": n_cycles,
        "vel_ref_max_c1": float(k_df["vel_ref_max"].iloc[0]),
        "temp_start_k20": float(k_df["temp_mean"].mean()),
        "temp_mean_run": float(ts["temp_mean"].mean()),
        "delta_temp": float(ts["temp_mean"].iloc[-1] - ts["temp_mean"].iloc[0]),
        "i_rms_k20": float(k_df["i_norm_rms"].mean()),
        "v_rms_k20": float(k_df["v_norm_rms"].mean()),
        "p_active_k20": float(k_df["p_active"].mean()),
        "vbus_sag_k20": float(k_df["vbus_sag_active"].mean()),
        "vbus_sag_run_med": float(ts["vbus_sag_active"].median()),
    }
    return summary, ts


def plot_1_spaghetti_degrado(all_ts: pd.DataFrame) -> None:
    """Spaghetti plot su vita normalizzata 0% -> 100% EOL con mediana e banda IQR (Veloce vs Lento)."""
    tr = all_ts[all_ts["split"] == "Train"].copy()
    grid = np.linspace(0.0, 1.0, 51)
    features = [
        ("i_norm_rms", "I_rms grezza [A]"),
        ("r_i", "Residuo I (r_I) [A]"),
        ("r_v", "Residuo V (r_V) [V]"),
        ("p_active", "Potenza attiva P"),
    ]

    fig, axes = plt.subplots(2, 4, figsize=(17.5, 8.2), sharex=True)
    for r_idx, (reg, col_hex) in enumerate((("Veloce", "#1f77b4"), ("Lento", "#ff7f0e"))):
        sub_reg = tr[tr["regime"] == reg]
        for c_idx, (feat, label) in enumerate(features):
            ax = axes[r_idx, c_idx]
            interp_curves = []
            for _, run_df in sub_reg.groupby("run_id"):
                run_df = run_df.sort_values("life_frac")
                y_i = np.interp(grid, run_df["life_frac"].to_numpy(), run_df[feat].to_numpy())
                y_c = y_i - y_i[0]
                interp_curves.append(y_c)
                ax.plot(grid * 100, y_c, color=col_hex, alpha=0.14, linewidth=0.8)

            mat = np.vstack(interp_curves)
            med = np.nanmedian(mat, axis=0)
            q25 = np.nanpercentile(mat, 25, axis=0)
            q75 = np.nanpercentile(mat, 75, axis=0)

            ax.fill_between(grid * 100, q25, q75, color=col_hex, alpha=0.22, label="IQR (25–75%)")
            ax.plot(grid * 100, med, color="k", linewidth=1.8, label="Mediana")
            ax.axhline(0, color="gray", linestyle="--", linewidth=0.8)
            ax.set_title(f"{reg} — Δ {label}")
            if r_idx == 1:
                ax.set_xlabel("Vita normalizzata [%] (0=inizio, 100=EOL)")
            if c_idx == 0:
                ax.set_ylabel(f"{reg} (n={len(interp_curves)} run)")
            ax.legend(fontsize=7, loc="best")

    approx_cycles = K_FIT_POINTS * SAMPLE_STEP
    fig.suptitle(
        f"1. Spaghetti plot del degrado su tutto il Train (0% → 100% EOL, curve centrate a t=0, fit causale sui primi {K_FIT_POINTS} pt ≈ {approx_cycles} cicli)",
        fontsize=11, y=0.995,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.97])
    fig.savefig(OUT_DIR / "01_spaghetti_degrado_eol.png")
    plt.close(fig)


def plot_2_ciclo_5_50_95(summary_df: pd.DataFrame) -> None:
    """Sovrapposizione ciclo sano (5%), metà vita (50%) e fine vita (95%) per 1 run Veloce e 1 Lenta."""
    tr_s = summary_df[summary_df["split"] == "Train"].copy()
    picks = []
    for reg in ("Veloce", "Lento"):
        sub = tr_s[tr_s["regime"] == reg].sort_values("n_cycles").reset_index(drop=True)
        if not sub.empty:
            picks.append((reg, sub.iloc[len(sub) // 2]))

    fig, axes = plt.subplots(2, 3, figsize=(15.5, 8.2), squeeze=False)
    pct_specs = [
        (0.05, "5% vita (sano)", "#1f77b4", "-"),
        (0.50, "50% vita (metà)", "#ff7f0e", "--"),
        (0.95, "95% vita (EOL)", "#d62728", "-."),
    ]

    for r_idx, (reg, row) in enumerate(picks):
        closing = _list_closing_files(Path(row["path"]))
        n_f = len(closing)
        for frac, lbl, col, ls in pct_specs:
            idx = min(max(0, int(frac * (n_f - 1))), n_f - 1)
            seq, fp = closing[idx]
            df = pd.read_csv(fp, sep=";", header=None, names=COLS)
            t = df["Time"].to_numpy()
            cur = df[["FBK_CUR_A", "FBK_CUR_B", "FBK_CUR_C"]].to_numpy()
            i_norm = np.sqrt(np.sum(cur ** 2, axis=1))
            vel_fbk = df["VEL_FBK"].to_numpy()
            hall = df["FBK_DIGHALL"].to_numpy()

            axes[r_idx, 0].plot(t, i_norm, color=col, linestyle=ls, linewidth=1.3, alpha=0.85, label=f"{lbl} (c.{seq})")
            axes[r_idx, 1].plot(t, vel_fbk, color=col, linestyle=ls, linewidth=1.3, alpha=0.85, label=f"{lbl} (c.{seq})")
            axes[r_idx, 2].step(t, hall, where="post", color=col, linestyle=ls, linewidth=1.3, alpha=0.85, label=f"{lbl} (c.{seq})")

        axes[r_idx, 0].set_title(f"{reg} ({row['run_id']}) — ||I(t)||₂ [A]")
        axes[r_idx, 1].set_title(f"{reg} ({row['run_id']}) — VEL_FBK(t)")
        axes[r_idx, 2].set_title(f"{reg} ({row['run_id']}) — FBK_DIGHALL(t)")
        for c_i in range(3):
            axes[r_idx, c_i].legend(fontsize=7.5)
            if r_idx == 1:
                axes[r_idx, c_i].set_xlabel("Tempo nel ciclo [s]")

    fig.suptitle("2. Evoluzione fisica dentro il singolo ciclo: 5% vs 50% vs 95% di vita (run mediane per durata)", fontsize=11, y=0.995)
    plt.tight_layout(rect=[0, 0, 1, 0.97])
    fig.savefig(OUT_DIR / "02_ciclo_5_50_95_vita.png")
    plt.close(fig)


def _compute_monotonicity(y: np.ndarray) -> float:
    """Monotonicità media dei segni delle differenze prime: |#(dy>0) - #(dy<0)| / (N-1)."""
    if len(y) < 3:
        return np.nan
    dy = np.diff(y)
    return float(abs(np.sum(dy > 0) - np.sum(dy < 0)) / len(dy))


def plot_3_ranking_prognostico(all_ts: pd.DataFrame) -> None:
    """Barplot comparativo di Monotonicity (su curve smooth) e |Spearman r| con RUL per regime."""
    tr = all_ts[all_ts["split"] == "Train"].copy()
    feat_list = [
        ("i_norm_rms", "I_rms (grezza)"),
        ("r_i", "r_I (detrend)"),
        ("v_norm_rms", "V_rms (grezza)"),
        ("r_v", "r_V (detrend)"),
        ("p_active", "P attiva (grezza)"),
        ("r_p", "r_P (detrend)"),
        ("temp_mean", "DRV_PROT_TEMP"),
        ("vbus_sag_active", "VBUS sag"),
        ("pos_err_abs_max", "max|POS_ERR|"),
    ]

    fig, axes = plt.subplots(2, 2, figsize=(13.5, 8.2))
    rows_csv = []
    for r_idx, reg in enumerate(("Veloce", "Lento")):
        sub_reg = tr[tr["regime"] == reg]
        names, monos, spears = [], [], []
        for f_col, f_lbl in feat_list:
            m_vals, s_vals = [], []
            for _, run_df in sub_reg.groupby("run_id"):
                run_df = run_df.sort_values("cycle_idx")
                if len(run_df) < 10:
                    continue
                y = run_df[f_col].to_numpy(dtype=float)
                y_sm = pd.Series(y).rolling(5, min_periods=1, center=True).mean().to_numpy()
                m_vals.append(_compute_monotonicity(y_sm))
                if np.nanstd(y) > 0:
                    with warnings.catch_warnings():
                        warnings.simplefilter("ignore")
                        r_sp, _ = spearmanr(y, run_df["rul"].to_numpy(dtype=float))
                    if np.isfinite(r_sp):
                        s_vals.append(abs(r_sp))

            mono_med = float(np.nanmedian(m_vals)) if m_vals else 0.0
            sp_med = float(np.nanmedian(s_vals)) if s_vals else 0.0
            names.append(f_lbl)
            monos.append(mono_med)
            spears.append(sp_med)
            rows_csv.append({"regime": reg, "feature": f_col, "monotonicity_med": mono_med, "abs_spearman_rul_med": sp_med})

        order_sp = np.argsort(spears)
        y_pos = np.arange(len(names))

        axes[r_idx, 0].barh(y_pos, np.array(spears)[order_sp], color="#1f77b4" if r_idx == 0 else "#ff7f0e", alpha=0.85)
        axes[r_idx, 0].set_yticks(y_pos)
        axes[r_idx, 0].set_yticklabels(np.array(names)[order_sp])
        axes[r_idx, 0].set_xlim(0, 1.0)
        axes[r_idx, 0].set_title(f"{reg} — |Spearman r| mediano con RUL")
        axes[r_idx, 0].set_xlabel("|Spearman r| (più alto = migliore)")

        order_m = np.argsort(monos)
        axes[r_idx, 1].barh(y_pos, np.array(monos)[order_m], color="#2ca02c", alpha=0.85)
        axes[r_idx, 1].set_yticks(y_pos)
        axes[r_idx, 1].set_yticklabels(np.array(names)[order_m])
        axes[r_idx, 1].set_xlim(0, 1.0)
        axes[r_idx, 1].set_title(f"{reg} — Monotonicity mediana (smooth=5)")
        axes[r_idx, 1].set_xlabel("Monotonicity (0–1)")

    pd.DataFrame(rows_csv).to_csv(OUT_DIR / "prognostic_ranking.csv", index=False)
    fig.suptitle("3. Ranking prognostico delle feature grezze vs detrendizzate (Train, separato per regime)", fontsize=11, y=0.995)
    plt.tight_layout(rect=[0, 0, 1, 0.97])
    fig.savefig(OUT_DIR / "03_ranking_prognostico_feature.png")
    plt.close(fig)


def plot_4_covariate_shift_k20(summary_df: pd.DataFrame) -> None:
    """Confronto Train vs Test sulle prime K=20 feature iniziali (cicli reali, zero leakage)."""
    feats = [
        ("vel_ref_max_c1", "VEL_REF max (ciclo 1)"),
        ("temp_start_k20", f"T media iniziale (primi {K_CAUSAL} cicli)"),
        ("i_rms_k20", f"I_rms iniziale (primi {K_CAUSAL} cicli)"),
        ("vbus_sag_k20", f"VBUS sag iniziale (primi {K_CAUSAL} cicli) [V]"),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(12.2, 8.2))
    for idx, (col, title) in enumerate(feats):
        ax = axes[idx // 2, idx % 2]
        tr_v = summary_df[summary_df["split"] == "Train"][col].dropna()
        te_v = summary_df[summary_df["split"] == "Test"][col].dropna()
        ax.hist(tr_v, bins=14, density=True, alpha=0.6, color="#1f77b4", edgecolor="white", label=f"Train (n={len(tr_v)}, med={tr_v.median():.2f})")
        ax.hist(te_v, bins=10, density=True, alpha=0.6, color="#ff7f0e", edgecolor="white", label=f"Test (n={len(te_v)}, med={te_v.median():.2f})")
        ax.set_title(title)
        ax.set_ylabel("Densità")
        ax.legend(fontsize=8)

    fig.suptitle(f"4. Check di covariate shift Train vs Test sui primi {K_CAUSAL} cicli reali (causale, zero leakage)", fontsize=11, y=0.995)
    plt.tight_layout(rect=[0, 0, 1, 0.97])
    fig.savefig(OUT_DIR / "04_covariate_shift_train_vs_test_k20.png")
    plt.close(fig)


def plot_5_diagnosi_cluster(summary_df: pd.DataFrame) -> None:
    """Scatter VBUS_sag vs T_mean_run colorato per n_cycles e forma per regime (Train)."""
    tr = summary_df[summary_df["split"] == "Train"].copy()
    fig, axes = plt.subplots(1, 2, figsize=(13.2, 5.2))

    for reg, mk in (("Veloce", "o"), ("Lento", "s")):
        sub = tr[tr["regime"] == reg]
        sc = axes[0].scatter(
            sub["temp_mean_run"], sub["vbus_sag_run_med"],
            c=sub["n_cycles"], cmap="viridis", vmin=tr["n_cycles"].min(), vmax=tr["n_cycles"].max(),
            s=70, marker=mk, edgecolor="k", linewidth=0.5, label=reg,
        )
    cbar = fig.colorbar(sc, ax=axes[0])
    cbar.set_label("Durata run (n_cycles)")
    axes[0].set_title("5a. Cluster nascosti: VBUS sag vs T media (Train)")
    axes[0].set_xlabel("DRV_PROT_TEMP media per run")
    axes[0].set_ylabel("VBUS sag mediano [V]")
    axes[0].legend(fontsize=8)

    tr_ord = tr.sort_values(["vbus_sag_run_med", "temp_mean_run"]).reset_index(drop=True)
    colors = np.where(tr_ord["regime"] == "Veloce", "#1f77b4", "#ff7f0e")
    axes[1].bar(np.arange(len(tr_ord)), tr_ord["vbus_sag_run_med"], color=colors, edgecolor="k", linewidth=0.25)
    axes[1].set_title("5b. VBUS sag mediano ordinato per run (blu=Veloce, arancio=Lento)")
    axes[1].set_xlabel("Run ordinate per VBUS sag crescente")
    axes[1].set_ylabel("VBUS sag mediano [V]")

    fig.suptitle("5. Diagnosi sottopopolazioni nascoste (setup/banco prova) su Train", fontsize=11, y=0.995)
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(OUT_DIR / "05_diagnosi_cluster_vbus_temp.png")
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

    print(
        f"Avvio eda_rul_bridge (fixata) su {len(tasks)} run "
        f"(step={SAMPLE_STEP}, K_fit_pts={K_FIT_POINTS}≈{K_FIT_POINTS*SAMPLE_STEP} cicli, K_causal_shift={K_CAUSAL} cicli reali)..."
    )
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
    print(f"Soglia velocità derivata dai dati (Train): {vel_thr:.3f}")

    summary_df["regime"] = np.where(summary_df["vel_ref_max_c1"] < vel_thr, "Lento", "Veloce")
    regime_map = summary_df.set_index(["split", "run_id"])["regime"].to_dict()
    all_ts["regime"] = all_ts.set_index(["split", "run_id"]).index.map(regime_map)

    summary_df.drop(columns=["path"]).to_csv(OUT_DIR / "rul_bridge_summary.csv", index=False)

    plot_1_spaghetti_degrado(all_ts)
    plot_2_ciclo_5_50_95(summary_df)
    plot_3_ranking_prognostico(all_ts)
    plot_4_covariate_shift_k20(summary_df)
    plot_5_diagnosi_cluster(summary_df)

    print(f"\nFatto! Tutti i 5 grafici ponte verso la RUL e i CSV salvati in: {OUT_DIR}")


if __name__ == "__main__":
    main()
