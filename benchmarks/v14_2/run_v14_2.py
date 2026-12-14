"""Run all five methods in the KAEL V14.2 benchmark from scratch."""
import argparse
import hashlib
import json
import math
import time
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.stats import wilcoxon

import methods
import oracles

BASE_DIR = Path(__file__).resolve().parent
ROUNDS = 8
BATCH_SIZE = 2
PRIMARY_ROUNDS = (1, 2, 4, 8)
NOISE_LEVELS = (("noise0", 0.0), ("noise5", 0.05))
BOOTSTRAP_CI_REPS = 10000

METHOD_STYLE = {
    "KAEL": {"color": "#1b4f72", "marker": "o", "ls": "-", "lw": 2.4, "label": "KAEL"},
    "KAEL_no_formula": {"color": "#d35400", "marker": "s", "ls": "--", "lw": 1.8, "label": "Ablation: No Formula"},
    "KAEL_no_AL": {"color": "#7d3c98", "marker": "^", "ls": "-.", "lw": 1.8, "label": "Ablation: No AL"},
    "GP_EI": {"color": "#1e8449", "marker": "D", "ls": "-", "lw": 1.8, "label": "Phase-Aware GP-EI"},
    "Random": {"color": "#7f8c8d", "marker": "x", "ls": "--", "lw": 1.4, "label": "Random Search"},
}


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _observe_noisy(sigma_true: float, noise_rel: float, rng: np.random.Generator) -> float:
    if noise_rel <= 0.0:
        return float(sigma_true)
    return float(max(0.01, sigma_true * (1.0 + rng.normal(0.0, noise_rel))))


def run_one_surface_methods(
    cond_name: str,
    oracle_family: str,
    noise_name: str,
    noise_rel: float,
    surface: dict,
    lit_phi: np.ndarray,
    lit_nv: np.ndarray,
    lit_is_ccp: np.ndarray,
    lit_sigma: np.ndarray,
    lit_is_erincl: np.ndarray,
    lit_xer: np.ndarray,
    pool_phi: np.ndarray,
    pool_nv: np.ndarray,
    pool_xer: np.ndarray,
    pool_mu: np.ndarray,
    pool_sd: np.ndarray,
    init_idx: list,
    surface_ss: np.random.SeedSequence,
    only_methods: tuple = None,
) -> tuple:
    sigma_true = np.asarray(surface["sigma_true"], dtype=float)
    stacking_true = np.asarray([1 if s == "ccp" else 0 for s in surface["stacking_true"]], dtype=int)
    f_star = float(surface["f_star"])
    f_init = float(surface["f_init"])
    top1_thr = float(surface["top1pct_threshold"])
    denom = f_star - f_init

    init_noise_ss, methods_ss = surface_ss.spawn(2)
    used_keys = [tuple(init_noise_ss.spawn_key)]

    init_rng = np.random.default_rng(init_noise_ss)
    init_y_obs = np.array([_observe_noisy(sigma_true[i], noise_rel, init_rng) for i in init_idx], dtype=float)
    init_best_meas = float(np.max(init_y_obs))

    init_top1_hits = int(sum(1 for i in init_idx if sigma_true[i] >= top1_thr - 1e-12))
    init_opt_hits = int(sum(1 for i in init_idx if sigma_true[i] >= f_star - 1e-12))

    method_ss_list = methods_ss.spawn(len(methods.METHODS))
    rows = []

    for m_name, m_ss in zip(methods.METHODS, method_ss_list):
        round_ss_list = m_ss.spawn(ROUNDS)
        if only_methods is not None and m_name not in only_methods:
            # Record exact spawn keys that would be consumed for audit parity
            for r_idx in range(ROUNDS):
                sel_ss, obs_ss = round_ss_list[r_idx].spawn(2)
                used_keys.append(tuple(obs_ss.spawn_key))
                f_ss, gp_ss, rand_ss = sel_ss.spawn(3)
                if m_name == "Random":
                    used_keys.append(tuple(rand_ss.spawn_key))
                else:
                    used_keys.append(tuple(gp_ss.spawn_key))
                    if m_name in ("KAEL", "KAEL_no_AL"):
                        used_keys.extend(tuple(cs.spawn_key) for cs in f_ss.spawn(methods.FORMULA_STARTS))
            continue

        phi_obs = np.concatenate([lit_phi, pool_phi[init_idx]])
        nv_obs = np.concatenate([lit_nv, pool_nv[init_idx]])
        is_ccp_obs = np.concatenate([lit_is_ccp, stacking_true[init_idx]])
        y_obs = np.concatenate([lit_sigma, init_y_obs])
        obs_is_erincl = np.concatenate([lit_is_erincl, np.ones(len(init_idx), dtype=bool)])
        obs_xer = np.concatenate([lit_xer, pool_xer[init_idx]])

        measured = np.zeros(len(pool_phi), dtype=bool)
        measured[init_idx] = True
        measured_phase = np.full(len(pool_phi), -1, dtype=int)
        measured_phase[init_idx] = stacking_true[init_idx]

        best_true = f_init
        best_meas = init_best_meas
        cum_top1_hits = init_top1_hits
        cum_opt_hits = init_opt_hits

        for r_idx in range(1, ROUNDS + 1):
            sel_ss, obs_ss = round_ss_list[r_idx - 1].spawn(2)
            used_keys.append(tuple(obs_ss.spawn_key))
            obs_rng = np.random.default_rng(obs_ss)

            res = methods.select_batch(
                method=m_name,
                round_idx=r_idx,
                phi_obs=phi_obs,
                nv_obs=nv_obs,
                is_ccp_obs=is_ccp_obs,
                y_obs=y_obs,
                obs_is_erincl=obs_is_erincl,
                obs_xer=obs_xer,
                best_measured=best_meas,
                pool_phi=pool_phi,
                pool_nv=pool_nv,
                pool_xer=pool_xer,
                pool_mu=pool_mu,
                pool_sd=pool_sd,
                measured_mask=measured,
                measured_phase=measured_phase,
                round_ss=sel_ss,
                batch_size=BATCH_SIZE,
            )
            used_keys.extend(res["used_spawn_keys"])
            picks = res["picks"]
            ceil_pred = float(res["ceiling_pred"])
            ceil_err = abs(ceil_pred - f_star) / f_star if math.isfinite(ceil_pred) else float("nan")

            round_top1 = 0
            round_opt = 0
            for p in picks:
                if measured[p]:
                    raise RuntimeError(f"Duplicate pick {p} by {m_name} at round {r_idx}")
                measured[p] = True
                measured_phase[p] = stacking_true[p]
                y_true_p = float(sigma_true[p])
                y_noisy_p = _observe_noisy(y_true_p, noise_rel, obs_rng)
                phi_obs = np.append(phi_obs, pool_phi[p])
                nv_obs = np.append(nv_obs, pool_nv[p])
                is_ccp_obs = np.append(is_ccp_obs, stacking_true[p])
                y_obs = np.append(y_obs, y_noisy_p)
                obs_is_erincl = np.append(obs_is_erincl, True)
                obs_xer = np.append(obs_xer, pool_xer[p])

                best_true = max(best_true, y_true_p)
                best_meas = max(best_meas, y_noisy_p)
                if y_true_p >= top1_thr - 1e-12:
                    round_top1 += 1
                    cum_top1_hits += 1
                if y_true_p >= f_star - 1e-12:
                    round_opt += 1
                    cum_opt_hits += 1

            nsr = 0.0 if denom <= 1e-12 else max(0.0, (f_star - best_true) / denom)
            rel_regret = max(0.0, (f_star - best_true) / f_star)

            rows.append({
                "condition": cond_name,
                "oracle": oracle_family,
                "noise": noise_name,
                "noise_rel": noise_rel,
                "surface_type": surface["surface_type"],
                "replicate_id": surface["replicate_id"],
                "method": m_name,
                "round": r_idx,
                "f_star": f_star,
                "f_init": f_init,
                "best_true": best_true,
                "normalized_simple_regret": nsr,
                "relative_regret_to_ceiling": rel_regret,
                "top1pct_hits_round": round_top1,
                "top1pct_hits": cum_top1_hits,
                "reached_top1pct": int(cum_top1_hits > 0),
                "global_opt_hits_round": round_opt,
                "global_opt_hits": cum_opt_hits,
                "reached_global_opt": int(cum_opt_hits > 0),
                "ceiling_pred": ceil_pred,
                "ceiling_pred_error": ceil_err,
            })

    return rows, used_keys


def holm_bonferroni(p_values: list) -> list:
    m = len(p_values)
    order = np.argsort(p_values)
    adj = np.empty(m, dtype=float)
    running_max = 0.0
    for rank, idx in enumerate(order):
        val = min(1.0, p_values[idx] * (m - rank))
        running_max = max(running_max, val)
        adj[idx] = running_max
    return adj.tolist()


def compute_paired_comparisons(df_boot: pd.DataFrame, stats_ss: np.random.SeedSequence) -> tuple:
    metrics_spec = [
        ("normalized_simple_regret", "lower"),
        ("relative_regret_to_ceiling", "lower"),
        ("ceiling_pred_error", "lower"),
        ("top1pct_hits", "higher"),
        ("reached_top1pct", "higher"),
        ("global_opt_hits", "higher"),
        ("reached_global_opt", "higher"),
    ]
    comparators = [m for m in methods.METHODS if m != "KAEL"]
    conditions = sorted(df_boot["condition"].unique())

    n_families = len(conditions) * len(metrics_spec) * len(PRIMARY_ROUNDS)
    family_ss_list = stats_ss.spawn(n_families)
    fam_cursor = 0
    used_keys = []
    out_rows = []

    for cond in conditions:
        sub_c = df_boot[df_boot["condition"] == cond]
        oracle_name = sub_c["oracle"].iloc[0]
        noise_name = sub_c["noise"].iloc[0]

        for metric, better_dir in metrics_spec:
            for r_idx in PRIMARY_ROUNDS:
                fam_ss = family_ss_list[fam_cursor]
                fam_cursor += 1
                active_comps = [c for c in comparators if not (metric == "ceiling_pred_error" and c == "Random")]
                comp_ss_list = fam_ss.spawn(len(active_comps))

                sub_r = sub_c[sub_c["round"] == r_idx]
                kael_s = sub_r[sub_r["method"] == "KAEL"].sort_values("replicate_id")[metric].values.astype(float)

                family_entries = []
                raw_ps = []
                for comp, c_ss in zip(active_comps, comp_ss_list):
                    used_keys.append(tuple(c_ss.spawn_key))
                    comp_s = sub_r[sub_r["method"] == comp].sort_values("replicate_id")[metric].values.astype(float)
                    assert len(kael_s) == 30 and len(comp_s) == 30
                    diff = kael_s - comp_s

                    nonzero = diff[np.abs(diff) > 1e-12]
                    if len(nonzero) == 0:
                        w_stat, p_raw = 0.0, 1.0
                    else:
                        with warnings.catch_warnings():
                            warnings.simplefilter("ignore")
                            res = wilcoxon(diff, alternative="two-sided", zero_method="wilcox")
                        w_stat, p_raw = float(res.statistic), float(res.pvalue)

                    rng = np.random.default_rng(c_ss)
                    b_idx = rng.integers(0, len(diff), size=(BOOTSTRAP_CI_REPS, len(diff)))
                    b_samples = diff[b_idx]
                    b_means = b_samples.mean(axis=1)
                    b_meds = np.median(b_samples, axis=1)
                    ci_mean_lo, ci_mean_hi = np.percentile(b_means, [2.5, 97.5])
                    ci_med_lo, ci_med_hi = np.percentile(b_meds, [2.5, 97.5])

                    if better_dir == "lower":
                        wins = int(np.sum(diff < -1e-12))
                        losses = int(np.sum(diff > 1e-12))
                    else:
                        wins = int(np.sum(diff > 1e-12))
                        losses = int(np.sum(diff < -1e-12))
                    ties = int(len(diff) - wins - losses)

                    raw_ps.append(p_raw)
                    family_entries.append({
                        "condition": cond,
                        "oracle": oracle_name,
                        "noise": noise_name,
                        "metric": metric,
                        "better_direction": better_dir,
                        "round": r_idx,
                        "comparator": comp,
                        "n_pairs": len(diff),
                        "kael_mean": float(np.mean(kael_s)),
                        "kael_median": float(np.median(kael_s)),
                        "comp_mean": float(np.mean(comp_s)),
                        "comp_median": float(np.median(comp_s)),
                        "mean_diff_kael_minus_comp": float(np.mean(diff)),
                        "ci95_mean_lo": float(ci_mean_lo),
                        "ci95_mean_hi": float(ci_mean_hi),
                        "median_diff_kael_minus_comp": float(np.median(diff)),
                        "ci95_median_lo": float(ci_med_lo),
                        "ci95_median_hi": float(ci_med_hi),
                        "wilcoxon_stat": w_stat,
                        "p_raw": p_raw,
                        "wins_kael": wins,
                        "ties": ties,
                        "losses_kael": losses,
                    })

                adj_ps = holm_bonferroni(raw_ps)
                for entry, p_adj in zip(family_entries, adj_ps):
                    entry["p_holm"] = p_adj
                    sig = p_adj < 0.05
                    entry["significant_holm_0.05"] = sig
                    md = entry["mean_diff_kael_minus_comp"]
                    med_d = entry["median_diff_kael_minus_comp"]
                    eff = md if abs(md) > 1e-12 else med_d
                    if not sig:
                        entry["verdict"] = "tie"
                    elif (better_dir == "lower" and eff < 0) or (better_dir == "higher" and eff > 0):
                        entry["verdict"] = "KAEL_better"
                    else:
                        entry["verdict"] = "comparator_better"
                    out_rows.append(entry)

    return pd.DataFrame(out_rows), used_keys


def build_summary_and_curves(df_raw: pd.DataFrame) -> tuple:
    metrics_cols = [
        "normalized_simple_regret",
        "relative_regret_to_ceiling",
        "top1pct_hits",
        "reached_top1pct",
        "global_opt_hits",
        "reached_global_opt",
        "ceiling_pred_error",
    ]
    curve_rows = []
    summary_rows = []

    for cond in sorted(df_raw["condition"].unique()):
        sub_c = df_raw[df_raw["condition"] == cond]
        oracle_name = sub_c["oracle"].iloc[0]
        noise_name = sub_c["noise"].iloc[0]

        for m_name in methods.METHODS:
            sub_cm = sub_c[sub_c["method"] == m_name]
            for r_idx in range(1, ROUNDS + 1):
                sub_boot = sub_cm[(sub_cm["surface_type"] == "bootstrap") & (sub_cm["round"] == r_idx)]
                sub_fix = sub_cm[(sub_cm["surface_type"] == "fixed") & (sub_cm["round"] == r_idx)]

                crow = {
                    "condition": cond,
                    "oracle": oracle_name,
                    "noise": noise_name,
                    "method": m_name,
                    "round": r_idx,
                    "n_boot": len(sub_boot),
                }
                for col in metrics_cols:
                    vals = sub_boot[col].values.astype(float)
                    finite = vals[np.isfinite(vals)]
                    if len(finite) > 0:
                        crow[f"{col}_mean"] = float(np.mean(finite))
                        crow[f"{col}_std"] = float(np.std(finite, ddof=1)) if len(finite) > 1 else 0.0
                        crow[f"{col}_median"] = float(np.median(finite))
                        crow[f"{col}_q25"] = float(np.percentile(finite, 25))
                        crow[f"{col}_q75"] = float(np.percentile(finite, 75))
                    else:
                        for suf in ("mean", "std", "median", "q25", "q75"):
                            crow[f"{col}_{suf}"] = float("nan")
                    crow[f"{col}_fixed"] = float(sub_fix[col].iloc[0]) if len(sub_fix) else float("nan")
                curve_rows.append(crow)

                if r_idx in PRIMARY_ROUNDS:
                    for col in metrics_cols:
                        summary_rows.append({
                            "condition": cond,
                            "oracle": oracle_name,
                            "noise": noise_name,
                            "method": m_name,
                            "round": r_idx,
                            "metric": col,
                            "n_boot": len(sub_boot),
                            "boot_mean": crow[f"{col}_mean"],
                            "boot_std": crow[f"{col}_std"],
                            "boot_median": crow[f"{col}_median"],
                            "boot_q25": crow[f"{col}_q25"],
                            "boot_q75": crow[f"{col}_q75"],
                            "fixed_full_data": crow[f"{col}_fixed"],
                        })

    return pd.DataFrame(summary_rows), pd.DataFrame(curve_rows)


def generate_plots(df_curve: pd.DataFrame, fig_dir: Path):
    fig_dir.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({
        "font.size": 10,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.25,
    })

    conditions = [
        (fam, n_name)
        for _, (n_name, _) in enumerate(NOISE_LEVELS)
        for fam in oracles.ORACLE_FAMILIES
    ]

    for fam, n_name in conditions:
        cond = f"{fam}_{n_name}"
        sub = df_curve[df_curve["condition"] == cond]
        noise_label = "0% noise" if n_name == "noise0" else "5% mult. noise"

        fig, ax = plt.subplots(figsize=(6.2, 4.2))
        for m_name in methods.METHODS:
            sm = sub[sub["method"] == m_name].sort_values("round")
            st = METHOD_STYLE[m_name]
            r = sm["round"].values
            mean = sm["normalized_simple_regret_mean"].values
            sem = sm["normalized_simple_regret_std"].values / np.sqrt(sm["n_boot"].values)
            ax.plot(r, mean, color=st["color"], marker=st["marker"], ls=st["ls"], lw=st["lw"], label=st["label"])
            ax.fill_between(r, np.maximum(0.0, mean - sem), mean + sem, color=st["color"], alpha=0.12)
        ax.set_title(f"{fam} ({noise_label}) — Normalized Simple Regret [V14.2]")
        ax.set_xlabel("Active-Learning Round (2 experiments / round)")
        ax.set_ylabel("Normalized Simple Regret (mean ± SEM, n=30)")
        ax.set_xticks(range(1, ROUNDS + 1))
        ax.set_ylim(bottom=-0.02)
        ax.legend(frameon=False, fontsize=8.5, loc="upper right")
        fig.tight_layout()
        fig.savefig(fig_dir / f"regret_{cond}.png", dpi=220)
        plt.close(fig)

        fig, ax = plt.subplots(figsize=(6.2, 4.2))
        for m_name in methods.METHODS:
            if m_name == "Random":
                continue
            sm = sub[sub["method"] == m_name].sort_values("round")
            st = METHOD_STYLE[m_name]
            r = sm["round"].values
            mean = sm["ceiling_pred_error_mean"].values
            sem = sm["ceiling_pred_error_std"].values / np.sqrt(sm["n_boot"].values)
            ax.plot(r, mean, color=st["color"], marker=st["marker"], ls=st["ls"], lw=st["lw"], label=st["label"])
            ax.fill_between(r, np.maximum(0.0, mean - sem), mean + sem, color=st["color"], alpha=0.12)
        ax.set_title(f"{fam} ({noise_label}) — Ceiling Prediction Error [V14.2]")
        ax.set_xlabel("Active-Learning Round (2 experiments / round)")
        ax.set_ylabel("|Pred Max − Oracle Max| / Oracle Max (mean ± SEM, n=30)")
        ax.set_xticks(range(1, ROUNDS + 1))
        ax.set_ylim(bottom=-0.01)
        ax.legend(frameon=False, fontsize=8.5, loc="upper right")
        fig.tight_layout()
        fig.savefig(fig_dir / f"ceiling_error_{cond}.png", dpi=220)
        plt.close(fig)

    for metric, fname, ylabel in [
        ("normalized_simple_regret", "overview_regret_all_10_conditions.png", "Normalized Simple Regret"),
        ("ceiling_pred_error", "overview_ceiling_error_all_10_conditions.png", "Ceiling Prediction Error"),
    ]:
        fig, axes = plt.subplots(2, 5, figsize=(18.5, 6.8), sharex=True)
        for row_i, (n_name, _) in enumerate(NOISE_LEVELS):
            noise_label = "0% noise" if n_name == "noise0" else "5% noise"
            for col_i, fam in enumerate(oracles.ORACLE_FAMILIES):
                ax = axes[row_i, col_i]
                cond = f"{fam}_{n_name}"
                sub = df_curve[df_curve["condition"] == cond]
                for m_name in methods.METHODS:
                    if metric == "ceiling_pred_error" and m_name == "Random":
                        continue
                    sm = sub[sub["method"] == m_name].sort_values("round")
                    st = METHOD_STYLE[m_name]
                    r = sm["round"].values
                    mean = sm[f"{metric}_mean"].values
                    sem = sm[f"{metric}_std"].values / np.sqrt(sm["n_boot"].values)
                    ax.plot(r, mean, color=st["color"], marker=st["marker"], ms=4, ls=st["ls"], lw=st["lw"], label=st["label"])
                    ax.fill_between(r, np.maximum(0.0, mean - sem), mean + sem, color=st["color"], alpha=0.10)
                ax.set_title(f"{fam} ({noise_label})", fontsize=10)
                ax.set_xticks(range(1, ROUNDS + 1))
                ax.set_ylim(bottom=-0.01)
                if col_i == 0:
                    ax.set_ylabel(ylabel)
                if row_i == 1:
                    ax.set_xlabel("Round")
        handles, labels = axes[0, 0].get_legend_handles_labels()
        fig.legend(handles, labels, loc="lower center", ncol=len(labels), frameon=False, fontsize=10, bbox_to_anchor=(0.5, -0.01))
        fig.tight_layout(rect=[0, 0.04, 1, 1])
        fig.savefig(fig_dir / fname, dpi=240)
        plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description="Run KAEL V14.2 benchmark (5 methods, GP-UCB excluded).")
    parser.add_argument("--regen-oracles", action="store_true")
    parser.add_argument("--n-jobs", type=int, default=1)
    args = parser.parse_args()

    t_start = time.perf_counter()
    protocol_path = BASE_DIR / "protocol.json"
    protocol_sha_before = sha256_file(protocol_path)
    protocol = json.loads(protocol_path.read_text(encoding="utf-8"))
    master_seed = int(protocol["rng"]["master_seed"])

    for key, info in protocol["raw_data"].items():
        p = BASE_DIR.parent / info["path"]
        if not p.is_file():
            raise FileNotFoundError(f"Missing {p.name}. See README.md for inputs or run smoke.py.")
        if sha256_file(p) != info["sha256"]:
            raise ValueError(f"Input checksum mismatch for {key}")

    oracle_manifest_path = BASE_DIR / "oracles" / "oracle_hashes.json"
    if args.regen_oracles or not oracle_manifest_path.exists():
        oracle_manifest = oracles.generate_all_oracles(BASE_DIR, master_seed=master_seed, n_bootstraps=30, n_jobs=args.n_jobs)
    else:
        oracle_manifest = json.loads(oracle_manifest_path.read_text(encoding="utf-8"))
        for fam, info in oracle_manifest["oracle_files"].items():
            assert sha256_file(BASE_DIR.parent / info["path"]) == info["sha256"], f"Oracle hash mismatch for {fam}!"

    df_lit = pd.read_csv(BASE_DIR / "data" / "raw_literature_36.csv")
    df_pool = pd.read_csv(BASE_DIR / "data" / "candidate_pool_570.csv")
    lit_phi = df_lit["phi"].values.astype(float)
    lit_nv = df_lit["nv"].values.astype(float)
    lit_is_ccp = (df_lit["stacking"].values == "ccp").astype(int)
    lit_sigma = df_lit["sigma"].values.astype(float)
    lit_parsed = [methods.parse_erincl_fraction(f) for f in df_lit["formula"]]
    lit_is_erincl = np.array([x[0] for x in lit_parsed], dtype=bool)
    lit_xer = np.array([x[1] for x in lit_parsed], dtype=float)

    pool_phi = df_pool["phi"].values.astype(float)
    pool_nv = df_pool["nv"].values.astype(float)
    pool_xer = df_pool["er_fraction"].values.astype(float)
    pool_mu = np.array([pool_phi.mean(), pool_nv.mean()], dtype=float)
    pool_sd = np.array([pool_phi.std(), pool_nv.std()], dtype=float)
    pool_ids = df_pool["id"].tolist()
    init_idx = [pool_ids.index("Li3-Er1/1"), pool_ids.index("Li3-Er0/1")]

    oracle_data = {fam: json.loads((BASE_DIR / "oracles" / f"{fam}.json").read_text(encoding="utf-8")) for fam in oracles.ORACLE_FAMILIES}

    master_ss = np.random.SeedSequence(master_seed)
    _, bench_ss, stats_ss = master_ss.spawn(3)

    conditions = [(f"{fam}_{n_name}", fam, n_name, n_rel) for fam in oracles.ORACLE_FAMILIES for (n_name, n_rel) in NOISE_LEVELS]
    cond_ss_list = bench_ss.spawn(len(conditions))

    tasks = []
    for (cond_name, fam, n_name, n_rel), c_ss in zip(conditions, cond_ss_list):
        surfaces = oracle_data[fam]["bootstraps"] + [oracle_data[fam]["fixed"]]
        surf_ss_list = c_ss.spawn(len(surfaces))
        for surf, s_ss in zip(surfaces, surf_ss_list):
            tasks.append((cond_name, fam, n_name, n_rel, surf, s_ss))

    task_outputs = Parallel(n_jobs=args.n_jobs)(
        delayed(run_one_surface_methods)(
            cond_name, fam, n_name, n_rel, surf,
            lit_phi, lit_nv, lit_is_ccp, lit_sigma, lit_is_erincl, lit_xer,
            pool_phi, pool_nv, pool_xer, pool_mu, pool_sd, init_idx, s_ss
        )
        for cond_name, fam, n_name, n_rel, surf, s_ss in tasks
    )

    all_rows = []
    bench_keys = []
    for rows, keys in task_outputs:
        all_rows.extend(rows)
        bench_keys.extend(keys)

    df_raw = pd.DataFrame(all_rows)

    res_dir = BASE_DIR / "results"
    res_dir.mkdir(parents=True, exist_ok=True)
    df_raw.to_csv(res_dir / "raw_runs.csv", index=False)

    df_summary, df_curve = build_summary_and_curves(df_raw)
    df_summary.to_csv(res_dir / "summary.csv", index=False)
    df_curve.to_csv(res_dir / "curve_data.csv", index=False)

    df_boot = df_raw[df_raw["surface_type"] == "bootstrap"].copy()
    df_paired, stats_keys = compute_paired_comparisons(df_boot, stats_ss)
    df_paired.to_csv(res_dir / "paired_comparisons.csv", index=False)

    generate_plots(df_curve, res_dir / "figures")

    protocol_sha_after = sha256_file(protocol_path)
    assert protocol_sha_before == protocol_sha_after

    assert len(bench_keys) == len(set(bench_keys))
    assert len(stats_keys) == len(set(stats_keys))
    n_oracle_unique = int(oracle_manifest["distinct_oracle_spawn_keys"])
    total_distinct_seeds = n_oracle_unique + len(bench_keys) + len(stats_keys)

    parity_checks = {}
    all_parity_pass = True
    for cond_name, _, _, _ in conditions:
        s8 = df_summary[
            (df_summary["condition"] == cond_name)
            & (df_summary["round"] == 8)
            & (df_summary["metric"] == "normalized_simple_regret")
        ].set_index("method")
        r_nf = float(s8.loc["KAEL_no_formula", "boot_mean"])
        r_gp = float(s8.loc["GP_EI", "boot_mean"])
        ratio = max(r_nf, r_gp) / max(min(r_nf, r_gp), 1e-6) if max(r_nf, r_gp) > 0.005 else 1.0
        ok = (ratio <= 2.0) or (abs(r_nf - r_gp) <= 0.015)
        all_parity_pass = all_parity_pass and ok
        parity_checks[cond_name] = {
            "KAEL_no_formula_r8_mean": round(r_nf, 5),
            "GP_EI_r8_mean": round(r_gp, 5),
            "ratio": round(ratio, 3),
            "pass_within_2x": bool(ok),
        }

    elapsed = time.perf_counter() - t_start
    audit = {
        "protocol_version": protocol["protocol_version"],
        "protocol_sha256": protocol_sha_after,
        "elapsed_seconds": round(elapsed, 2),
        "methods": list(methods.METHODS),
        "total_raw_rows": int(len(df_raw)),
        "expected_raw_rows": 10 * 31 * 5 * 8,
        "complete_no_dropped_runs": int(len(df_raw)) == 10 * 31 * 5 * 8,
        "distinct_seeds": {
            "oracle_generation": n_oracle_unique,
            "benchmark_execution": len(bench_keys),
            "statistical_bootstrap_ci": len(stats_keys),
            "total_distinct_independent_seeds": total_distinct_seeds,
            "zero_collisions": True,
        },
        "oracle_isolation_verified": not oracle_manifest["ast_isolation_check"]["kael_imports_found"],
        "measured_phase_verification": oracle_manifest["measured_phase_verification"],
        "ablation_no_formula_vs_GP_EI_parity": parity_checks,
        "ablation_parity_all_pass": bool(all_parity_pass),
    }
    (res_dir / "audit_report.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")
    print(f"Completed V14.2 in {elapsed:.1f}s! Rows={len(df_raw)}, Distinct seeds={total_distinct_seeds:,}")


if __name__ == "__main__":
    main()
