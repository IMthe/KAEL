"""Isolated oracle surface generator for KAEL V14.2 benchmark.

Strictly independent of KAEL: imports zero KAEL modules and uses zero KAEL
symbolic expressions or predictions. Generates 30 bootstrap surfaces + 1 fixed
full-data descriptive surface for each of 5 oracle families (3 GP + 2 Non-GP).

Phase labelling rule:
- Already-measured compositions directly use their exact measured stacking label.
- Unmeasured Er-In-Cl candidates use LogisticRegression(C=10.0, class_weight="balanced")
  trained on standardized (x_Er, nv) of Er-In-Cl labelled records instead of (phi, nv).
"""
import ast
import hashlib
import json
import math
import re
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.exceptions import ConvergenceWarning
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel, Matern, RBF, RationalQuadratic, WhiteKernel
from sklearn.linear_model import LogisticRegression

ORACLE_FAMILIES = ("GP_RBF", "GP_RQ", "GP_Matern52", "RandomForest", "GradientBoosting")
SIGMA_FLOOR = 0.01


def _ss_to_int(ss: np.random.SeedSequence) -> int:
    return int(ss.generate_state(1, dtype=np.uint32)[0])


def parse_erincl_fraction(formula: str) -> tuple:
    """Return (is_erincl: bool, x_er: float) for a halide formula without importing KAEL."""
    def _expand(m):
        factor = float(m.group(2) or 1)
        return "".join(
            f"{e}{float(n or 1) * factor:g}" for e, n in re.findall(r"([A-Z][a-z]?)([0-9.]*)", m.group(1))
        )

    f = str(formula).replace("\u200b", "")
    while "(" in f:
        f = re.sub(r"\(([^()]*)\)([0-9.]*)", _expand, f)
    amounts = {}
    for e, n in re.findall(r"([A-Z][a-z]?)([0-9.]*)", f):
        amounts[e] = amounts.get(e, 0.0) + float(n or 1)
    anions = {k: v for k, v in amounts.items() if k in ("Cl", "Br", "I", "F", "O", "S")}
    metals = {k: v for k, v in amounts.items() if k not in ("Li", "Cl", "Br", "I", "F", "O", "S")}
    is_erincl = set(anions.keys()) == {"Cl"} and len(metals) > 0 and set(metals.keys()).issubset({"Er", "In"})
    tot_m = sum(metals.values())
    x_er = amounts.get("Er", 0.0) / tot_m if (is_erincl and tot_m > 0) else float("nan")
    return is_erincl, float(x_er)


def build_measured_pool_phase_map(df_all: pd.DataFrame, df_pool: pd.DataFrame) -> dict:
    """Map pool index -> exact measured phase (1.0 for ccp, 0.0 for hcp) for measured compositions."""
    pool_c = df_pool["c"].values.astype(float)
    pool_xer = df_pool["er_fraction"].values.astype(float)
    mapping = {}
    for _, r in df_all.iterrows():
        is_er, x_er = parse_erincl_fraction(r["formula"])
        if not is_er:
            continue
        hits = np.where((np.abs(pool_c - float(r["c"])) < 1e-6) & (np.abs(pool_xer - x_er) < 1e-6))[0]
        label = 1.0 if r["stacking"] == "ccp" else 0.0
        for h in hits:
            idx_h = int(h)
            if idx_h in mapping and mapping[idx_h] != label:
                raise RuntimeError(f"Conflicting measured phase labels at pool index {idx_h}")
            mapping[idx_h] = label
    return mapping


def _make_oracle_model(family: str, seed_int: int):
    if family == "GP_RBF":
        kernel = (
            ConstantKernel(1.0, (1e-3, 1e3))
            * RBF(length_scale=[1.0, 1.0, 1.0], length_scale_bounds=(1e-2, 1e2))
            + WhiteKernel(noise_level=0.05, noise_level_bounds=(1e-5, 1e1))
        )
        return GaussianProcessRegressor(
            kernel=kernel, normalize_y=True, n_restarts_optimizer=10, random_state=seed_int
        )
    if family == "GP_RQ":
        kernel = (
            ConstantKernel(1.0, (1e-3, 1e3))
            * RationalQuadratic(
                length_scale=1.0,
                alpha=1.0,
                length_scale_bounds=(1e-2, 1e2),
                alpha_bounds=(1e-2, 1e3),
            )
            + WhiteKernel(noise_level=0.05, noise_level_bounds=(1e-5, 1e1))
        )
        return GaussianProcessRegressor(
            kernel=kernel, normalize_y=True, n_restarts_optimizer=10, random_state=seed_int
        )
    if family == "GP_Matern52":
        kernel = (
            ConstantKernel(1.0, (1e-3, 1e3))
            * Matern(length_scale=[1.0, 1.0, 1.0], length_scale_bounds=(1e-2, 1e2), nu=2.5)
            + WhiteKernel(noise_level=0.05, noise_level_bounds=(1e-5, 1e1))
        )
        return GaussianProcessRegressor(
            kernel=kernel, normalize_y=True, n_restarts_optimizer=10, random_state=seed_int
        )
    if family == "RandomForest":
        return RandomForestRegressor(
            n_estimators=300, min_samples_leaf=2, max_features=None, random_state=seed_int
        )
    if family == "GradientBoosting":
        return GradientBoostingRegressor(
            n_estimators=150,
            max_depth=3,
            learning_rate=0.05,
            subsample=0.8,
            min_samples_leaf=2,
            random_state=seed_int,
        )
    raise ValueError(f"Unknown oracle family: {family}")


def _fit_one_surface(
    family: str,
    surface_type: str,
    replicate_id: int,
    df_all: pd.DataFrame,
    all_is_erincl: np.ndarray,
    all_x_er: np.ndarray,
    df_pool: pd.DataFrame,
    measured_pool_phase: dict,
    pool_mu: np.ndarray,
    pool_sd: np.ndarray,
    end_member_indices: list,
    resample_ss: np.random.SeedSequence,
    model_ss: np.random.SeedSequence,
) -> dict:
    warnings.filterwarnings("ignore", category=ConvergenceWarning)
    warnings.filterwarnings("ignore", category=RuntimeWarning)

    n = len(df_all)
    all_is_ccp = (df_all["stacking"].values == "ccp").astype(int)

    if surface_type == "fixed":
        idx = np.arange(n, dtype=int)
    else:
        rng = np.random.default_rng(resample_ss)
        while True:
            idx = rng.integers(0, n, size=n)
            y_sub = all_is_ccp[idx]
            er_sub = all_is_erincl[idx]
            n_ccp = int(y_sub.sum())
            n_er_ccp = int(y_sub[er_sub].sum())
            n_er_hcp = int((1 - y_sub[er_sub]).sum())
            if n_ccp >= 3 and (n - n_ccp) >= 3 and n_er_ccp >= 2 and n_er_hcp >= 2:
                break

    sub = df_all.iloc[idx]
    x_raw_phi_nv = sub[["phi", "nv"]].values.astype(float)
    y_phase = (sub["stacking"].values == "ccp").astype(int)
    y_sigma = sub["sigma"].values.astype(float)

    # V14.1 phase classifier: trained on (x_Er, nv) of Er-In-Cl records
    sub_er_mask = all_is_erincl[idx]
    x_phase_train = np.column_stack([all_x_er[idx][sub_er_mask], sub["nv"].values.astype(float)[sub_er_mask]])
    y_phase_train = y_phase[sub_er_mask]
    p_mu = x_phase_train.mean(axis=0)
    p_sd = np.maximum(x_phase_train.std(axis=0), 1e-12)
    clf = LogisticRegression(C=10.0, class_weight="balanced", max_iter=1000)
    clf.fit((x_phase_train - p_mu) / p_sd, y_phase_train)

    # Verify 100% accuracy on Er-In-Cl records for fixed full-data surface
    if surface_type == "fixed":
        pred_train = clf.predict((x_phase_train - p_mu) / p_sd)
        if not np.array_equal(pred_train, y_phase_train):
            raise RuntimeError("V14.1 (x_Er, nv) classifier failed 100% agreement on full Er-In-Cl records!")

    pool_raw_phi_nv = df_pool[["phi", "nv"]].values.astype(float)
    pool_raw_xer_nv = df_pool[["er_fraction", "nv"]].values.astype(float)
    pool_p_ccp = clf.predict_proba((pool_raw_xer_nv - p_mu) / p_sd)[:, 1]
    pool_is_ccp = (pool_p_ccp >= 0.5).astype(float)

    # Already-measured compositions directly use exact measured phase labels
    for p_idx, true_lbl in measured_pool_phase.items():
        pool_is_ccp[p_idx] = true_lbl

    pool_stacking = ["ccp" if v >= 0.5 else "hcp" for v in pool_is_ccp]

    # 3D regressor feature space (unchanged from V14)
    x_train = np.column_stack([(x_raw_phi_nv - pool_mu) / pool_sd, y_phase.astype(float)])
    x_pool = np.column_stack([(pool_raw_phi_nv - pool_mu) / pool_sd, pool_is_ccp])

    model_seed = _ss_to_int(model_ss)
    model = _make_oracle_model(family, model_seed)
    model.fit(x_train, y_sigma)

    sigma_pred = np.asarray(model.predict(x_pool), dtype=float)
    sigma_true = np.maximum(SIGMA_FLOOR, sigma_pred)

    f_star = float(np.max(sigma_true))
    f_init = float(max(sigma_true[i] for i in end_member_indices))
    k_top1 = math.ceil(0.01 * len(sigma_true))
    top1_threshold = float(np.sort(sigma_true)[-k_top1])
    n_top1 = int(np.sum(sigma_true >= top1_threshold - 1e-12))
    n_opt = int(np.sum(sigma_true >= f_star - 1e-12))

    return {
        "family": family,
        "surface_type": surface_type,
        "replicate_id": replicate_id,
        "bootstrap_indices": idx.tolist(),
        "resample_spawn_key": list(resample_ss.spawn_key),
        "model_spawn_key": list(model_ss.spawn_key),
        "model_seed_uint32": model_seed,
        "f_star": f_star,
        "f_init": f_init,
        "f_min": float(np.min(sigma_true)),
        "top1pct_threshold": top1_threshold,
        "n_top1pct": n_top1,
        "n_global_opt": n_opt,
        "pool_n_ccp": int(np.sum(pool_is_ccp >= 0.5)),
        "sigma_true": [round(float(v), 8) for v in sigma_true],
        "stacking_true": pool_stacking,
    }


def verify_no_kael_imports(source_path: Path) -> dict:
    tree = ast.parse(source_path.read_text(encoding="utf-8"))
    imports = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                imports.append(alias.name)
        elif isinstance(node, ast.ImportFrom):
            imports.append(node.module or "")
    forbidden = [m for m in imports if "kael" in m.lower() or "method" in m.lower()]
    if forbidden:
        raise RuntimeError(f"Forbidden imports in oracles.py: {forbidden}")
    return {"checked_file": str(source_path), "imports": sorted(set(imports)), "kael_imports_found": False}


def generate_all_oracles(
    base_dir: Path = Path(__file__).resolve().parent,
    master_seed: int = 2026121014,
    n_bootstraps: int = 30,
    n_jobs: int = 16,
) -> dict:
    ast_check = verify_no_kael_imports(Path(__file__).resolve())

    df_all = pd.read_csv(base_dir / "data" / "raw_all_47.csv")
    df_pool = pd.read_csv(base_dir / "data" / "candidate_pool_570.csv")

    parsed = [parse_erincl_fraction(f) for f in df_all["formula"]]
    all_is_erincl = np.array([x[0] for x in parsed], dtype=bool)
    all_x_er = np.array([x[1] for x in parsed], dtype=float)
    measured_pool_phase = build_measured_pool_phase_map(df_all, df_pool)

    pool_ids = df_pool["id"].tolist()
    assert len(measured_pool_phase) == 11, f"Expected 11 unique measured pool compositions, got {len(measured_pool_phase)}"

    pool_xy = df_pool[["phi", "nv"]].values.astype(float)
    pool_mu = pool_xy.mean(axis=0)
    pool_sd = pool_xy.std(axis=0)
    end_member_indices = [pool_ids.index("Li3-Er1/1"), pool_ids.index("Li3-Er0/1")]

    master_ss = np.random.SeedSequence(master_seed)
    oracle_branch_ss = master_ss.spawn(3)[0]
    family_ss_list = oracle_branch_ss.spawn(len(ORACLE_FAMILIES))

    out_dir = base_dir / "oracles"
    out_dir.mkdir(parents=True, exist_ok=True)

    tasks = []
    for fam, fam_ss in zip(ORACLE_FAMILIES, family_ss_list):
        surf_ss_list = fam_ss.spawn(n_bootstraps + 1)
        for b in range(n_bootstraps):
            r_ss, m_ss = surf_ss_list[b].spawn(2)
            tasks.append((fam, "bootstrap", b, r_ss, m_ss))
        r_ss_fix, m_ss_fix = surf_ss_list[n_bootstraps].spawn(2)
        tasks.append((fam, "fixed", -1, r_ss_fix, m_ss_fix))

    results = Parallel(n_jobs=n_jobs)(
        delayed(_fit_one_surface)(
            fam, stype, rep_id, df_all, all_is_erincl, all_x_er, df_pool,
            measured_pool_phase, pool_mu, pool_sd, end_member_indices, r_ss, m_ss
        )
        for fam, stype, rep_id, r_ss, m_ss in tasks
    )

    # Verify every single generated surface respects all 11 measured pool phase labels
    for res in results:
        st_arr = res["stacking_true"]
        for p_idx, true_lbl in measured_pool_phase.items():
            expected = "ccp" if true_lbl >= 0.5 else "hcp"
            assert st_arr[p_idx] == expected, f"Phase mismatch on {res['family']} {res['replicate_id']} at {pool_ids[p_idx]}"

    by_family = {fam: {"bootstraps": [], "fixed": None} for fam in ORACLE_FAMILIES}
    all_spawn_keys = set()
    for res in results:
        all_spawn_keys.add(tuple(res["resample_spawn_key"]))
        all_spawn_keys.add(tuple(res["model_spawn_key"]))
        if res["surface_type"] == "fixed":
            by_family[res["family"]]["fixed"] = res
        else:
            by_family[res["family"]]["bootstraps"].append(res)

    hashes = {}
    summary = {}
    for fam in ORACLE_FAMILIES:
        by_family[fam]["bootstraps"].sort(key=lambda x: x["replicate_id"])
        out_path = out_dir / f"{fam}.json"
        out_path.write_text(json.dumps(by_family[fam], indent=2), encoding="utf-8")
        hashes[fam] = {
            "path": out_path.relative_to(base_dir.parent).as_posix(),
            "sha256": hashlib.sha256(out_path.read_bytes()).hexdigest(),
            "n_bootstraps": len(by_family[fam]["bootstraps"]),
            "has_fixed": by_family[fam]["fixed"] is not None,
        }
        fstars = [s["f_star"] for s in by_family[fam]["bootstraps"]]
        finits = [s["f_init"] for s in by_family[fam]["bootstraps"]]
        gaps = [fs - fi for fs, fi in zip(fstars, finits)]
        summary[fam] = {
            "boot_f_star_mean": round(float(np.mean(fstars)), 4),
            "boot_f_star_min": round(float(np.min(fstars)), 4),
            "boot_f_star_max": round(float(np.max(fstars)), 4),
            "boot_gap_min": round(float(np.min(gaps)), 4),
            "fixed_f_star": round(by_family[fam]["fixed"]["f_star"], 4),
            "fixed_f_init": round(by_family[fam]["fixed"]["f_init"], 4),
            "fixed_n_top1pct": by_family[fam]["fixed"]["n_top1pct"],
            "fixed_n_global_opt": by_family[fam]["fixed"]["n_global_opt"],
            "fixed_pool_n_ccp": by_family[fam]["fixed"]["pool_n_ccp"],
        }

    manifest = {
        "protocol_version": "V14.2",
        "master_seed": master_seed,
        "distinct_oracle_spawn_keys": len(all_spawn_keys),
        "ast_isolation_check": ast_check,
        "measured_phase_verification": {
            "n_measured_pool_compositions_enforced": len(measured_pool_phase),
            "n_erincl_records": int(all_is_erincl.sum()),
        },
        "oracle_files": hashes,
        "surface_summary": summary,
    }
    manifest_path = out_dir / "oracle_hashes.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


if __name__ == "__main__":
    m = generate_all_oracles()
    print(json.dumps(m, indent=2))
