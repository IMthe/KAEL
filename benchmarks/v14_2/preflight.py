"""Pre-flight verification tests for KAEL V14.2 benchmark."""
import ast
import time
from pathlib import Path

import numpy as np
import pandas as pd

import methods
import oracles


def test_no_paper_constants():
    src = (Path(__file__).parent / "methods.py").read_text(encoding="utf-8")
    tree = ast.parse(src)
    forbidden = {1.76, 1.7600, 1.762, 1.7620, 0.2, 0.20}
    found = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            for fval in forbidden:
                if abs(float(node.value) - fval) < 1e-9:
                    found.append((node.lineno, node.value))
    assert not found, f"Forbidden paper constants found in methods.py: {found}"
    print("[PASS] Zero paper constants (1.7600, 1.7620, 0.20) in v14_2/methods.py")


def test_oracle_isolation():
    res = oracles.verify_no_kael_imports(Path(__file__).parent / "oracles.py")
    assert not res["kael_imports_found"]
    print(f"[PASS] v14_2/oracles.py isolated: imports={res['imports']}")


def test_erincl_phase_fit():
    df47 = pd.read_csv(Path(__file__).parent / "data" / "raw_all_47.csv")
    parsed = [methods.parse_erincl_fraction(f) for f in df47["formula"]]
    is_er = np.array([x[0] for x in parsed], dtype=bool)
    x_er = np.array([x[1] for x in parsed], dtype=float)
    y = (df47["stacking"].values == "ccp").astype(int)

    clf, mu, sd = methods.fit_phase_classifier_xer(x_er[is_er], df47["nv"].values[is_er], y[is_er])
    p_er = methods.predict_phase_prob_xer(clf, mu, sd, x_er[is_er], df47["nv"].values[is_er])
    pred_er = (p_er >= 0.5).astype(int)
    assert np.array_equal(pred_er, y[is_er]), "Classifier failed 100% match on Er-In-Cl records!"
    print(f"[PASS] Phase fit agrees with all {is_er.sum()} Er-In-Cl training labels")


def test_ablation_parity_on_synthetic_surface():
    df_lit = pd.read_csv(Path(__file__).parent / "data" / "raw_literature_36.csv")
    df_pool = pd.read_csv(Path(__file__).parent / "data" / "candidate_pool_570.csv")
    lit_parsed = [methods.parse_erincl_fraction(f) for f in df_lit["formula"]]
    lit_is_er = np.array([x[0] for x in lit_parsed], dtype=bool)
    lit_xer = np.array([x[1] for x in lit_parsed], dtype=float)

    pool_phi = df_pool["phi"].values.astype(float)
    pool_nv = df_pool["nv"].values.astype(float)
    pool_xer = df_pool["er_fraction"].values.astype(float)
    pool_mu = np.array([pool_phi.mean(), pool_nv.mean()])
    pool_sd = np.array([pool_phi.std(), pool_nv.std()])

    synth_ccp = (pool_xer <= 0.65).astype(int)
    synth_sigma = np.where(
        synth_ccp == 1,
        1.1 + 2.0 * np.exp(-35.0 * np.abs(pool_phi - 1.765) - 2.0 * np.abs(pool_nv - 0.15)),
        0.5 * np.exp(-12.0 * (1.755 - pool_phi) - 4.0 * np.abs(pool_nv - 0.15)),
    )
    f_star = float(synth_sigma.max())
    pool_ids = df_pool["id"].tolist()
    init_idx = [pool_ids.index("Li3-Er1/1"), pool_ids.index("Li3-Er0/1")]
    f_init = float(max(synth_sigma[i] for i in init_idx))

    all_keys = []
    regrets = {}
    t0 = time.perf_counter()
    base_ss = np.random.SeedSequence(1234567)
    m_ss_list = base_ss.spawn(len(methods.METHODS))

    for m_name, m_ss in zip(methods.METHODS, m_ss_list):
        phi_obs = np.concatenate([df_lit["phi"].values, pool_phi[init_idx]])
        nv_obs = np.concatenate([df_lit["nv"].values, pool_nv[init_idx]])
        is_ccp_obs = np.concatenate([(df_lit["stacking"].values == "ccp").astype(int), synth_ccp[init_idx]])
        y_obs = np.concatenate([df_lit["sigma"].values, synth_sigma[init_idx]])
        obs_is_er = np.concatenate([lit_is_er, np.array([True, True], dtype=bool)])
        obs_xer = np.concatenate([lit_xer, pool_xer[init_idx]])

        measured = np.zeros(len(pool_phi), dtype=bool)
        measured[init_idx] = True
        measured_phase = np.full(len(pool_phi), -1, dtype=int)
        measured_phase[init_idx] = synth_ccp[init_idx]

        best_true = f_init
        best_meas = f_init
        r_ss_list = m_ss.spawn(8)
        for r in range(1, 9):
            res = methods.select_batch(
                m_name, r, phi_obs, nv_obs, is_ccp_obs, y_obs, obs_is_er, obs_xer,
                best_meas, pool_phi, pool_nv, pool_xer, pool_mu, pool_sd,
                measured, measured_phase, r_ss_list[r - 1], batch_size=2
            )
            all_keys.extend(res["used_spawn_keys"])
            for p in res["picks"]:
                assert not measured[p], f"{m_name} re-picked {p}"
                measured[p] = True
                measured_phase[p] = synth_ccp[p]
                phi_obs = np.append(phi_obs, pool_phi[p])
                nv_obs = np.append(nv_obs, pool_nv[p])
                is_ccp_obs = np.append(is_ccp_obs, synth_ccp[p])
                y_obs = np.append(y_obs, synth_sigma[p])
                obs_is_er = np.append(obs_is_er, True)
                obs_xer = np.append(obs_xer, pool_xer[p])
                best_true = max(best_true, float(synth_sigma[p]))
                best_meas = max(best_meas, float(synth_sigma[p]))
        regrets[m_name] = (f_star - best_true) / (f_star - f_init)

    dt = time.perf_counter() - t0
    assert len(all_keys) == len(set(all_keys))
    print(f"[PASS] All {len(methods.METHODS)} methods ran 8 rounds in {dt:.2f}s; unique spawn keys={len(all_keys)}")
    for k, v in regrets.items():
        print(f"  Synthetic Round-8 NSR | {k:16s}: {v:.5f}")
    r_nf, r_gp = regrets["KAEL_no_formula"], regrets["GP_EI"]
    assert abs(r_nf - r_gp) < 0.05 or (max(r_nf, r_gp) / max(min(r_nf, r_gp), 1e-6) <= 2.0)
    print(f"[PASS] KAEL_no_formula ({r_nf:.5f}) matches GP_EI ({r_gp:.5f})")


if __name__ == "__main__":
    test_no_paper_constants()
    test_oracle_isolation()
    test_erincl_phase_fit()
    test_ablation_parity_on_synthetic_surface()
    print("ALL V14.2 PRE-FLIGHT CHECKS PASSED!")
