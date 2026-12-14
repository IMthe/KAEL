"""Five benchmark methods for KAEL V14.2.

Phase labels for measured candidates come from observations. A logistic
classifier uses observed Er-In-Cl records to estimate the unmeasured phases.
"""
import math
import re
import warnings

import numpy as np
from scipy.optimize import minimize
from scipy.stats import norm
from sklearn.exceptions import ConvergenceWarning
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel, Matern, WhiteKernel
from sklearn.linear_model import LogisticRegression

METHODS = ("KAEL", "KAEL_no_formula", "KAEL_no_AL", "GP_EI", "Random")
FORMULA_STARTS = 24
GP_RESTARTS = 10
EI_XI = 0.01
UCB_DELTA = 0.1
UCB_SCALE = 1.0 / 5.0


def _ss_to_int(ss: np.random.SeedSequence) -> int:
    return int(ss.generate_state(1, dtype=np.uint32)[0])


def parse_erincl_fraction(formula: str) -> tuple:
    """Return (is_erincl: bool, x_er: float) for a halide formula."""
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


def fit_phase_classifier_xer(xer_obs: np.ndarray, nv_obs: np.ndarray, is_ccp_obs: np.ndarray):
    """Shared regularized balanced logistic classifier on (x_Er, nv), trained ONLY on observed Er-In-Cl labels."""
    x = np.column_stack([xer_obs, nv_obs])
    mu = x.mean(axis=0)
    sd = np.maximum(x.std(axis=0), 1e-12)
    clf = LogisticRegression(C=10.0, class_weight="balanced", max_iter=1000)
    clf.fit((x - mu) / sd, is_ccp_obs.astype(int))
    return clf, mu, sd


def predict_phase_prob_xer(clf, mu: np.ndarray, sd: np.ndarray, xer: np.ndarray, nv: np.ndarray) -> np.ndarray:
    x = np.column_stack([xer, nv])
    return clf.predict_proba((x - mu) / sd)[:, 1]


def predict_kael_formula(
    theta: np.ndarray, phi: np.ndarray, nv: np.ndarray, is_ccp: np.ndarray
) -> np.ndarray:
    """Evaluate KAEL original exponential structure.

    theta = [A, k1, phi_h, k2, B, C, k3, phi_c, k4, n0]
    hcp: A * exp(-k1 * (phi_h - phi) - k2 * |nv - n0|)
    ccp: B + C * exp(-k3 * |phi - phi_c| - k4 * |nv - n0|)
    """
    A, k1, phi_h, k2, B, C, k3, phi_c, k4, n0 = theta
    out = np.empty_like(phi, dtype=float)
    mask_ccp = is_ccp.astype(bool)
    mask_hcp = ~mask_ccp

    if np.any(mask_hcp):
        arg_h = np.clip(-k1 * (phi_h - phi[mask_hcp]) - k2 * np.abs(nv[mask_hcp] - n0), -60.0, 60.0)
        out[mask_hcp] = A * np.exp(arg_h)
    if np.any(mask_ccp):
        arg_c = np.clip(-k3 * np.abs(phi[mask_ccp] - phi_c) - k4 * np.abs(nv[mask_ccp] - n0), -60.0, 60.0)
        out[mask_ccp] = B + C * np.exp(arg_c)
    return out


def fit_kael_formula(
    phi_obs: np.ndarray,
    nv_obs: np.ndarray,
    is_ccp_obs: np.ndarray,
    y_obs: np.ndarray,
    starts_ss: np.random.SeedSequence,
    n_starts: int = FORMULA_STARTS,
):
    """Joint multistart L-BFGS-B fit of all 10 KAEL parameters on currently observed records only."""
    mask_ccp = is_ccp_obs.astype(bool)
    mask_hcp = ~mask_ccp

    phi_h_arr = phi_obs[mask_hcp]
    nv_h_arr = nv_obs[mask_hcp]
    y_h_arr = y_obs[mask_hcp]

    phi_c_arr = phi_obs[mask_ccp]
    nv_c_arr = nv_obs[mask_ccp]
    y_c_arr = y_obs[mask_ccp]

    n_total = float(len(y_obs))
    h_phi_lo, h_phi_hi = float(np.min(phi_h_arr)), float(np.max(phi_h_arr))
    c_phi_lo, c_phi_hi = float(np.min(phi_c_arr)), float(np.max(phi_c_arr))
    nv_lo, nv_hi = float(np.min(nv_obs)), float(np.max(nv_obs))
    if h_phi_hi <= h_phi_lo:
        h_phi_hi = h_phi_lo + 1e-6
    if c_phi_hi <= c_phi_lo:
        c_phi_hi = c_phi_lo + 1e-6
    if nv_hi <= nv_lo:
        nv_hi = nv_lo + 1e-6

    y_h_max = max(float(np.max(y_h_arr)), 0.1)
    y_c_max = max(float(np.max(y_c_arr)), 0.1)
    y_c_mean = max(float(np.mean(y_c_arr)), 0.05)

    bounds = [
        (0.0, 5.0 * y_h_max),   # A
        (0.0, 200.0),           # k1
        (h_phi_lo, h_phi_hi),   # phi_h (strictly data-derived)
        (0.0, 100.0),           # k2
        (0.0, 2.0 * y_c_max),   # B
        (0.0, 5.0 * y_c_max),   # C
        (0.0, 500.0),           # k3
        (c_phi_lo, c_phi_hi),   # phi_c (strictly data-derived)
        (0.0, 100.0),           # k4
        (nv_lo, nv_hi),         # n0 (strictly data-derived)
    ]
    lo_vec = np.array([b[0] for b in bounds], dtype=float)
    hi_vec = np.array([b[1] for b in bounds], dtype=float)

    def mse_and_grad(theta):
        A, k1, phi_h, k2, B, C, k3, phi_c, k4, n0 = theta

        diff_nv_h = nv_h_arr - n0
        abs_nv_h = np.abs(diff_nv_h)
        raw_arg_h = -k1 * (phi_h - phi_h_arr) - k2 * abs_nv_h
        m_h = (raw_arg_h > -60.0) & (raw_arg_h < 60.0)
        arg_h = np.clip(raw_arg_h, -60.0, 60.0)
        exp_h = np.exp(arg_h)
        pred_h = A * exp_h
        r_h = pred_h - y_h_arr

        diff_phi_c = phi_c_arr - phi_c
        abs_phi_c = np.abs(diff_phi_c)
        diff_nv_c = nv_c_arr - n0
        abs_nv_c = np.abs(diff_nv_c)
        raw_arg_c = -k3 * abs_phi_c - k4 * abs_nv_c
        m_c = (raw_arg_c > -60.0) & (raw_arg_c < 60.0)
        arg_c = np.clip(raw_arg_c, -60.0, 60.0)
        exp_c = np.exp(arg_c)
        pred_c = B + C * exp_c
        r_c = pred_c - y_c_arr

        val = float((np.sum(r_h * r_h) + np.sum(r_c * r_c)) / n_total)
        if not math.isfinite(val):
            return 1e12, np.zeros(10, dtype=float)

        scale = 2.0 / n_total
        wh = scale * r_h * pred_h * m_h
        wc = scale * r_c * C * exp_c * m_c

        g_A = float(np.sum(scale * r_h * exp_h))
        g_k1 = float(np.sum(wh * (phi_h_arr - phi_h)))
        g_phi_h = float(np.sum(wh * (-k1)))
        g_k2 = float(np.sum(wh * (-abs_nv_h)))

        g_B = float(np.sum(scale * r_c))
        g_C = float(np.sum(scale * r_c * exp_c))
        g_k3 = float(np.sum(wc * (-abs_phi_c)))
        g_phi_c = float(np.sum(wc * (k3 * np.sign(diff_phi_c))))
        g_k4 = float(np.sum(wc * (-abs_nv_c)))

        g_n0 = float(
            np.sum(wh * (k2 * np.sign(diff_nv_h))) + np.sum(wc * (k4 * np.sign(diff_nv_c)))
        )
        grad = np.array([g_A, g_k1, g_phi_h, g_k2, g_B, g_C, g_k3, g_phi_c, g_k4, g_n0], dtype=float)
        if not np.all(np.isfinite(grad)):
            return 1e12, np.zeros(10, dtype=float)
        return val, grad

    child_ss_list = starts_ss.spawn(n_starts)
    used_keys = [tuple(cs.spawn_key) for cs in child_ss_list]

    best_x = None
    best_fun = math.inf
    h_phi_span = max(h_phi_hi - h_phi_lo, 1e-4)
    c_phi_span = max(c_phi_hi - c_phi_lo, 1e-4)
    nv_span = max(nv_hi - nv_lo, 1e-4)

    for cs in child_ss_list:
        rng = np.random.default_rng(cs)
        x0 = np.array([
            rng.uniform(0.1, 2.0) * y_h_max,
            math.exp(rng.uniform(math.log(0.5), math.log(100.0))),
            float(rng.choice(phi_h_arr)) + rng.normal(0.0, 0.1 * h_phi_span),
            math.exp(rng.uniform(math.log(0.05), math.log(30.0))),
            rng.uniform(0.0, 1.0) * y_c_mean,
            rng.uniform(0.1, 2.0) * y_c_max,
            math.exp(rng.uniform(math.log(0.5), math.log(150.0))),
            float(rng.choice(phi_c_arr)) + rng.normal(0.0, 0.1 * c_phi_span),
            math.exp(rng.uniform(math.log(0.05), math.log(30.0))),
            float(rng.choice(nv_obs)) + rng.normal(0.0, 0.1 * nv_span),
        ], dtype=float)
        x0 = np.clip(x0, lo_vec, hi_vec)
        sol = minimize(
            mse_and_grad,
            x0,
            method="L-BFGS-B",
            jac=True,
            bounds=bounds,
            options={"maxiter": 1000, "maxfun": 4000},
        )
        if np.all(np.isfinite(sol.x)) and sol.fun < best_fun:
            best_fun = float(sol.fun)
            best_x = sol.x.copy()

    if best_x is None:
        best_x = np.array([
            float(np.mean(y_h_arr)), 1.0, float(np.mean(phi_h_arr)), 1.0,
            float(np.mean(y_c_arr)), 0.0, 1.0, float(np.mean(phi_c_arr)), 1.0,
            float(np.mean(nv_obs)),
        ], dtype=float)
        best_x = np.clip(best_x, lo_vec, hi_vec)

    return best_x, used_keys


def make_gp_kernel():
    return (
        ConstantKernel(1.0, (1e-3, 1e3))
        * Matern(length_scale=[1.0, 1.0, 1.0], length_scale_bounds=(1e-2, 1e2), nu=2.5)
        + WhiteKernel(noise_level=0.05, noise_level_bounds=(1e-5, 1e1))
    )


def expected_improvement(mu: np.ndarray, sd: np.ndarray, best: float, xi: float = EI_XI) -> np.ndarray:
    gain = mu - best - xi
    safe_sd = np.maximum(sd, 1e-12)
    z = gain / safe_sd
    ei = gain * norm.cdf(z) + safe_sd * norm.pdf(z)
    ei = np.where(sd <= 1e-12, np.maximum(gain, 0.0), ei)
    return ei


def ucb_sqrt_beta(round_idx: int, pool_size: int = 570) -> float:
    """Srinivas et al. (2010) Section 6 round-increasing schedule (round_idx in 1..8)."""
    t = max(int(round_idx), 1)
    beta_t = UCB_SCALE * 2.0 * math.log(pool_size * (t ** 2) * (math.pi ** 2) / (6.0 * UCB_DELTA))
    return math.sqrt(beta_t)


def select_batch(
    method: str,
    round_idx: int,
    phi_obs: np.ndarray,
    nv_obs: np.ndarray,
    is_ccp_obs: np.ndarray,
    y_obs: np.ndarray,
    obs_is_erincl: np.ndarray,
    obs_xer: np.ndarray,
    best_measured: float,
    pool_phi: np.ndarray,
    pool_nv: np.ndarray,
    pool_xer: np.ndarray,
    pool_mu: np.ndarray,
    pool_sd: np.ndarray,
    measured_mask: np.ndarray,
    measured_phase: np.ndarray,
    round_ss: np.random.SeedSequence,
    batch_size: int = 2,
) -> dict:
    """Run one selection round for the specified method under V14.1 phase labelling."""
    warnings.filterwarnings("ignore", category=ConvergenceWarning)
    warnings.filterwarnings("ignore", category=RuntimeWarning)

    formula_ss, gp_ss, rand_ss = round_ss.spawn(3)
    used_keys = []

    if method == "Random":
        used_keys.append(tuple(rand_ss.spawn_key))
        rng = np.random.default_rng(rand_ss)
        avail = np.where(~measured_mask)[0]
        picks = rng.choice(avail, size=batch_size, replace=False).tolist()
        return {"picks": [int(i) for i in picks], "ceiling_pred": float("nan"), "used_spawn_keys": used_keys}

    # V14.1 shared phase classifier: (x_Er, nv) trained ONLY on currently observed Er-In-Cl labels
    clf, p_mu, p_sd = fit_phase_classifier_xer(
        obs_xer[obs_is_erincl], nv_obs[obs_is_erincl], is_ccp_obs[obs_is_erincl]
    )
    pool_p_ccp = predict_phase_prob_xer(clf, p_mu, p_sd, pool_xer, pool_nv)
    pool_is_ccp_pred = (pool_p_ccp >= 0.5).astype(int)

    # Already-measured pool compositions directly use their exact measured phase labels
    pool_is_ccp_pred[measured_mask] = measured_phase[measured_mask]
    pool_p_ccp_gp = pool_p_ccp.copy()
    pool_p_ccp_gp[measured_mask] = measured_phase[measured_mask].astype(float)

    # Consistent GP phase feature: classifier p_ccp for observed Er-In-Cl records,
    # exact measured phase (0.0/1.0) for non-Er-In-Cl literature records
    obs_phase_feat = is_ccp_obs.astype(float).copy()
    obs_phase_feat[obs_is_erincl] = predict_phase_prob_xer(
        clf, p_mu, p_sd, obs_xer[obs_is_erincl], nv_obs[obs_is_erincl]
    )

    x_obs = np.column_stack([
        (phi_obs - pool_mu[0]) / pool_sd[0],
        (nv_obs - pool_mu[1]) / pool_sd[1],
        obs_phase_feat,
    ])
    x_pool = np.column_stack([
        (pool_phi - pool_mu[0]) / pool_sd[0],
        (pool_nv - pool_mu[1]) / pool_sd[1],
        pool_p_ccp_gp,
    ])

    gp_seed = _ss_to_int(gp_ss)
    used_keys.append(tuple(gp_ss.spawn_key))

    if method in ("KAEL", "KAEL_no_AL"):
        theta, f_keys = fit_kael_formula(phi_obs, nv_obs, is_ccp_obs, y_obs, formula_ss)
        used_keys.extend(f_keys)
        prior_obs = predict_kael_formula(theta, phi_obs, nv_obs, is_ccp_obs)
        prior_pool = predict_kael_formula(theta, pool_phi, pool_nv, pool_is_ccp_pred)
        resid_obs = y_obs - prior_obs

        gp = GaussianProcessRegressor(
            kernel=make_gp_kernel(),
            normalize_y=False,
            n_restarts_optimizer=GP_RESTARTS,
            random_state=gp_seed,
        ).fit(x_obs, resid_obs)

        ceiling_pred = float(np.max(prior_pool))

        if method == "KAEL_no_AL":
            m_res, _ = gp.predict(x_pool, return_std=True)
            mu_post = prior_pool + m_res
            scores = mu_post.copy()
            scores[measured_mask] = -np.inf
            picks = np.argsort(-scores)[:batch_size].tolist()
            return {"picks": [int(i) for i in picks], "ceiling_pred": ceiling_pred, "used_spawn_keys": used_keys}

        chosen = []
        x_kb, r_kb = x_obs.copy(), resid_obs.copy()
        gp_kb = gp
        for b_idx in range(batch_size):
            m_res, sd = gp_kb.predict(x_pool, return_std=True)
            mu_post = prior_pool + m_res
            ei = expected_improvement(mu_post, sd, best_measured, xi=EI_XI)
            ei[measured_mask] = -np.inf
            for c_i in chosen:
                ei[c_i] = -np.inf
            pick = int(np.argmax(ei))
            chosen.append(pick)
            if b_idx < batch_size - 1:
                x_kb = np.vstack([x_kb, x_pool[pick : pick + 1]])
                r_kb = np.append(r_kb, m_res[pick])
                gp_kb = GaussianProcessRegressor(
                    kernel=gp.kernel_, optimizer=None, normalize_y=False
                ).fit(x_kb, r_kb)
        return {"picks": chosen, "ceiling_pred": ceiling_pred, "used_spawn_keys": used_keys}

    if method == "KAEL_no_formula":
        c0 = float(np.mean(y_obs))
        prior_obs = np.full(len(y_obs), c0, dtype=float)
        prior_pool = np.full(len(pool_phi), c0, dtype=float)
        resid_obs = y_obs - prior_obs

        gp = GaussianProcessRegressor(
            kernel=make_gp_kernel(),
            normalize_y=False,
            n_restarts_optimizer=GP_RESTARTS,
            random_state=gp_seed,
        ).fit(x_obs, resid_obs)

        chosen = []
        x_kb, r_kb = x_obs.copy(), resid_obs.copy()
        gp_kb = gp
        ceiling_pred = float("nan")
        for b_idx in range(batch_size):
            m_res, sd = gp_kb.predict(x_pool, return_std=True)
            mu_post = prior_pool + m_res
            if b_idx == 0:
                ceiling_pred = float(np.max(mu_post))
            ei = expected_improvement(mu_post, sd, best_measured, xi=EI_XI)
            ei[measured_mask] = -np.inf
            for c_i in chosen:
                ei[c_i] = -np.inf
            pick = int(np.argmax(ei))
            chosen.append(pick)
            if b_idx < batch_size - 1:
                x_kb = np.vstack([x_kb, x_pool[pick : pick + 1]])
                r_kb = np.append(r_kb, m_res[pick])
                gp_kb = GaussianProcessRegressor(
                    kernel=gp.kernel_, optimizer=None, normalize_y=False
                ).fit(x_kb, r_kb)
        return {"picks": chosen, "ceiling_pred": ceiling_pred, "used_spawn_keys": used_keys}

    if method in ("GP_EI", "GP_UCB"):
        gp = GaussianProcessRegressor(
            kernel=make_gp_kernel(),
            normalize_y=True,
            n_restarts_optimizer=GP_RESTARTS,
            random_state=gp_seed,
        ).fit(x_obs, y_obs)

        sqrt_beta = ucb_sqrt_beta(round_idx, len(pool_phi)) if method == "GP_UCB" else 0.0
        chosen = []
        x_kb, y_kb = x_obs.copy(), y_obs.copy()
        gp_kb = gp
        ceiling_pred = float("nan")
        for b_idx in range(batch_size):
            mu_post, sd = gp_kb.predict(x_pool, return_std=True)
            if b_idx == 0:
                ceiling_pred = float(np.max(mu_post))
            if method == "GP_EI":
                acq = expected_improvement(mu_post, sd, best_measured, xi=EI_XI)
            else:
                acq = mu_post + sqrt_beta * sd
            acq[measured_mask] = -np.inf
            for c_i in chosen:
                acq[c_i] = -np.inf
            pick = int(np.argmax(acq))
            chosen.append(pick)
            if b_idx < batch_size - 1:
                x_kb = np.vstack([x_kb, x_pool[pick : pick + 1]])
                y_kb = np.append(y_kb, mu_post[pick])
                gp_kb = GaussianProcessRegressor(
                    kernel=gp.kernel_, optimizer=None, normalize_y=True
                ).fit(x_kb, y_kb)
        return {"picks": chosen, "ceiling_pred": ceiling_pred, "used_spawn_keys": used_keys}

    raise ValueError(f"Unknown method: {method}")
