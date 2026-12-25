"""
Stage 20C (v2): Thermodynamic Wigner's Friend — Exact Zeno-Wigner Complementarity Law
=====================================================================================
Exact ULE KMS open-system verification of Theorem 20C from:
    papers/multi_observer/stage20_multi_observer_scale_relativity_draft.md

Note: Original v1 failure archive `stage20c_wigner_thermo_complementarity_v1_failed.json`
is preserved untouched.

Experiments:
  - Exp 1: Polar decomposition exactness V_W^max(t) === ||rho_01^(SR1)(t)||_1
           & 2-level tunneling doublet complementarity Gamma_W * Gamma_Zeno^(F) = Delta^2
           + long-time Zeno coherence tail V_W^(tail)(t) across Gamma_W/Delta in [15, 100].
  - Exp 2: Full N_R1=4 (16-dim / 256-dim exact ULE superoperator) contrast between
           complete local bath {Z_a^L, X_a^L} and collective bath {M_R1} (N_R vs N_R^2
           fast decoherence ratio + dressed matrix-element audit).
  - Exp 3: Full ULE across N_R1 = 2..5 (seed=123), explicitly classifying the Zeno
           Exceptional Point bifurcation (Gamma_W <= 2*Delta underdamped vs
           Gamma_W > 2*Delta overdamped Zeno tail) and verifying <2% accuracy on N_R=4,5
           plus V_tail(5)/V_tail(4) < 1e-2.
  - Exp 3b: 40-seed disorder ensemble (seeds 100..139, N_R1 = 2..6) verifying monotonic
            exponential suppression of median Delta/Gamma_W_eff across N_R=3..6 with
            median(6)/median(3) < 1e-2 and median(6)/median(4) < 2e-2.
  - Exp 4: Dual-track pure parity-even {X_a^L} bath audit (Track a strict Z2 identity;
           Track b generic Z2-breaking Arrhenius suppression & coexistence with Sigma_F > 0).
"""

import json
import math
import os
import sys
import time
import numpy as np
from scipy.linalg import expm, svd
from scipy.special import expit

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = os.path.join(BASE_DIR, "results_stage20")
os.makedirs(OUT_DIR, exist_ok=True)

I2 = np.eye(2, dtype=complex)
SX = np.array([[0, 1], [1, 0]], dtype=complex)
SY = np.array([[0, -1j], [1j, 0]], dtype=complex)
SZ = np.array([[1, 0], [0, -1]], dtype=complex)


def kron_list(ops):
    out = ops[0]
    for op in ops[1:]:
        out = np.kron(out, op)
    return out


def von_neumann_entropy_nats(rho):
    evals = np.linalg.eigvalsh(0.5 * (rho + rho.conj().T))
    evals = evals[evals > 1e-15]
    return float(-np.sum(evals * np.log(evals)))


def trace_norm(A):
    return float(np.sum(svd(A, compute_uv=False)))


def polar_unitary_visibility(rho01):
    """
    Construct optimal polar-decomposition branch unitary U_opt = W_L W_R^dagger
    and evaluate local <sigma_S^x>(phi=0) = Re Tr(U_opt^dagger rho01).
    """
    W_L, _, W_Rh = svd(rho01, full_matrices=True)
    U_opt = W_L @ W_Rh
    # Verify unitarity
    assert np.linalg.norm(U_opt.conj().T @ U_opt - np.eye(rho01.shape[0])) < 1e-13
    val = np.trace(U_opt.conj().T @ rho01)
    return float(np.real(val)), float(abs(np.imag(val)))


def build_register_base(N_R=4, seed=123):
    """Exact Stage 18B/19A zero-uniform-bias all-to-all disordered Z2-symmetric H_scr (RMS=1)."""
    d_R = 2 ** N_R
    X_list, Y_list, Z_list = [], [], []
    M_R = np.zeros((d_R, d_R), dtype=complex)
    for a in range(N_R):
        ox = [I2] * N_R
        ox[a] = SX
        X_list.append(kron_list(ox))
        oy = [I2] * N_R
        oy[a] = SY
        Y_list.append(kron_list(oy))
        oz = [I2] * N_R
        oz[a] = SZ
        Za = kron_list(oz)
        Z_list.append(Za)
        M_R += Za

    rng = np.random.default_rng(seed)
    H_scr = np.zeros((d_R, d_R), dtype=complex)
    hx = rng.uniform(-0.75, 0.75, size=N_R)
    hx = hx - np.mean(hx)
    for a in range(N_R):
        H_scr += hx[a] * X_list[a]

    std_diag = 0.8 / math.sqrt(N_R)
    std_yz = 0.6 / math.sqrt(N_R)
    for a in range(N_R):
        for b in range(a + 1, N_R):
            H_scr += rng.normal(0.0, std_diag) * (X_list[a] @ X_list[b])
            H_scr += rng.normal(0.0, std_diag) * (Y_list[a] @ Y_list[b])
            H_scr += rng.normal(0.0, std_diag) * (Z_list[a] @ Z_list[b])
            H_scr += rng.normal(0.0, std_yz) * (Y_list[a] @ Z_list[b])
            H_scr += rng.normal(0.0, std_yz) * (Z_list[a] @ Y_list[b])

    P_Z2 = kron_list([SX] * N_R)
    assert np.linalg.norm(H_scr @ P_Z2 - P_Z2 @ H_scr) < 1e-12
    rms = float(np.linalg.norm(H_scr, "fro") / math.sqrt(d_R))
    H_scr /= rms

    neel_p = np.zeros(d_R, dtype=complex)
    neel_p[0] = 1.0
    neel_m = np.zeros(d_R, dtype=complex)
    neel_m[-1] = 1.0
    return M_R, H_scr, X_list, Z_list, P_Z2, neel_p, neel_m


def build_generic_scrambler(H_scr_z2, Z_list, P_Z2, neel_p, neel_m, eps_z=0.6, z_seed=2026):
    """Exact Stage 20B zero-sum longitudinal Z2-breaking disorder (RMS-normalized)."""
    N_R = len(Z_list)
    d_R = H_scr_z2.shape[0]
    rng_z = np.random.default_rng(z_seed)
    hz = rng_z.uniform(-1.0, 1.0, size=N_R)
    hz = hz - np.mean(hz)
    H_odd = np.zeros((d_R, d_R), dtype=complex)
    for a in range(N_R):
        H_odd += hz[a] * Z_list[a]
    H_odd /= float(np.linalg.norm(H_odd, "fro") / math.sqrt(d_R))
    assert np.linalg.norm(H_odd @ neel_p) < 1e-14
    assert np.linalg.norm(H_odd @ neel_m) < 1e-14
    assert np.linalg.norm(H_odd @ P_Z2 + P_Z2 @ H_odd) < 1e-14
    H_gen = H_scr_z2 + eps_z * H_odd
    H_gen /= float(np.linalg.norm(H_gen, "fro") / math.sqrt(d_R))
    return H_gen


def kms_spectral_J(omega, beta_1, gamma_B, tau_B):
    """J(w) = 2*gamma_B / (1 + exp(-beta_1*w)) * exp(-w^2*tau_B^2/2)."""
    return 2.0 * gamma_B * expit(beta_1 * omega) * np.exp(-0.5 * (omega ** 2) * (tau_B ** 2))


def build_ule_jump_ops(evals, evecs, X_ops, beta_1, gamma_B, tau_B):
    omega_mat = evals[None, :] - evals[:, None]
    sqrt_J = np.sqrt(np.maximum(kms_spectral_J(omega_mat, beta_1, gamma_B, tau_B), 0.0))
    jumps = []
    for X_op in X_ops:
        X_eig = evecs.conj().T @ X_op @ evecs
        L_eig = sqrt_J * X_eig
        jumps.append(evecs @ L_eig @ evecs.conj().T)
    return jumps


def build_liouvillian(H, jump_ops):
    d = H.shape[0]
    Id = np.eye(d, dtype=complex)
    L_sup = -1j * (np.kron(Id, H) - np.kron(H.T, Id))
    for L in jump_ops:
        LdL = L.conj().T @ L
        L_sup += np.kron(L.conj(), L) - 0.5 * np.kron(Id, LdL) - 0.5 * np.kron(LdL.T, Id)
    return L_sup


def evolve_superop(U_sup, A0):
    d = A0.shape[0]
    return (U_sup @ A0.reshape((d * d,), order="F")).reshape((d, d), order="F")


def evolve_ule_rk4(H, jump_ops, A0, t_total, n_steps):
    """Exact matrix-level RK4 integration of dot(A) = -i[H,A] + sum D[L](A) for d=32 (N_R=5)."""
    LdLs = [L.conj().T @ L for L in jump_ops]
    dt = t_total / float(n_steps)

    def rhs(A):
        out = -1j * (H @ A - A @ H)
        for L, LdL in zip(jump_ops, LdLs):
            out += L @ A @ L.conj().T - 0.5 * (LdL @ A + A @ LdL)
        return out

    A = A0.copy()
    for _ in range(n_steps):
        k1 = rhs(A)
        k2 = rhs(A + 0.5 * dt * k1)
        k3 = rhs(A + 0.5 * dt * k2)
        k4 = rhs(A + dt * k3)
        A = A + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
    return A


def get_dressed_doublet_pointers(H_R, M_R):
    """
    Identify exact low-energy tunneling doublet |E_0>, |E_1> and construct
    dressed pointer states |Neel_+~>, |Neel_-~> maximizing <M_R> = +/- |<E_0|M_R|E_1>|.
    """
    evals, evecs = np.linalg.eigh(H_R)
    e0, e1 = evecs[:, 0], evecs[:, 1]
    Delta = float(evals[1] - evals[0])
    m01 = complex(np.vdot(e0, M_R @ e1))
    # Fix relative phase of e1 so <E_0|M_R|E_1> is real and positive
    if abs(m01) > 1e-14:
        e1 = e1 * np.exp(-1j * np.angle(m01))
    neel_p_dr = (e0 + e1) / math.sqrt(2.0)
    neel_m_dr = (e0 - e1) / math.sqrt(2.0)
    # Ensure neel_p_dr has positive <M_R>
    if float(np.real(np.vdot(neel_p_dr, M_R @ neel_p_dr))) < 0:
        neel_p_dr, neel_m_dr = neel_m_dr, neel_p_dr
    return evals, evecs, e0, e1, Delta, neel_p_dr, neel_m_dr


# ---------------------------------------------------------------------------
# Exp 1: 2-Level Tunneling Doublet Exact Complementarity & Zeno Tail
# ---------------------------------------------------------------------------
def run_exp1_doublet():
    Delta = 0.02136  # Exact Stage 19A N_R=4 tunneling splitting
    beta_1 = 0.05    # Pi_beta = 1.07e-3 << 1 (strict mid-T doublet regime)
    tau_B = 0.15

    H_dbl = -0.5 * Delta * SZ
    evals_d, evecs_d = np.linalg.eigh(H_dbl)
    neel_p_d = np.array([1.0, 1.0], dtype=complex) / math.sqrt(2.0)
    neel_m_d = np.array([1.0, -1.0], dtype=complex) / math.sqrt(2.0)
    rho01_0 = np.outer(neel_p_d, neel_m_d.conj())

    ratios = [15.0, 20.0, 30.0, 50.0, 100.0]
    records = []
    max_comp_rel_err = 0.0
    max_tail_rel_err = 0.0
    max_exact_curve_err = 0.0
    max_polar_err = 0.0

    # Save full time trace at Gamma_W/Delta = 20 for publication figure
    trace_ratio20 = []

    for r in ratios:
        Gamma_W = r * Delta
        gamma_B_eff = 0.5 * Gamma_W  # single tau_x channel: Gamma_W = 2 * gamma_B_eff
        jumps = build_ule_jump_ops(evals_d, evecs_d, [SX], beta_1, gamma_B_eff, tau_B)
        L_sup = build_liouvillian(H_dbl, jumps)

        # Extract exact eigenvalues of L_sup
        l_evals = np.linalg.eigvals(L_sup)
        # Real decay rates sorted ascending: 0, Gamma_Zeno, Gamma_+, Gamma_W
        rates = sorted([float(-ev.real) for ev in l_evals if abs(ev.imag) < 1e-10])
        # Nonzero slowest rate is Gamma_Zeno^(F)
        Gamma_Zeno_num = next(rt for rt in rates if rt > 1e-12)
        Gamma_Zeno_asymp = (Delta ** 2) / Gamma_W
        comp_prod = Gamma_W * Gamma_Zeno_num / (Delta ** 2)
        comp_rel_err = abs(comp_prod - 1.0)
        max_comp_rel_err = max(max_comp_rel_err, comp_rel_err)

        # Evaluate Zeno tail at t_tail = 12 / Gamma_W (fast transient e^{-12} ~ 6e-6)
        t_tail = 12.0 / Gamma_W
        U_tail = expm(L_sup * t_tail)
        rho01_t = evolve_superop(U_tail, rho01_0)
        V_num = trace_norm(rho01_t)
        V_pol, V_pol_im = polar_unitary_visibility(rho01_t)
        max_polar_err = max(max_polar_err, abs(V_pol - V_num), V_pol_im)

        # Exact closed form from Theorem 20C(3) and asymptotic Zeno tail
        Omega_Z = math.sqrt(Gamma_W ** 2 - 4.0 * Delta ** 2)
        Gp = 0.5 * (Gamma_W + Omega_Z)
        Gm = 0.5 * (Gamma_W - Omega_Z)
        v_t = (Gp * math.exp(-Gp * t_tail) - Gm * math.exp(-Gm * t_tail)) / (2.0 * Omega_Z)
        w_t = Delta * (math.exp(-Gm * t_tail) - math.exp(-Gp * t_tail)) / (2.0 * Omega_Z)
        V_exact_closed = 2.0 * math.sqrt(v_t ** 2 + w_t ** 2)
        V_tail_asymp = (Delta / Gamma_W) * math.exp(-Gamma_Zeno_asymp * t_tail)

        tail_rel_err = abs(V_num - V_tail_asymp) / V_tail_asymp
        exact_curve_err = abs(V_num - V_exact_closed) / V_exact_closed
        max_tail_rel_err = max(max_tail_rel_err, tail_rel_err)
        max_exact_curve_err = max(max_exact_curve_err, exact_curve_err)

        records.append({
            "Gamma_W_over_Delta": r,
            "Gamma_W": Gamma_W,
            "Gamma_Zeno_num": Gamma_Zeno_num,
            "Gamma_Zeno_asymp": Gamma_Zeno_asymp,
            "product_over_Delta2": comp_prod,
            "comp_rel_err": comp_rel_err,
            "t_tail": t_tail,
            "V_W_num": V_num,
            "V_W_exact_closed": V_exact_closed,
            "V_W_tail_asymp": V_tail_asymp,
            "tail_rel_err": tail_rel_err,
            "exact_curve_rel_err": exact_curve_err,
            "polar_abs_err": abs(V_pol - V_num),
        })

        if abs(r - 20.0) < 1e-9:
            t_grid = np.concatenate([np.linspace(0.0, 15.0 / Gamma_W, 45), np.linspace(16.0 / Gamma_W, 120.0 / Gamma_W, 35)])
            for tt in t_grid:
                rt_mat = evolve_superop(expm(L_sup * float(tt)), rho01_0)
                vn = trace_norm(rt_mat)
                vt = (Gp * math.exp(-Gp * float(tt)) - Gm * math.exp(-Gm * float(tt))) / (2.0 * Omega_Z)
                wt = Delta * (math.exp(-Gm * float(tt)) - math.exp(-Gp * float(tt))) / (2.0 * Omega_Z)
                ve = 2.0 * math.sqrt(vt ** 2 + wt ** 2)
                vas = (Delta / Gamma_W) * math.exp(-Gamma_Zeno_asymp * float(tt))
                vfast = math.exp(-Gamma_W * float(tt))
                trace_ratio20.append({
                    "t": float(tt),
                    "Gamma_W_t": float(Gamma_W * tt),
                    "V_W_num": vn,
                    "V_W_exact": ve,
                    "V_W_tail_asymp": vas,
                    "exp_minus_GammaW_t": vfast,
                })

    return records, trace_ratio20, {
        "max_comp_rel_err": max_comp_rel_err,
        "max_tail_rel_err": max_tail_rel_err,
        "max_exact_curve_rel_err": max_exact_curve_err,
        "max_polar_err": max_polar_err,
    }


# ---------------------------------------------------------------------------
# Exp 2: Full N_R=4 (16-dim) Complete Local vs Collective Bath (N_R vs N_R^2)
# ---------------------------------------------------------------------------
def run_exp2_nr4_baths():
    N_R = 4
    kappa_1 = 0.35
    J_scr = 0.70
    gamma_B = 0.05
    tau_B = 0.15
    beta_1 = 3.0

    M_R, H_scr, X_list, Z_list, P_Z2, neel_p, neel_m = build_register_base(N_R=N_R, seed=123)
    H_R = -kappa_1 * (M_R @ M_R) + J_scr * H_scr
    evals, evecs, e0, e1, Delta, neel_p_dr, neel_m_dr = get_dressed_doublet_pointers(H_R, M_R)

    # Dressed matrix elements audit (Red-Team Trap 3)
    z01_sq = [float(abs(np.vdot(e0, Za @ e1)) ** 2) for Za in Z_list]
    m01_sq = float(abs(np.vdot(e0, M_R @ e1)) ** 2)
    Gamma_W_loc_bare = 2.0 * gamma_B * N_R
    Gamma_W_coll_bare = 2.0 * gamma_B * (N_R ** 2)
    Gamma_W_loc_dressed = 2.0 * gamma_B * sum(z01_sq)
    Gamma_W_coll_dressed = 2.0 * gamma_B * m01_sq
    p_exc_bare = 1.0 - float(abs(np.vdot(neel_p_dr, neel_p)) ** 2)

    # Build exact 256x256 ULE superoperators
    jumps_loc = build_ule_jump_ops(evals, evecs, Z_list + X_list, beta_1, gamma_B, tau_B)
    jumps_coll = build_ule_jump_ops(evals, evecs, [M_R], beta_1, gamma_B, tau_B)
    L_loc = build_liouvillian(H_R, jumps_loc)
    L_coll = build_liouvillian(H_R, jumps_coll)

    rho01_dr = np.outer(neel_p_dr, neel_m_dr.conj())
    rho01_bare = np.outer(neel_p, neel_m.conj())

    # Fit fast decay rate on short times [0, 0.8 / Gamma_W_bare] using dressed doublet state
    def fit_fast_rate(L_sup, rho01_init, t_max):
        ts = np.linspace(0.05 * t_max, t_max, 8)
        vs = [trace_norm(evolve_superop(expm(L_sup * float(t)), rho01_init)) for t in ts]
        slope = float(np.polyfit(ts, np.log(vs), 1)[0])
        return -slope, ts, vs

    rate_loc_dr, _, _ = fit_fast_rate(L_loc, rho01_dr, 0.8 / Gamma_W_loc_bare)
    rate_coll_dr, _, _ = fit_fast_rate(L_coll, rho01_dr, 0.8 / Gamma_W_coll_bare)
    rate_loc_bare, _, _ = fit_fast_rate(L_loc, rho01_bare, 0.8 / Gamma_W_loc_bare)
    rate_coll_bare, _, _ = fit_fast_rate(L_coll, rho01_bare, 0.8 / Gamma_W_coll_bare)

    ratio_dr = rate_coll_dr / rate_loc_dr
    ratio_bare = rate_coll_bare / rate_loc_bare
    dressed_err_loc = abs(rate_loc_dr - Gamma_W_loc_dressed) / Gamma_W_loc_dressed
    dressed_err_coll = abs(rate_coll_dr - Gamma_W_coll_dressed) / Gamma_W_coll_dressed

    # Full time trace (t = 0..45) for both baths (dressed & bare) + polar check at t=2.0, 40.0
    t_trace = np.concatenate([np.linspace(0.0, 5.0, 26), np.linspace(6.0, 45.0, 20)])
    traces = []
    max_polar_err_16d = 0.0
    for tt in t_trace:
        U_l = expm(L_loc * float(tt))
        U_c = expm(L_coll * float(tt))
        r_l_dr = evolve_superop(U_l, rho01_dr)
        r_c_dr = evolve_superop(U_c, rho01_dr)
        r_l_ba = evolve_superop(U_l, rho01_bare)
        r_c_ba = evolve_superop(U_c, rho01_bare)

        v_l_dr = trace_norm(r_l_dr)
        v_c_dr = trace_norm(r_c_dr)
        v_l_ba = trace_norm(r_l_ba)
        v_c_ba = trace_norm(r_c_ba)

        if abs(tt - 2.0) < 1e-6 or abs(tt - 40.0) < 1e-6:
            vp, vpi = polar_unitary_visibility(r_l_ba)
            max_polar_err_16d = max(max_polar_err_16d, abs(vp - v_l_ba), vpi)

        traces.append({
            "t": float(tt),
            "V_loc_dressed": v_l_dr,
            "V_coll_dressed": v_c_dr,
            "V_loc_bare": v_l_ba,
            "V_coll_bare": v_c_ba,
        })

    # Complete local bath V_W^max at t_hold = 40.0 (bare pointer state, for Exp 4 comparison)
    V_loc_bare_t40 = trace_norm(evolve_superop(expm(L_loc * 40.0), rho01_bare))

    return {
        "Delta_E_tun": Delta,
        "p_exc_bare": p_exc_bare,
        "z01_sq_per_site": z01_sq,
        "m01_sq": m01_sq,
        "Gamma_W_loc_bare": Gamma_W_loc_bare,
        "Gamma_W_coll_bare": Gamma_W_coll_bare,
        "Gamma_W_loc_dressed": Gamma_W_loc_dressed,
        "Gamma_W_coll_dressed": Gamma_W_coll_dressed,
        "Gamma_W_loc_fit_dressed": rate_loc_dr,
        "Gamma_W_coll_fit_dressed": rate_coll_dr,
        "Gamma_W_loc_fit_bare": rate_loc_bare,
        "Gamma_W_coll_fit_bare": rate_coll_bare,
        "ratio_coll_over_loc_dressed": ratio_dr,
        "ratio_coll_over_loc_bare": ratio_bare,
        "dressed_formula_rel_err_loc": dressed_err_loc,
        "dressed_formula_rel_err_coll": dressed_err_coll,
        "V_loc_bare_t40": V_loc_bare_t40,
        "max_polar_err_16d": max_polar_err_16d,
        "traces": traces,
    }


# ---------------------------------------------------------------------------
# Exp 3: Full ULE N_R = 2..5 (Exceptional Point Bifurcation + Overdamped Decay)
# ---------------------------------------------------------------------------
def run_exp3_tail_nr_scaling():
    kappa_1 = 0.35
    J_scr = 0.70
    gamma_B = 0.05
    tau_B = 0.15
    beta_1 = 3.0

    records = []
    for N_R in (2, 3, 4, 5):
        M_R, H_scr, X_list, Z_list, P_Z2, neel_p, neel_m = build_register_base(N_R=N_R, seed=123)
        H_R = -kappa_1 * (M_R @ M_R) + J_scr * H_scr
        evals, evecs, e0, e1, Delta, neel_p_dr, neel_m_dr = get_dressed_doublet_pointers(H_R, M_R)

        z01_sq_sum = sum(float(abs(np.vdot(e0, Za @ e1)) ** 2) for Za in Z_list)
        Gamma_W_eff = 2.0 * gamma_B * z01_sq_sum
        jumps_loc = build_ule_jump_ops(evals, evecs, Z_list + X_list, beta_1, gamma_B, tau_B)
        rho01_dr = np.outer(neel_p_dr, neel_m_dr.conj())

        t_eval = min(15.0 / Gamma_W_eff, 40.0) if N_R >= 3 else 10.0 / Gamma_W_eff

        if N_R <= 4:
            L_sup = build_liouvillian(H_R, jumps_loc)
            rho01_t = evolve_superop(expm(L_sup * t_eval), rho01_dr)
        else:
            spec_rad = float(np.max(np.abs(evals)))
            n_steps = max(600, int(math.ceil(t_eval * spec_rad * 4.0)))
            rho01_t = evolve_ule_rk4(H_R, jumps_loc, rho01_dr, t_eval, n_steps)

        V_tail_num = trace_norm(rho01_t)
        is_overdamped = Gamma_W_eff > 2.0 * Delta
        regime = "overdamped_zeno" if is_overdamped else "underdamped_no_zeno"

        if is_overdamped:
            Omega_Z = math.sqrt(Gamma_W_eff ** 2 - 4.0 * Delta ** 2)
            Gamma_Zeno_exact = 0.5 * (Gamma_W_eff - Omega_Z)
            V_tail_pred = (math.sqrt(Gamma_Zeno_exact ** 2 + Delta ** 2) / Omega_Z) * math.exp(-Gamma_Zeno_exact * t_eval)
            V_tail_asymp = (Delta / Gamma_W_eff) * math.exp(-((Delta ** 2) / Gamma_W_eff) * t_eval)
            rel_err_pred = abs(V_tail_num - V_tail_pred) / V_tail_pred
            rel_err_asymp = abs(V_tail_num - V_tail_asymp) / V_tail_asymp
            underdamped_fast_ref = None
        else:
            V_tail_pred = None
            V_tail_asymp = None
            rel_err_pred = None
            rel_err_asymp = None
            underdamped_fast_ref = math.exp(-0.5 * Gamma_W_eff * t_eval)

        records.append({
            "N_R": N_R,
            "d_R": 2 ** N_R,
            "regime": regime,
            "Delta_E_tun": Delta,
            "Delta_E_flip": 4.0 * kappa_1 * (N_R - 1),
            "Pi_beta": beta_1 * Delta,
            "Gamma_W_eff": Gamma_W_eff,
            "Gamma_W_over_Delta": Gamma_W_eff / Delta,
            "t_eval": t_eval,
            "V_tail_num": V_tail_num,
            "V_tail_analytic_exact": V_tail_pred,
            "V_tail_analytic_asymp": V_tail_asymp,
            "rel_err_exact": rel_err_pred,
            "rel_err_asymp": rel_err_asymp,
            "underdamped_fast_ref": underdamped_fast_ref,
        })

    return records


# ---------------------------------------------------------------------------
# Exp 3b: 40-Seed Disorder Ensemble (seeds 100..139, N_R = 2..6)
# ---------------------------------------------------------------------------
def run_exp3b_40seed_ensemble():
    kappa_1 = 0.35
    J_scr = 0.70
    gamma_B = 0.05
    seeds = list(range(100, 140))
    records = []

    for N_R in (2, 3, 4, 5, 6):
        tail_amps = []
        ratios_gw_delta = []
        deltas = []
        overdamped_count = 0

        for s in seeds:
            M_R, H_scr, _, Z_list, _, _, _ = build_register_base(N_R=N_R, seed=s)
            H_R = -kappa_1 * (M_R @ M_R) + J_scr * H_scr
            evals, evecs = np.linalg.eigh(H_R)
            e0, e1 = evecs[:, 0], evecs[:, 1]
            Delta = float(evals[1] - evals[0])
            z01_sq_sum = sum(float(abs(np.vdot(e0, Za @ e1)) ** 2) for Za in Z_list)
            Gamma_W_eff = 2.0 * gamma_B * z01_sq_sum
            ratio = Gamma_W_eff / max(Delta, 1e-18)
            if Gamma_W_eff > 2.0 * Delta:
                overdamped_count += 1
            tail_amps.append(Delta / max(Gamma_W_eff, 1e-18))
            ratios_gw_delta.append(ratio)
            deltas.append(Delta)

        arr = np.array(tail_amps, dtype=float)
        q25, q50, q75 = np.percentile(arr, [25, 50, 75])
        records.append({
            "N_R": N_R,
            "d_R": 2 ** N_R,
            "n_seeds": len(seeds),
            "overdamped_fraction": overdamped_count / float(len(seeds)),
            "median_Delta_E_tun": float(np.median(deltas)),
            "median_Gamma_W_over_Delta": float(np.median(ratios_gw_delta)),
            "median_tail_amp_Delta_over_GammaW": float(q50),
            "q25_tail_amp": float(q25),
            "q75_tail_amp": float(q75),
            "iqr_tail_amp": float(q75 - q25),
            "mean_tail_amp": float(np.mean(arr)),
        })

    return records


# ---------------------------------------------------------------------------
# Exp 4: Dual-Track Pure Parity-Even {X_a^L} Bath Audit
# ---------------------------------------------------------------------------
def run_exp4_parity_even_dual_track():
    N_R = 4
    kappa_1 = 0.35
    J_scr = 0.70
    gamma_B = 0.05
    tau_B = 0.15
    t_hold = 40.0

    M_R, H_scr_z2, X_list, Z_list, P_Z2, neel_p, neel_m = build_register_base(N_R=N_R, seed=123)
    H_scr_gen = build_generic_scrambler(H_scr_z2, Z_list, P_Z2, neel_p, neel_m, eps_z=0.6, z_seed=2026)

    H_R_z2 = -kappa_1 * (M_R @ M_R) + J_scr * H_scr_z2
    H_R_gen = -kappa_1 * (M_R @ M_R) + J_scr * H_scr_gen

    evals_z2, evecs_z2 = np.linalg.eigh(H_R_z2)
    evals_gen, evecs_gen = np.linalg.eigh(H_R_gen)

    rho00_0 = np.outer(neel_p, neel_p.conj())
    rho11_0 = np.outer(neel_m, neel_m.conj())
    rho01_0 = np.outer(neel_p, neel_m.conj())
    rhoR_0 = 0.5 * (rho00_0 + rho11_0)

    def eval_point(H_R, evals, evecs, beta_1):
        jumps_x = build_ule_jump_ops(evals, evecs, X_list, beta_1, gamma_B, tau_B)
        L_sup = build_liouvillian(H_R, jumps_x)
        U_t = expm(L_sup * t_hold)

        rho00_t = evolve_superop(U_t, rho00_0)
        rho11_t = evolve_superop(U_t, rho11_0)
        rho01_t = evolve_superop(U_t, rho01_0)
        rhoR_t = 0.5 * (rho00_t + rho11_t)

        V_W = trace_norm(rho01_t)
        # Exact cooling heat & entropy production on register reduced state rho_R
        E_init = float(np.real(np.trace(H_R @ rhoR_0)))
        E_final = float(np.real(np.trace(H_R @ rhoR_t)))
        Q_diss = E_init - E_final
        dS_nats = von_neumann_entropy_nats(rhoR_t) - von_neumann_entropy_nats(rhoR_0)
        Sigma_F = dS_nats + beta_1 * Q_diss

        # Also single-branch Sigma_F^(00)
        E00_i = float(np.real(np.trace(H_R @ rho00_0)))
        E00_f = float(np.real(np.trace(H_R @ rho00_t)))
        Q00 = E00_i - E00_f
        Sigma_00 = von_neumann_entropy_nats(rho00_t) + beta_1 * Q00

        # Commutator audit ||[L_X, P_Z2]||
        max_comm_pz2 = max(float(np.linalg.norm(L @ P_Z2 - P_Z2 @ L)) for L in jumps_x)

        return {
            "beta_1": float(beta_1),
            "Pi_flip": float(beta_1 * 4.0 * kappa_1 * (N_R - 1)),
            "V_W_max": V_W,
            "abs_V_minus_1": abs(V_W - 1.0),
            "Q_diss": Q_diss,
            "dS_nats": dS_nats,
            "Sigma_F_nats": Sigma_F,
            "Sigma_F_branch00_nats": Sigma_00,
            "max_comm_LX_PZ2": max_comm_pz2,
        }

    # Track (a): Strict Z2-symmetric H_scr
    track_a = [eval_point(H_R_z2, evals_z2, evecs_z2, b) for b in (0.01, 0.5, 3.0)]

    # Track (b): Generic Z2-breaking zero-sum longitudinal field H_scr,gen
    beta_sweep_b = [0.01, 0.1, 0.25, 0.5, 1.0, 2.0, 3.0, 5.0]
    track_b = [eval_point(H_R_gen, evals_gen, evecs_gen, b) for b in beta_sweep_b]

    # Also evaluate complete local bath {Z_a^L, X_a^L} on H_R_gen at beta_1 = 3.0 for clean direct contrast
    jumps_loc_gen = build_ule_jump_ops(evals_gen, evecs_gen, Z_list + X_list, 3.0, gamma_B, tau_B)
    L_loc_gen = build_liouvillian(H_R_gen, jumps_loc_gen)
    V_loc_gen_beta3 = trace_norm(evolve_superop(expm(L_loc_gen * t_hold), rho01_0))

    return {
        "track_a_strict_z2": track_a,
        "track_b_generic_z2_broken": track_b,
        "complete_local_on_Hgen_beta3_V_W": V_loc_gen_beta3,
    }


def main():
    t0 = time.time()
    print("=" * 78)
    print("Stage 20C (v2): Thermodynamic Wigner's Friend — Zeno-Wigner Complementarity")
    print("=" * 78)

    # Exp 1: Doublet complementarity & Zeno tail
    exp1_recs, exp1_trace20, exp1_sum = run_exp1_doublet()
    print(f"[Exp 1] 2-level doublet (Gamma_W/Delta = 15..100): "
          f"max_comp_rel_err={exp1_sum['max_comp_rel_err']:.3%}, "
          f"max_tail_rel_err={exp1_sum['max_tail_rel_err']:.3%}, "
          f"exact_curve_err={exp1_sum['max_exact_curve_rel_err']:.2e}, "
          f"polar_err={exp1_sum['max_polar_err']:.2e}")

    # Exp 2: Full N_R=4 complete local vs collective bath
    exp2 = run_exp2_nr4_baths()
    print(f"[Exp 2] N_R=4 (16D): Gamma_W^(coll)/Gamma_W^(loc) = {exp2['ratio_coll_over_loc_dressed']:.3f} "
          f"(bare={exp2['ratio_coll_over_loc_bare']:.3f}, ideal=4.0), "
          f"dressed_err(loc={exp2['dressed_formula_rel_err_loc']:.2%}, coll={exp2['dressed_formula_rel_err_coll']:.2%}), "
          f"polar_16D_err={exp2['max_polar_err_16d']:.2e}")

    # Exp 3: N_R = 2..5 Exceptional Point + full ULE overdamped decay
    exp3 = run_exp3_tail_nr_scaling()
    print("[Exp 3] Full ULE across N_R = 2..5 (seed=123, Zeno Exceptional Point at Gamma_W = 2*Delta):")
    for row in exp3:
        if row["regime"] == "overdamped_zeno":
            print(f"  N_R={row['N_R']} [{row['regime']:19s}]: Gamma_W/Delta={row['Gamma_W_over_Delta']:7.2f}, "
                  f"V_tail_num={row['V_tail_num']:.4e}, asymp={row['V_tail_analytic_asymp']:.4e} "
                  f"(err={row['rel_err_asymp']:.2%})")
        else:
            print(f"  N_R={row['N_R']} [{row['regime']:19s}]: Gamma_W/Delta={row['Gamma_W_over_Delta']:7.3f}, "
                  f"Pi_beta={row['Pi_beta']:.2f}, V_num={row['V_tail_num']:.4e}, "
                  f"fast_ref={row['underdamped_fast_ref']:.4e}")

    r_nr4 = next(r for r in exp3 if r["N_R"] == 4)
    r_nr5 = next(r for r in exp3 if r["N_R"] == 5)
    tail_ratio_5_over_4 = r_nr5["V_tail_num"] / r_nr4["V_tail_num"]
    overdamped_45_err_max = max(r_nr4["rel_err_asymp"], r_nr5["rel_err_asymp"])
    print(f"  Overdamped N_R=4->5: V_tail(5)/V_tail(4) = {tail_ratio_5_over_4:.4e} (drop {1.0/tail_ratio_5_over_4:.1f}x), "
          f"max asymp rel err = {overdamped_45_err_max:.2%}")

    # Exp 3b: 40-seed ensemble across N_R = 2..6
    exp3b = run_exp3b_40seed_ensemble()
    print("[Exp 3b] 40-seed ensemble (seeds 100..139, N_R = 2..6):")
    for row in exp3b:
        print(f"  N_R={row['N_R']} (overdamped={row['overdamped_fraction']*100:5.1f}%): "
              f"med(Delta/Gamma_W)={row['median_tail_amp_Delta_over_GammaW']:.4e} "
              f"[IQR: {row['q25_tail_amp']:.2e}..{row['q75_tail_amp']:.2e}]")
    med_3_6 = [r["median_tail_amp_Delta_over_GammaW"] for r in exp3b if r["N_R"] >= 3]
    ens_monotone_3_6 = all(med_3_6[i + 1] < med_3_6[i] for i in range(len(med_3_6) - 1))
    ens_ratio_6_over_3 = med_3_6[-1] / med_3_6[0]
    ens_ratio_6_over_4 = med_3_6[-1] / med_3_6[1]
    print(f"  40-seed median ratios: med(6)/med(3) = {ens_ratio_6_over_3:.4e}, "
          f"med(6)/med(4) = {ens_ratio_6_over_4:.4e}, monotone(3..6) = {ens_monotone_3_6}")

    # Exp 4: Dual-track pure parity-even {X_a^L} audit
    exp4 = run_exp4_parity_even_dual_track()
    max_z2_id_err = max(r["abs_V_minus_1"] for r in exp4["track_a_strict_z2"])
    tb_hi = next(r for r in exp4["track_b_generic_z2_broken"] if abs(r["beta_1"] - 0.01) < 1e-9)
    tb_lo = next(r for r in exp4["track_b_generic_z2_broken"] if abs(r["beta_1"] - 3.0) < 1e-9)

    print("[Exp 4] Pure parity-even {X_a^L} dual-track audit (t_hold=40):")
    for r in exp4["track_a_strict_z2"]:
        print(f"  Track (a) strict Z2  beta={r['beta_1']:4.2f}: V_W={r['V_W_max']:.15f}, "
              f"|V-1|={r['abs_V_minus_1']:.2e}, Sigma_F={r['Sigma_F_nats']:+.3f} nat, ||[L,P_Z2]||={r['max_comm_LX_PZ2']:.1e}")
    for r in exp4["track_b_generic_z2_broken"]:
        if r["beta_1"] in (0.01, 0.5, 2.0, 3.0, 5.0):
            print(f"  Track (b) H_scr,gen  beta={r['beta_1']:4.2f} (Pi_flip={r['Pi_flip']:5.2f}): "
                  f"V_W={r['V_W_max']:.4f}, Q_diss={r['Q_diss']:+.4f}, Sigma_F={r['Sigma_F_nats']:+.4f} nat")
    print(f"  Complete local bath contrast at beta=3.0: V_W(H_scr)={exp2['V_loc_bare_t40']:.4f}, "
          f"V_W(H_gen)={exp4['complete_local_on_Hgen_beta3_V_W']:.4f}")

    # ------------------------------------------------------------------
    # Kill Criteria (KC-20C)
    # ------------------------------------------------------------------
    max_polar_err_all = max(exp1_sum["max_polar_err"], exp2["max_polar_err_16d"])
    kc = {
        "kc_polar_decomp_exact": bool(max_polar_err_all <= 1e-14),
        "kc_doublet_complementarity_tail": bool(
            exp1_sum["max_comp_rel_err"] <= 0.02 and exp1_sum["max_tail_rel_err"] <= 0.02
        ),
        "kc_nr4_loc_vs_coll_ratio": bool(
            abs(exp2["ratio_coll_over_loc_dressed"] - 4.0) / 4.0 <= 0.15
            and exp2["dressed_formula_rel_err_loc"] <= 0.03
            and exp2["dressed_formula_rel_err_coll"] <= 0.03
        ),
        "kc_tail_exp_suppression": bool(
            r_nr4["regime"] == "overdamped_zeno"
            and r_nr5["regime"] == "overdamped_zeno"
            and overdamped_45_err_max <= 0.02
            and tail_ratio_5_over_4 < 1e-2
            and ens_monotone_3_6
            and ens_ratio_6_over_3 < 1e-2
            and ens_ratio_6_over_4 < 2e-2
        ),
        "kc_parity_even_z2_identity": bool(max_z2_id_err <= 1e-13),
        "kc_parity_even_arrhenius_highT": bool(tb_hi["V_W_max"] < 0.10),
        "kc_parity_even_coexistence": bool(
            tb_lo["V_W_max"] > 0.70
            and tb_lo["Sigma_F_nats"] > 0.05
            and exp2["V_loc_bare_t40"] < 0.10
            and exp4["complete_local_on_Hgen_beta3_V_W"] < 0.10
        ),
    }
    kc["ALL_PASS"] = all(kc.values())

    output = {
        "stage": "20C",
        "version": "v2",
        "title": "Thermodynamic Wigner's Friend: Exact Zeno-Wigner Complementarity Law",
        "elapsed_sec": round(time.time() - t0, 3),
        "summary": {
            "max_polar_decomp_err": max_polar_err_all,
            "doublet_max_comp_rel_err": exp1_sum["max_comp_rel_err"],
            "doublet_max_tail_rel_err": exp1_sum["max_tail_rel_err"],
            "doublet_max_exact_curve_err": exp1_sum["max_exact_curve_rel_err"],
            "nr4_ratio_coll_over_loc_dressed": exp2["ratio_coll_over_loc_dressed"],
            "nr4_ratio_coll_over_loc_bare": exp2["ratio_coll_over_loc_bare"],
            "nr4_dressed_err_loc": exp2["dressed_formula_rel_err_loc"],
            "nr4_dressed_err_coll": exp2["dressed_formula_rel_err_coll"],
            "tail_ratio_NR5_over_NR4_seed123": tail_ratio_5_over_4,
            "overdamped_NR45_max_asymp_rel_err": overdamped_45_err_max,
            "ens40_median_ratio_NR6_over_NR3": ens_ratio_6_over_3,
            "ens40_median_ratio_NR6_over_NR4": ens_ratio_6_over_4,
            "parity_even_track_a_max_abs_V_minus_1": max_z2_id_err,
            "parity_even_track_b_highT_beta0p01_V_W": tb_hi["V_W_max"],
            "parity_even_track_b_lowT_beta3p0_V_W": tb_lo["V_W_max"],
            "parity_even_track_b_lowT_beta3p0_Sigma_F": tb_lo["Sigma_F_nats"],
            "complete_local_beta3p0_V_W_Hscr": exp2["V_loc_bare_t40"],
            "complete_local_beta3p0_V_W_Hgen": exp4["complete_local_on_Hgen_beta3_V_W"],
        },
        "kill_criteria": kc,
        "exp1_doublet_scan": exp1_recs,
        "exp1_doublet_trace_ratio20": exp1_trace20,
        "exp2_nr4_loc_vs_coll": exp2,
        "exp3_tail_nr_scaling": exp3,
        "exp3b_tail_40seed_ensemble": exp3b,
        "exp4_parity_even_dual_track": exp4,
    }

    # Never overwrite v1_failed archive!
    out_name = "stage20c_wigner_thermo_complementarity.json" if kc["ALL_PASS"] else "stage20c_wigner_thermo_complementarity_v2_failed.json"
    out_path = os.path.join(OUT_DIR, out_name)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(output, f, indent=2)

    print("-" * 78)
    print(f"KC-20C Results: {kc}")
    print(f"Saved: {out_path} ({output['elapsed_sec']}s)")
    print("=" * 78)
    if not kc["ALL_PASS"]:
        sys.exit(1)


if __name__ == "__main__":
    main()
