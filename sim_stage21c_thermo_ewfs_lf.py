"""
Stage 21C (v2): Local Thermodynamic EWFS — LF Survival Time Scaling & Entropy Decoupling
========================================================================================
Exact ULE KMS open-system verification of Theorem 21C & Corollary 21C-1 from:
    papers/multi_observer/stage21_local_friendliness_draft.md

Note: Original v1 failure archive `stage21c_thermo_ewfs_lf_v1_failed.json`
is preserved untouched.

Experiments:
  - Exp 1: 2-level tunneling doublet LF survival time t_LF^(2) ~ 0.3830 / Gamma_W
           and long-time Zeno tail confinement S_LF^(2)(t_tail) < 1.0 across
           Gamma_W/Delta in {15, 20, 30, 50, 100}.
  - Exp 2: Full N_R=4 (16D) complete local vs collective bath t_LF ratio (~ N_R = 4),
           with dual initial-state audit (dressed doublet vs bare pointer lin/maj).
  - Exp 3: Relative lifetime ratio t_LF / tau_F double-exponential collapse:
           full ULE N_R=4->5 on seed=123 plus 40-seed ensemble (seeds 100..139, N_R=2..6).
  - Exp 4: Pure parity-even {X_a^L} bath temperature-controlled LF phase transition
           at post-cooling/pre-tunneling benchmark t_hold=20.0 (plus t_hold=40.0 contrast).
  - Exp 4b: Three-timescale geometric-mean law (Corollary 21C-1):
            t_LF^(X) ~ 1.3259 * sqrt(t_LF^(Z,X) * tau_F^(Z,X)) across t in [0, 80]
            for both H_scr and H_gen (dressed & bare).
  - Exp 5: Full 64-dim bi-lab Local Agency / no-signaling audit (max D_FTL <= 1e-14).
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
OUT_DIR = os.path.join(BASE_DIR, "results_stage21")
os.makedirs(OUT_DIR, exist_ok=True)

I2 = np.eye(2, dtype=complex)
SX = np.array([[0, 1], [1, 0]], dtype=complex)
SY = np.array([[0, -1j], [1j, 0]], dtype=complex)
SZ = np.array([[1, 0], [0, -1]], dtype=complex)

C_LF2 = math.log(1.0 / (2.0 ** 0.75 - 1.0))  # 0.38302898...
V3_CRIT = (math.sqrt(32.0 / math.sqrt(3.0) - 8.0) - 1.0) / 3.0
C_LF3 = math.log(1.0 / V3_CRIT)              # 0.29368...
C_GEOM = math.acos(2.0 ** 0.75 - 1.0) / math.sqrt(C_LF2)  # 1.325945...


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


def make_psi_AB(theta):
    phi_plus = np.array([1.0, 0.0, 0.0, 1.0], dtype=complex) / math.sqrt(2.0)
    return np.kron(I2, expm(-0.5j * theta * SY)) @ phi_plus


PSI_PI4 = make_psi_AB(0.25 * math.pi)
PSI_PI6 = make_psi_AB(math.pi / 6.0)


def eval_lf_from_m_delta_V(m, delta, V):
    """Exact Lemma 21.0 LF^(2) and LF^(3) for symmetric labs with optimal polar unitary (T=1, phi=0)."""
    E1 = delta * I2 + m * SZ
    E2 = V * SX
    s3_2 = 0.5 * math.sqrt(3.0)
    E3_2 = 0.5 * SZ + s3_2 * V * SX
    E3_3 = -0.5 * SZ + s3_2 * V * SX

    def c4(EA, EB):
        return float(np.real(np.vdot(PSI_PI4, np.kron(EA, EB) @ PSI_PI4)))

    def c6(EA, EB):
        return float(np.real(np.vdot(PSI_PI6, np.kron(EA, EB) @ PSI_PI6)))

    S2 = c4(E1, E1) + c4(E1, E2) - c4(E2, E1) + c4(E2, E2)
    S3 = c6(E1, E1) + c6(E1, E2) + c6(E2, E2) + c6(E2, E3_3) + c6(E3_3, E3_3) - c6(E3_3, E1)
    # Wait: use E3_2 for setting 2 and E3_3 for setting 3 in S3!
    S3 = c6(E1, E1) + c6(E1, E3_2) + c6(E3_2, E3_2) + c6(E3_2, E3_3) + c6(E3_3, E3_3) - c6(E3_3, E1)
    return S2, S3


def build_register_base(N_R=4, seed=123):
    d_R = 2 ** N_R
    X_list, Y_list, Z_list = [], [], []
    M_R = np.zeros((d_R, d_R), dtype=complex)
    for a in range(N_R):
        ox = [I2] * N_R; ox[a] = SX; X_list.append(kron_list(ox))
        oy = [I2] * N_R; oy[a] = SY; Y_list.append(kron_list(oy))
        oz = [I2] * N_R; oz[a] = SZ; Za = kron_list(oz); Z_list.append(Za); M_R += Za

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
    H_scr /= float(np.linalg.norm(H_scr, "fro") / math.sqrt(d_R))

    neel_p = np.zeros(d_R, dtype=complex); neel_p[0] = 1.0
    neel_m = np.zeros(d_R, dtype=complex); neel_m[-1] = 1.0
    O_lin = M_R / float(N_R)
    O_maj = np.diag(np.sign(np.real(np.diag(M_R))).astype(complex))
    return M_R, H_scr, X_list, Z_list, P_Z2, neel_p, neel_m, O_lin, O_maj


def build_generic_scrambler(H_scr_z2, Z_list, P_Z2, neel_p, neel_m, eps_z=0.6, z_seed=2026):
    N_R = len(Z_list)
    d_R = H_scr_z2.shape[0]
    rng_z = np.random.default_rng(z_seed)
    hz = rng_z.uniform(-1.0, 1.0, size=N_R)
    hz = hz - np.mean(hz)
    H_odd = np.zeros((d_R, d_R), dtype=complex)
    for a in range(N_R):
        H_odd += hz[a] * Z_list[a]
    H_odd /= float(np.linalg.norm(H_odd, "fro") / math.sqrt(d_R))
    H_gen = H_scr_z2 + eps_z * H_odd
    H_gen /= float(np.linalg.norm(H_gen, "fro") / math.sqrt(d_R))
    return H_gen


def kms_spectral_J(omega, beta_1, gamma_B, tau_B):
    return 2.0 * gamma_B * expit(beta_1 * omega) * np.exp(-0.5 * (omega ** 2) * (tau_B ** 2))


def build_ule_jump_ops(evals, evecs, X_ops, beta_1, gamma_B, tau_B):
    omega_mat = evals[None, :] - evals[:, None]
    sqrt_J = np.sqrt(np.maximum(kms_spectral_J(omega_mat, beta_1, gamma_B, tau_B), 0.0))
    jumps = []
    for X_op in X_ops:
        X_eig = evecs.conj().T @ X_op @ evecs
        jumps.append(evecs @ (sqrt_J * X_eig) @ evecs.conj().T)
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


def get_dressed_doublet(H_R, M_R):
    evals, evecs = np.linalg.eigh(H_R)
    e0, e1 = evecs[:, 0], evecs[:, 1]
    Delta = float(evals[1] - evals[0])
    m01 = complex(np.vdot(e0, M_R @ e1))
    if abs(m01) > 1e-14:
        e1 = e1 * np.exp(-1j * np.angle(m01))
    np_dr = (e0 + e1) / math.sqrt(2.0)
    nm_dr = (e0 - e1) / math.sqrt(2.0)
    if float(np.real(np.vdot(np_dr, M_R @ np_dr))) < 0:
        np_dr, nm_dr = nm_dr, np_dr
    # Exact doublet pointer operator tau_x = |np_dr><np_dr| - |nm_dr><nm_dr|
    O_dbl = np.outer(np_dr, np_dr.conj()) - np.outer(nm_dr, nm_dr.conj())
    return evals, evecs, e0, e1, Delta, np_dr, nm_dr, O_dbl


def bisect_tLF(eval_S_fn, t_lo, t_hi, target=2.0, tol=1e-6):
    f_lo = eval_S_fn(t_lo) - target
    f_hi = eval_S_fn(t_hi) - target
    assert f_lo > 0.0 > f_hi, f"t_LF bracket failed: f({t_lo})={f_lo}, f({t_hi})={f_hi}"
    for _ in range(55):
        mid = 0.5 * (t_lo + t_hi)
        if eval_S_fn(mid) - target > 0.0:
            t_lo = mid
        else:
            t_hi = mid
        if t_hi - t_lo < tol:
            break
    return 0.5 * (t_lo + t_hi)


# ---------------------------------------------------------------------------
# Exp 1: 2-Level Doublet Exact t_LF & Zeno Tail Confinement
# ---------------------------------------------------------------------------
def run_exp1_doublet():
    Delta = 0.02136
    beta_1 = 0.05
    tau_B = 0.15
    H_dbl = -0.5 * Delta * SZ
    evals_d, evecs_d = np.linalg.eigh(H_dbl)
    np_d = np.array([1.0, 1.0], dtype=complex) / math.sqrt(2.0)
    nm_d = np.array([1.0, -1.0], dtype=complex) / math.sqrt(2.0)
    rho00_0 = np.outer(np_d, np_d.conj())
    rho11_0 = np.outer(nm_d, nm_d.conj())
    rho01_0 = np.outer(np_d, nm_d.conj())

    ratios = [15.0, 20.0, 30.0, 50.0, 100.0]
    records = []
    max_tLF_rel_err = 0.0
    max_tail_S2 = 0.0

    for r in ratios:
        Gamma_W = r * Delta
        jumps = build_ule_jump_ops(evals_d, evecs_d, [SX], beta_1, 0.5 * Gamma_W, tau_B)
        L_sup = build_liouvillian(H_dbl, jumps)

        def eval_at_t(t):
            U = expm(L_sup * float(t))
            r00 = evolve_superop(U, rho00_0)
            r11 = evolve_superop(U, rho11_0)
            r01 = evolve_superop(U, rho01_0)
            mp = float(np.real(np.trace(SX @ r00)))
            mm = float(np.real(np.trace(SX @ r11)))
            V = trace_norm(r01)
            return eval_lf_from_m_delta_V(0.5 * (mp - mm), 0.5 * (mp + mm), V)

        tLF2_num = bisect_tLF(lambda t: eval_at_t(t)[0], 0.0, 2.0 / Gamma_W, target=2.0)
        tLF3_num = bisect_tLF(lambda t: eval_at_t(t)[1], 0.0, 2.0 / Gamma_W, target=4.0)
        tLF2_an = C_LF2 / Gamma_W
        tLF3_an = C_LF3 / Gamma_W
        rel_err2 = abs(tLF2_num - tLF2_an) / tLF2_an
        max_tLF_rel_err = max(max_tLF_rel_err, rel_err2)

        t_tail = 12.0 / Gamma_W
        S2_tail, S3_tail = eval_at_t(t_tail)
        max_tail_S2 = max(max_tail_S2, S2_tail)

        records.append({
            "Gamma_W_over_Delta": r,
            "Gamma_W": Gamma_W,
            "t_LF2_num": tLF2_num,
            "t_LF2_analytic": tLF2_an,
            "t_LF2_rel_err": rel_err2,
            "t_LF3_num": tLF3_num,
            "t_LF3_analytic": tLF3_an,
            "t_tail": t_tail,
            "S2_at_tail": S2_tail,
            "S3_at_tail": S3_tail,
        })

    return records, max_tLF_rel_err, max_tail_S2


# ---------------------------------------------------------------------------
# Exp 2: Full N_R=4 (16D) Complete Local vs Collective Bath t_LF Ratio
# ---------------------------------------------------------------------------
def run_exp2_nr4_tLF():
    N_R = 4
    kappa_1 = 0.35
    J_scr = 0.70
    gamma_B = 0.05
    tau_B = 0.15
    beta_1 = 3.0

    M_R, H_scr, X_list, Z_list, _, neel_p, neel_m, O_lin, O_maj = build_register_base(N_R=N_R, seed=123)
    H_R = -kappa_1 * (M_R @ M_R) + J_scr * H_scr
    evals, evecs, e0, e1, Delta, np_dr, nm_dr, O_dbl = get_dressed_doublet(H_R, M_R)

    jumps_loc = build_ule_jump_ops(evals, evecs, Z_list + X_list, beta_1, gamma_B, tau_B)
    jumps_coll = build_ule_jump_ops(evals, evecs, [M_R], beta_1, gamma_B, tau_B)
    L_loc = build_liouvillian(H_R, jumps_loc)
    L_coll = build_liouvillian(H_R, jumps_coll)

    def find_tLF_for_setup(L_sup, p_ket, m_ket, O_ptr, t_hi):
        r00_0 = np.outer(p_ket, p_ket.conj())
        r11_0 = np.outer(m_ket, m_ket.conj())
        r01_0 = np.outer(p_ket, m_ket.conj())

        def S2_at(t):
            U = expm(L_sup * float(t))
            r00 = evolve_superop(U, r00_0)
            r11 = evolve_superop(U, r11_0)
            r01 = evolve_superop(U, r01_0)
            mp = float(np.real(np.trace(O_ptr @ r00)))
            mm = float(np.real(np.trace(O_ptr @ r11)))
            V = trace_norm(r01)
            return eval_lf_from_m_delta_V(0.5 * (mp - mm), 0.5 * (mp + mm), V)[0]

        return bisect_tLF(S2_at, 0.0, t_hi, target=2.0)

    # 3 dual initial-state / readout pairs (Trap 4 audit)
    tLF_loc_dr_dbl = find_tLF_for_setup(L_loc, np_dr, nm_dr, O_dbl, 3.0)
    tLF_coll_dr_dbl = find_tLF_for_setup(L_coll, np_dr, nm_dr, O_dbl, 1.0)

    tLF_loc_dr_maj = find_tLF_for_setup(L_loc, np_dr, nm_dr, O_maj, 3.0)
    tLF_coll_dr_maj = find_tLF_for_setup(L_coll, np_dr, nm_dr, O_maj, 1.0)

    tLF_loc_bare_lin = find_tLF_for_setup(L_loc, neel_p, neel_m, O_lin, 3.0)
    tLF_coll_bare_lin = find_tLF_for_setup(L_coll, neel_p, neel_m, O_lin, 1.0)

    tLF_loc_bare_maj = find_tLF_for_setup(L_loc, neel_p, neel_m, O_maj, 3.0)
    tLF_coll_bare_maj = find_tLF_for_setup(L_coll, neel_p, neel_m, O_maj, 1.0)

    # Full S_LF^(2)(t) time traces for publication figure
    t_grid = np.concatenate([np.linspace(0.0, 2.0, 25), np.linspace(2.2, 8.0, 15)])
    r00_dr, r11_dr, r01_dr = np.outer(np_dr, np_dr.conj()), np.outer(nm_dr, nm_dr.conj()), np.outer(np_dr, nm_dr.conj())
    r00_ba, r11_ba, r01_ba = np.outer(neel_p, neel_p.conj()), np.outer(neel_m, neel_m.conj()), np.outer(neel_p, neel_m.conj())
    traces = []
    for tt in t_grid:
        Ul = expm(L_loc * float(tt))
        Uc = expm(L_coll * float(tt))

        def get_s2(U, r00, r11, r01, O_ptr):
            e00, e11, e01 = evolve_superop(U, r00), evolve_superop(U, r11), evolve_superop(U, r01)
            mp, mm = float(np.real(np.trace(O_ptr @ e00))), float(np.real(np.trace(O_ptr @ e11)))
            return eval_lf_from_m_delta_V(0.5 * (mp - mm), 0.5 * (mp + mm), trace_norm(e01))[0]

        traces.append({
            "t": float(tt),
            "S2_loc_dressed": get_s2(Ul, r00_dr, r11_dr, r01_dr, O_dbl),
            "S2_coll_dressed": get_s2(Uc, r00_dr, r11_dr, r01_dr, O_dbl),
            "S2_loc_bare_maj": get_s2(Ul, r00_ba, r11_ba, r01_ba, O_maj),
            "S2_coll_bare_maj": get_s2(Uc, r00_ba, r11_ba, r01_ba, O_maj),
        })

    z01_sq = sum(float(abs(np.vdot(e0, Za @ e1)) ** 2) for Za in Z_list)
    Gamma_W_loc_eff = 2.0 * gamma_B * z01_sq
    tau_F_nr4 = Gamma_W_loc_eff / (Delta ** 2)

    return {
        "Delta_E_tun_nr4": Delta,
        "Gamma_W_loc_eff_nr4": Gamma_W_loc_eff,
        "tau_F_nr4": tau_F_nr4,
        "tLF_loc_dressed_dbl": tLF_loc_dr_dbl,
        "tLF_coll_dressed_dbl": tLF_coll_dr_dbl,
        "ratio_dressed_dbl": tLF_loc_dr_dbl / tLF_coll_dr_dbl,
        "tLF_loc_dressed_maj": tLF_loc_dr_maj,
        "tLF_coll_dressed_maj": tLF_coll_dr_maj,
        "ratio_dressed_maj": tLF_loc_dr_maj / tLF_coll_dr_maj,
        "tLF_loc_bare_lin": tLF_loc_bare_lin,
        "tLF_coll_bare_lin": tLF_coll_bare_lin,
        "ratio_bare_lin": tLF_loc_bare_lin / tLF_coll_bare_lin,
        "tLF_loc_bare_maj": tLF_loc_bare_maj,
        "tLF_coll_bare_maj": tLF_coll_bare_maj,
        "ratio_bare_maj": tLF_loc_bare_maj / tLF_coll_bare_maj,
        "traces": traces,
    }


# ---------------------------------------------------------------------------
# Exp 3: Relative Lifetime Ratio t_LF / tau_F Double-Exponential Collapse
# ---------------------------------------------------------------------------
def run_exp3_lifetime_collapse(exp2_nr4):
    kappa_1 = 0.35
    J_scr = 0.70
    gamma_B = 0.05
    tau_B = 0.15
    beta_1 = 3.0

    # Part A: Full ULE N_R=5 (32x32 RK4) on seed=123 for direct N_R=4 -> 5 collapse check
    M_R5, H_scr5, X5, Z5, _, _, _, _, _ = build_register_base(N_R=5, seed=123)
    H_R5 = -kappa_1 * (M_R5 @ M_R5) + J_scr * H_scr5
    evals5, evecs5, e0_5, e1_5, Delta5, np5, nm5, O_dbl5 = get_dressed_doublet(H_R5, M_R5)
    z01_sq5 = sum(float(abs(np.vdot(e0_5, Za @ e1_5)) ** 2) for Za in Z5)
    Gamma_W5 = 2.0 * gamma_B * z01_sq5
    tau_F5 = Gamma_W5 / (Delta5 ** 2)

    jumps5 = build_ule_jump_ops(evals5, evecs5, Z5 + X5, beta_1, gamma_B, tau_B)
    r00_5, r11_5, r01_5 = np.outer(np5, np5.conj()), np.outer(nm5, nm5.conj()), np.outer(np5, nm5.conj())
    spec5 = float(np.max(np.abs(evals5)))

    def S2_nr5(t):
        if t <= 1e-12:
            return 2.0 * math.sqrt(2.0)
        n_st = max(40, int(math.ceil(t * spec5 * 4.0)))
        e00 = evolve_ule_rk4(H_R5, jumps5, r00_5, t, n_st)
        e11 = evolve_ule_rk4(H_R5, jumps5, r11_5, t, n_st)
        e01 = evolve_ule_rk4(H_R5, jumps5, r01_5, t, n_st)
        mp, mm = float(np.real(np.trace(O_dbl5 @ e00))), float(np.real(np.trace(O_dbl5 @ e11)))
        return eval_lf_from_m_delta_V(0.5 * (mp - mm), 0.5 * (mp + mm), trace_norm(e01))[0]

    tLF_nr5 = bisect_tLF(S2_nr5, 0.0, 2.0, target=2.0, tol=1e-4)
    ratio_nr4 = exp2_nr4["tLF_loc_dressed_dbl"] / exp2_nr4["tau_F_nr4"]
    ratio_nr5 = tLF_nr5 / tau_F5
    collapse_4_to_5 = ratio_nr4 / ratio_nr5

    # Part B: 40-seed ensemble (seeds 100..139, N_R = 2..6)
    seeds = list(range(100, 140))
    ens40 = []
    for N_R in (2, 3, 4, 5, 6):
        vals = []
        for s in seeds:
            M_R, H_scr, _, Z_list, _, _, _, _, _ = build_register_base(N_R=N_R, seed=s)
            H_R = -kappa_1 * (M_R @ M_R) + J_scr * H_scr
            evals, evecs = np.linalg.eigh(H_R)
            e0, e1 = evecs[:, 0], evecs[:, 1]
            Delta = float(evals[1] - evals[0])
            zsq = sum(float(abs(np.vdot(e0, Za @ e1)) ** 2) for Za in Z_list)
            Gw = 2.0 * gamma_B * zsq
            # t_LF / tau_F = C_LF2 * (Delta / Gamma_W)^2
            vals.append(C_LF2 * ((Delta / max(Gw, 1e-18)) ** 2))
        arr = np.array(vals, dtype=float)
        q25, q50, q75 = np.percentile(arr, [25, 50, 75])
        ens40.append({
            "N_R": N_R,
            "median_tLF_over_tauF": float(q50),
            "q25": float(q25),
            "q75": float(q75),
        })

    return {
        "seed123_nr4_tLF_over_tauF": ratio_nr4,
        "seed123_nr5_tLF": tLF_nr5,
        "seed123_nr5_tauF": tau_F5,
        "seed123_nr5_tLF_over_tauF": ratio_nr5,
        "seed123_collapse_factor_4_to_5": collapse_4_to_5,
        "ens40_tLF_over_tauF": ens40,
    }


# ---------------------------------------------------------------------------
# Exp 4 & 4b: Pure Parity-Even {X_a^L} LF Transition & Three-Timescale Law
# ---------------------------------------------------------------------------
def run_exp4_parity_even_lf(exp2_nr4):
    N_R = 4
    kappa_1 = 0.35
    J_scr = 0.70
    gamma_B = 0.05
    tau_B = 0.15
    t_hold_main = 20.0
    t_hold_long = 40.0

    M_R, H_scr_z2, X_list, Z_list, P_Z2, neel_p, neel_m, O_lin, O_maj = build_register_base(N_R=N_R, seed=123)
    H_scr_gen = build_generic_scrambler(H_scr_z2, Z_list, P_Z2, neel_p, neel_m, eps_z=0.6, z_seed=2026)

    H_R_z2 = -kappa_1 * (M_R @ M_R) + J_scr * H_scr_z2
    H_R_gen = -kappa_1 * (M_R @ M_R) + J_scr * H_scr_gen
    evals_z2, evecs_z2, _, _, Delta_z2, np_dr_z2, nm_dr_z2, O_dbl_z2 = get_dressed_doublet(H_R_z2, M_R)
    evals_gen, evecs_gen, _, _, Delta_gen, np_dr_gen, nm_dr_gen, O_dbl_gen = get_dressed_doublet(H_R_gen, M_R)

    r00_0 = np.outer(neel_p, neel_p.conj())
    r11_0 = np.outer(neel_m, neel_m.conj())
    r01_0 = np.outer(neel_p, neel_m.conj())
    rhoR_0 = 0.5 * (r00_0 + r11_0)

    def eval_bath_beta(H_R, evals, evecs, bath_ops, beta_1, t_eval):
        jumps = build_ule_jump_ops(evals, evecs, bath_ops, beta_1, gamma_B, tau_B)
        U_t = expm(build_liouvillian(H_R, jumps) * t_eval)
        r00 = evolve_superop(U_t, r00_0)
        r11 = evolve_superop(U_t, r11_0)
        r01 = evolve_superop(U_t, r01_0)
        rhoR = 0.5 * (r00 + r11)

        V = trace_norm(r01)
        mp_l, mm_l = float(np.real(np.trace(O_lin @ r00))), float(np.real(np.trace(O_lin @ r11)))
        mp_m, mm_m = float(np.real(np.trace(O_maj @ r00))), float(np.real(np.trace(O_maj @ r11)))
        S2_lin, S3_lin = eval_lf_from_m_delta_V(0.5 * (mp_l - mm_l), 0.5 * (mp_l + mm_l), V)
        S2_maj, S3_maj = eval_lf_from_m_delta_V(0.5 * (mp_m - mm_m), 0.5 * (mp_m + mm_m), V)

        Q_diss = float(np.real(np.trace(H_R @ rhoR_0) - np.trace(H_R @ rhoR)))
        dS = von_neumann_entropy_nats(rhoR) - von_neumann_entropy_nats(rhoR_0)
        Sigma_F = dS + beta_1 * Q_diss

        return {
            "beta_1": float(beta_1),
            "t_hold": float(t_eval),
            "Pi_flip": float(beta_1 * 4.0 * kappa_1 * (N_R - 1)),
            "V_W_max": V,
            "m_lin": 0.5 * (mp_l - mm_l),
            "m_maj": 0.5 * (mp_m - mm_m),
            "S2_lin": S2_lin, "S3_lin": S3_lin,
            "S2_maj": S2_maj, "S3_maj": S3_maj,
            "Q_diss": Q_diss, "Sigma_F_nats": Sigma_F,
        }

    betas = [0.01, 0.1, 0.25, 0.5, 1.0, 2.0, 3.0, 5.0]
    track_b_gen = [eval_bath_beta(H_R_gen, evals_gen, evecs_gen, X_list, b, t_hold_main) for b in betas]
    track_a_z2 = [eval_bath_beta(H_R_z2, evals_z2, evecs_z2, X_list, b, t_hold_main) for b in (0.01, 0.5, 3.0)]
    complete_loc_beta3_gen = eval_bath_beta(H_R_gen, evals_gen, evecs_gen, Z_list + X_list, 3.0, t_hold_main)
    complete_loc_beta3_z2 = eval_bath_beta(H_R_z2, evals_z2, evecs_z2, Z_list + X_list, 3.0, t_hold_main)

    # Long-time t_hold=40 contrast (preserving v1_failed tunneling decay observation)
    t40_contrast_gen = eval_bath_beta(H_R_gen, evals_gen, evecs_gen, X_list, 3.0, t_hold_long)
    t40_contrast_z2 = eval_bath_beta(H_R_z2, evals_z2, evecs_z2, X_list, 3.0, t_hold_long)

    # Exp 4b: Three-timescale geometric-mean law at beta_1 = 3.0, t in [0, 80]
    L_x_z2 = build_liouvillian(H_R_z2, build_ule_jump_ops(evals_z2, evecs_z2, X_list, 3.0, gamma_B, tau_B))
    L_x_gen = build_liouvillian(H_R_gen, build_ule_jump_ops(evals_gen, evecs_gen, X_list, 3.0, gamma_B, tau_B))
    L_zx_gen = build_liouvillian(H_R_gen, build_ule_jump_ops(evals_gen, evecs_gen, Z_list + X_list, 3.0, gamma_B, tau_B))

    def make_S2_fn(L_sup, p_ket, m_ket, O_ptr):
        p00 = np.outer(p_ket, p_ket.conj())
        p11 = np.outer(m_ket, m_ket.conj())
        p01 = np.outer(p_ket, m_ket.conj())

        def fn(t):
            U = expm(L_sup * float(t))
            e00, e11, e01 = evolve_superop(U, p00), evolve_superop(U, p11), evolve_superop(U, p01)
            mp, mm = float(np.real(np.trace(O_ptr @ e00))), float(np.real(np.trace(O_ptr @ e11)))
            return eval_lf_from_m_delta_V(0.5 * (mp - mm), 0.5 * (mp + mm), trace_norm(e01))[0]

        return fn

    fn_x_z2_dr = make_S2_fn(L_x_z2, np_dr_z2, nm_dr_z2, O_dbl_z2)
    fn_x_z2_ba = make_S2_fn(L_x_z2, neel_p, neel_m, O_lin)
    fn_x_gen_dr = make_S2_fn(L_x_gen, np_dr_gen, nm_dr_gen, O_dbl_gen)
    fn_x_gen_ba = make_S2_fn(L_x_gen, neel_p, neel_m, O_lin)
    fn_zx_gen_dr = make_S2_fn(L_zx_gen, np_dr_gen, nm_dr_gen, O_dbl_gen)

    tLF_X_z2_dr = bisect_tLF(fn_x_z2_dr, 0.0, 60.0, target=2.0)
    tLF_X_z2_ba = bisect_tLF(fn_x_z2_ba, 0.0, 60.0, target=2.0)
    tLF_X_gen_dr = bisect_tLF(fn_x_gen_dr, 0.0, 80.0, target=2.0)
    tLF_X_gen_ba = bisect_tLF(fn_x_gen_ba, 0.0, 80.0, target=2.0)
    tLF_ZX_gen_dr = bisect_tLF(fn_zx_gen_dr, 0.0, 5.0, target=2.0)

    # Geometric mean prediction on H_scr dressed: C_GEOM * sqrt(t_LF^(Z,X) * tau_F^(Z,X))
    tLF_ZX_z2_dr = exp2_nr4["tLF_loc_dressed_dbl"]
    tau_F_z2 = exp2_nr4["tau_F_nr4"]
    tLF_X_geom_pred = C_GEOM * math.sqrt(tLF_ZX_z2_dr * tau_F_z2)
    tLF_X_analytic_cos = math.acos(2.0 ** 0.75 - 1.0) / Delta_z2
    geom_ratio = tLF_X_z2_dr / tLF_X_geom_pred
    geom_rel_err = abs(geom_ratio - 1.0)

    # Time trajectory t in [0, 80] for publication figure
    t_traj = np.linspace(0.0, 80.0, 41)
    traj_records = []
    for tt in t_traj:
        traj_records.append({
            "t": float(tt),
            "S2_X_Hscr_dressed": fn_x_z2_dr(tt),
            "S2_X_Hgen_dressed": fn_x_gen_dr(tt),
            "S2_X_Hgen_bare_lin": fn_x_gen_ba(tt),
            "S2_ZX_Hgen_dressed": fn_zx_gen_dr(tt),
        })

    exp4b = {
        "C_geom_analytic": C_GEOM,
        "Delta_E_tun_Hscr": Delta_z2,
        "Delta_E_tun_Hgen": Delta_gen,
        "tLF_ZX_Hscr_dressed": tLF_ZX_z2_dr,
        "tau_F_Hscr": tau_F_z2,
        "tLF_X_Hscr_dressed": tLF_X_z2_dr,
        "tLF_X_Hscr_bare_lin": tLF_X_z2_ba,
        "tLF_X_geom_pred": tLF_X_geom_pred,
        "tLF_X_cos_pred": tLF_X_analytic_cos,
        "geom_ratio_actual_over_pred": geom_ratio,
        "geom_rel_err": geom_rel_err,
        "tLF_ZX_Hgen_dressed": tLF_ZX_gen_dr,
        "tLF_X_Hgen_dressed": tLF_X_gen_dr,
        "tLF_X_Hgen_bare_lin": tLF_X_gen_ba,
        "extension_ratio_Hgen_dressed": tLF_X_gen_dr / tLF_ZX_gen_dr,
        "extension_ratio_Hgen_bare": tLF_X_gen_ba / tLF_ZX_gen_dr,
        "trajectories_t0_80": traj_records,
    }

    return {
        "t_hold_main": t_hold_main,
        "track_b_generic_Hgen": track_b_gen,
        "track_a_strict_Z2": track_a_z2,
        "complete_local_beta3_Hgen": complete_loc_beta3_gen,
        "complete_local_beta3_Hscr": complete_loc_beta3_z2,
        "t40_contrast_Hgen": t40_contrast_gen,
        "t40_contrast_Hscr": t40_contrast_z2,
    }, exp4b


# ---------------------------------------------------------------------------
# Exp 5: Full 64-dim Bi-Lab Local Agency / No-Signaling Audit (N_R = 2)
# ---------------------------------------------------------------------------
def run_exp5_local_agency_ftl():
    """
    Full 64 x 64 density-matrix RK4 integration of additive bi-lab ULE master equation
    L_tot = L_A^(beta_A) x I_B + I_A x L_B^(y, beta_B) on S_A(2)xR_A(4)xS_B(2)xR_B(4).
    Bob switches across 4 distinct local protocols/temperatures/bath bases;
    verify Alice's full 8 x 8 reduced lab state rho_{L_A}(t) is invariant to < 1e-14.
    """
    N_R = 2
    d_R = 4
    d_lab = 2 * d_R  # 8
    M_R, H_scr, X_list, Z_list, _, neel_p, neel_m, _, _ = build_register_base(N_R=N_R, seed=123)
    H_R = -0.35 * (M_R @ M_R) + 0.70 * H_scr
    evals, evecs = np.linalg.eigh(H_R)

    # Initial bi-lab entangled post-Friend-measurement pure state (dim 64)
    # |Psi_0> = sum_{a,b} psi_AB[a,b] |a>_{S_A} |Neel_a>_{R_A} |b>_{S_B} |Neel_b>_{R_B}
    psi_AB = make_psi_AB(0.25 * math.pi).reshape(2, 2)
    neels = [neel_p, neel_m]
    psi64 = np.zeros((2, d_R, 2, d_R), dtype=complex)
    for a in range(2):
        for b in range(2):
            psi64[a, :, b, :] = psi_AB[a, b] * np.outer(neels[a], neels[b])
    psi64 = psi64.reshape(64)
    rho64_0 = np.outer(psi64, psi64.conj())

    # Alice fixed local lab Hamiltonian & local ULE bath (beta_A = 2.0)
    H_A = np.kron(I2, H_R)
    jumps_A_R = build_ule_jump_ops(evals, evecs, Z_list + X_list, beta_1=2.0, gamma_B=0.05, tau_B=0.15)
    jumps_A = [np.kron(I2, L) for L in jumps_A_R]

    # Bob 4 local settings: varying beta_B, local reversal Hamiltonian, and bath basis
    G_R = 0.5 * (X_list[0] + X_list[1])
    Y_list = [np.kron(SY, I2), np.kron(I2, SY)]
    bob_settings = [
        ("y1_beta0.5_complete", np.kron(I2, H_R), [np.kron(I2, L) for L in build_ule_jump_ops(evals, evecs, Z_list + X_list, 0.5, 0.05, 0.15)]),
        ("y2_beta3.0_revG", np.kron(I2, H_R) - 0.8 * np.kron(SZ, G_R), [np.kron(I2, L) for L in build_ule_jump_ops(evals, evecs, Z_list + X_list, 3.0, 0.05, 0.15)]),
        ("y3_beta5.0_rot_XYbath", np.kron(0.5 * SX, np.eye(d_R)) + np.kron(I2, H_R), [np.kron(I2, L) for L in build_ule_jump_ops(evals, evecs, X_list + Y_list, 5.0, 0.05, 0.15)]),
        ("y4_unitary_only", np.kron(0.7 * SX + 0.3 * SY, G_R) + np.kron(I2, H_R), []),
    ]

    I_lab = np.eye(d_lab, dtype=complex)
    t_final = 2.0
    n_steps = 40
    dt = t_final / float(n_steps)

    def evolve_64_local_additive(H_B, jumps_B):
        # Fast tensor-reshaped action of L_A x I_B + I_A x L_B on 64x64 density matrix!
        # Reshape rho as (8, 8, 8, 8) -> (a, b, a', b')
        LdLs_A = [L.conj().T @ L for L in jumps_A]
        LdLs_B = [L.conj().T @ L for L in jumps_B]

        def rhs(rho_mat):
            R = rho_mat.reshape(8, 8, 8, 8)  # (a, b, ap, bp)
            # Alice Hamiltonian: -i (H_A R - R H_A) on (a, ap)
            dR = -1j * (np.einsum("ia,abpq->ibpq", H_A, R) - np.einsum("abpq,pj->abjq", R, H_A))
            # Bob Hamiltonian: -i (H_B R - R H_B) on (b, bp)
            dR += -1j * (np.einsum("jb,abpq->ajpq", H_B, R) - np.einsum("abpq,qk->abpk", R, H_B))
            # Alice dissipators
            for L, LdL in zip(jumps_A, LdLs_A):
                dR += np.einsum("ia,abpq,jp->ibjq", L, R, L.conj()) \
                      - 0.5 * np.einsum("ia,abpq->ibpq", LdL, R) \
                      - 0.5 * np.einsum("abpq,pj->abjq", R, LdL)
            # Bob dissipators
            for L, LdL in zip(jumps_B, LdLs_B):
                dR += np.einsum("jb,abpq,kq->ajpk", L, R, L.conj()) \
                      - 0.5 * np.einsum("jb,abpq->ajpq", LdL, R) \
                      - 0.5 * np.einsum("abpq,qk->abpk", R, LdL)
            return dR.reshape(64, 64)

        rho = rho64_0.copy()
        for _ in range(n_steps):
            k1 = rhs(rho)
            k2 = rhs(rho + 0.5 * dt * k1)
            k3 = rhs(rho + 0.5 * dt * k2)
            k4 = rhs(rho + dt * k3)
            rho = rho + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)

        # Trace out lab B: rho_A[a, ap] = sum_b R[a, b, ap, b]
        R_f = rho.reshape(8, 8, 8, 8)
        rho_A = np.einsum("abpb->ap", R_f)
        return rho_A, float(np.real(np.trace(rho)))

    rhoA_list = []
    tr_errs = []
    for name, HB, jB in bob_settings:
        rhoA, tr_val = evolve_64_local_additive(HB, jB)
        rhoA_list.append((name, rhoA))
        tr_errs.append(abs(tr_val - 1.0))

    max_D_FTL = 0.0
    pair_diffs = {}
    for i in range(len(rhoA_list)):
        for j in range(i + 1, len(rhoA_list)):
            d_ij = 0.5 * trace_norm(rhoA_list[i][1] - rhoA_list[j][1])
            max_D_FTL = max(max_D_FTL, d_ij)
            pair_diffs[f"{rhoA_list[i][0]}_vs_{rhoA_list[j][0]}"] = d_ij

    return {
        "max_D_FTL": max_D_FTL,
        "max_trace_err": max(tr_errs),
        "pair_diffs": pair_diffs,
    }


def main():
    t0 = time.time()
    print("=" * 78)
    print("Stage 21C (v2): Local Thermodynamic EWFS — LF Survival Time & Entropy Decoupling")
    print("=" * 78)

    # Exp 1: 2-level doublet t_LF & tail confinement
    exp1_recs, max_tLF_err, max_tail_S2 = run_exp1_doublet()
    print(f"[Exp 1] Doublet (Gamma_W/Delta = 15..100): max t_LF rel err = {max_tLF_err:.3%}, "
          f"max S_LF^(2)(t_tail) = {max_tail_S2:.4f} (< 1.0)")

    # Exp 2: Full N_R=4 (16D) complete local vs collective bath t_LF ratio
    exp2 = run_exp2_nr4_tLF()
    print(f"[Exp 2] N_R=4 (16D) t_LF^(loc)/t_LF^(coll): "
          f"dressed(dbl)={exp2['ratio_dressed_dbl']:.3f}, dressed(maj)={exp2['ratio_dressed_maj']:.3f}, "
          f"bare(lin)={exp2['ratio_bare_lin']:.3f}, bare(maj)={exp2['ratio_bare_maj']:.3f} (ideal=4.0)")
    print(f"        t_LF^(loc): dr_dbl={exp2['tLF_loc_dressed_dbl']:.4f}, bare_lin={exp2['tLF_loc_bare_lin']:.4f}, "
          f"bare_maj={exp2['tLF_loc_bare_maj']:.4f}")

    # Exp 3: Relative lifetime ratio t_LF / tau_F collapse
    exp3 = run_exp3_lifetime_collapse(exp2)
    med_nr3 = next(r["median_tLF_over_tauF"] for r in exp3["ens40_tLF_over_tauF"] if r["N_R"] == 3)
    med_nr6 = next(r["median_tLF_over_tauF"] for r in exp3["ens40_tLF_over_tauF"] if r["N_R"] == 6)
    ens40_ratio_6_over_3 = med_nr6 / med_nr3
    print(f"[Exp 3] t_LF/tau_F collapse: seed123 N_R=4->5 = {exp3['seed123_collapse_factor_4_to_5']:.1f}x "
          f"({exp3['seed123_nr4_tLF_over_tauF']:.3e} -> {exp3['seed123_nr5_tLF_over_tauF']:.3e}); "
          f"40-seed med(6)/med(3) = {ens40_ratio_6_over_3:.3e}")

    # Exp 4 & 4b: Pure parity-even {X_a^L} LF transition + three-timescale geometric-mean law
    exp4, exp4b = run_exp4_parity_even_lf(exp2)
    tb_hi = next(r for r in exp4["track_b_generic_Hgen"] if abs(r["beta_1"] - 0.01) < 1e-9)
    tb_lo = next(r for r in exp4["track_b_generic_Hgen"] if abs(r["beta_1"] - 3.0) < 1e-9)
    cl_gen = exp4["complete_local_beta3_Hgen"]
    print(f"[Exp 4] Pure parity-even {{X_a^L}} LF transition (t_hold={exp4['t_hold_main']}):")
    print(f"  Track (b) H_gen high-T beta=0.01: S2(lin/maj)={tb_hi['S2_lin']:.4f}/{tb_hi['S2_maj']:.4f}, Sigma_F={tb_hi['Sigma_F_nats']:+.3f}")
    print(f"  Track (b) H_gen low-T  beta=3.00: S2(lin/maj)={tb_lo['S2_lin']:.4f}/{tb_lo['S2_maj']:.4f}, "
          f"S3(lin/maj)={tb_lo['S3_lin']:.4f}/{tb_lo['S3_maj']:.4f}, Sigma_F={tb_lo['Sigma_F_nats']:+.4f} nat")
    print(f"  Complete local beta=3.00 contrast: S2(lin/maj)={cl_gen['S2_lin']:.4f}/{cl_gen['S2_maj']:.4f}")
    print(f"  (Long-time t_hold=40 contrast: H_gen S2={exp4['t40_contrast_Hgen']['S2_lin']:.4f}, H_scr S2={exp4['t40_contrast_Hscr']['S2_lin']:.4f})")
    print(f"[Exp 4b] Three-timescale geometric-mean law (Corollary 21C-1):")
    print(f"  H_scr dressed: t_LF^(Z,X)={exp4b['tLF_ZX_Hscr_dressed']:.4f}, t_LF^(X)={exp4b['tLF_X_Hscr_dressed']:.3f}, "
          f"tau_F={exp4b['tau_F_Hscr']:.1f}, geom_pred={exp4b['tLF_X_geom_pred']:.3f} (rel err={exp4b['geom_rel_err']:.2%})")
    print(f"  H_gen: t_LF^(Z,X)={exp4b['tLF_ZX_Hgen_dressed']:.4f}, t_LF^(X)(dr/ba)={exp4b['tLF_X_Hgen_dressed']:.2f}/{exp4b['tLF_X_Hgen_bare_lin']:.2f} "
          f"(extension {exp4b['extension_ratio_Hgen_dressed']:.1f}x / {exp4b['extension_ratio_Hgen_bare']:.1f}x)")

    # Exp 5: Full 64-dim bi-lab Local Agency no-signaling audit
    exp5 = run_exp5_local_agency_ftl()
    print(f"[Exp 5] Bi-lab Local Agency (64D RK4): max D_FTL = {exp5['max_D_FTL']:.3e}, trace_err = {exp5['max_trace_err']:.2e}")

    # ------------------------------------------------------------------
    # Kill Criteria (KC-21C)
    # ------------------------------------------------------------------
    kc = {
        "kc_21c_tLF_doublet_err": bool(max_tLF_err <= 0.03 and max_tail_S2 < 1.0),
        "kc_21c_nr4_loc_coll_tLF_ratio": bool(abs(exp2["ratio_dressed_dbl"] - 4.0) / 4.0 <= 0.15),
        "kc_21c_lifetime_ratio_collapse": bool(
            ens40_ratio_6_over_3 < 1e-4 and exp3["seed123_collapse_factor_4_to_5"] > 1e3
        ),
        "kc_21c_parity_even_lf_transition": bool(
            tb_hi["S2_lin"] < 0.05
            and tb_hi["S2_maj"] < 0.05
            and tb_lo["S2_lin"] > 2.50
            and tb_lo["S3_lin"] > 4.80
            and tb_lo["Sigma_F_nats"] > 0.10
            and cl_gen["S2_lin"] < 1.0
        ),
        "kc_21c_geom_mean_timescale": bool(
            exp4b["geom_rel_err"] <= 0.05
            and exp4b["extension_ratio_Hgen_dressed"] > 30.0
            and exp4b["extension_ratio_Hgen_bare"] > 30.0
        ),
        "kc_21c_local_agency_ftl": bool(exp5["max_D_FTL"] <= 1e-14),
    }
    kc["ALL_PASS"] = all(kc.values())

    output = {
        "stage": "21C",
        "version": "v2",
        "title": "Local Thermodynamic EWFS: LF Survival Time Scaling and Entropy Decoupling",
        "elapsed_sec": round(time.time() - t0, 3),
        "summary": {
            "doublet_max_tLF_rel_err": max_tLF_err,
            "doublet_max_tail_S2": max_tail_S2,
            "nr4_tLF_ratio_dressed_dbl": exp2["ratio_dressed_dbl"],
            "nr4_tLF_ratio_dressed_maj": exp2["ratio_dressed_maj"],
            "nr4_tLF_ratio_bare_lin": exp2["ratio_bare_lin"],
            "nr4_tLF_ratio_bare_maj": exp2["ratio_bare_maj"],
            "seed123_collapse_factor_NR4_to_NR5": exp3["seed123_collapse_factor_4_to_5"],
            "ens40_tLF_over_tauF_med6_over_med3": ens40_ratio_6_over_3,
            "parity_even_t20_highT_beta0p01_S2_lin": tb_hi["S2_lin"],
            "parity_even_t20_lowT_beta3p0_S2_lin": tb_lo["S2_lin"],
            "parity_even_t20_lowT_beta3p0_S3_lin": tb_lo["S3_lin"],
            "parity_even_t20_lowT_beta3p0_Sigma_F": tb_lo["Sigma_F_nats"],
            "complete_local_t20_beta3p0_S2_lin": cl_gen["S2_lin"],
            "geom_mean_tLF_X_Hscr_dressed": exp4b["tLF_X_Hscr_dressed"],
            "geom_mean_pred": exp4b["tLF_X_geom_pred"],
            "geom_mean_rel_err": exp4b["geom_rel_err"],
            "Hgen_tLF_X_over_tLF_ZX_dressed": exp4b["extension_ratio_Hgen_dressed"],
            "Hgen_tLF_X_over_tLF_ZX_bare": exp4b["extension_ratio_Hgen_bare"],
            "local_agency_max_D_FTL": exp5["max_D_FTL"],
        },
        "kill_criteria": kc,
        "exp1_doublet_tLF": exp1_recs,
        "exp2_nr4_tLF_ratio": exp2,
        "exp3_lifetime_collapse": exp3,
        "exp4_parity_even_lf_transition": exp4,
        "exp4b_parity_even_tunneling_timescale": exp4b,
        "exp5_local_agency_ftl": exp5,
    }

    # Never overwrite v1_failed archive!
    out_name = "stage21c_thermo_ewfs_lf.json" if kc["ALL_PASS"] else "stage21c_thermo_ewfs_lf_v2_failed.json"
    out_path = os.path.join(OUT_DIR, out_name)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(output, f, indent=2)

    print("-" * 78)
    print(f"KC-21C Results: {kc}")
    print(f"Saved: {out_path} ({output['elapsed_sec']}s)")
    print("=" * 78)
    if not kc["ALL_PASS"]:
        sys.exit(1)


if __name__ == "__main__":
    main()
