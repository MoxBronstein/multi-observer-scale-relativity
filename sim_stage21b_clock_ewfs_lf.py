"""
Stage 21B: Closed Autonomous-Clock EWFS — Strict LF-Violating Sub-Island
========================================================================
Exact dual-2240-dim multistep sparse Krylov verification of Theorem 21B
(four-regime fine-grained phase diagram on (kappa_1, Omega_{C,W}), strict
LF-violating core sub-island inside Stage 20B coexistence window, intermediate
"coexistent-yet-LF-compliant" ring, strict-Z2 Wigner-only Bell vs LF separation
at kappa_1=0, and reverse sector-selective suppression even under fair-sampling
post-selection at Pi_unlatch > 1) from:
    papers/multi_observer/stage21_local_friendliness_draft.md

Kill Criteria (KC-21B, strictly enforced; failed JSON preserved as *_v1_failed.json):
  - kc_21b_zone1_scrambling_and_z2_split       : kappa_1=0 generic S_LF^(2) < 0.5;
                                                 strict-Z2 S_Bell^(23) > 2.4 & S_LF^(2) < 1.0
  - kc_21b_zone2a_lf_core_island               : kappa_1=0.35, Omega=32 loophole-free
                                                 S_LF^(2) > 2.20 & S_LF^(3) > 4.10 (lin & maj)
  - kc_21b_zone2b_coexist_compliant_ring       : kappa_1=0.60, Omega=32 has I_3^(F) > 0.80,
                                                 V_W^(loc) > 0.45, yet S_LF^(2) < 1.85 & S_LF^(3) < 3.5
  - kc_21b_zone3_reflection_and_reverse_filter : kappa_1=1.60, Omega=32 loophole-free
                                                 S_LF^(2) < 1.0 and post-selected S_LF^(cond) < 1.8
  - kc_21b_unitarity_energy                    : norm err <= 1e-12 and |Delta E_W| <= 1e-11
"""

import json
import math
import os
import sys
import time
import numpy as np
import scipy.sparse as sp
from scipy.linalg import expm
from scipy.sparse.linalg import expm_multiply

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = os.path.join(BASE_DIR, "results_stage21")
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


def von_neumann_entropy_bits(rho):
    evals = np.linalg.eigvalsh(0.5 * (rho + rho.conj().T))
    evals = evals[evals > 1e-15]
    return float(-np.sum(evals * np.log2(evals)))


def partial_trace(rho, dims, keep):
    n = len(dims)
    keep = sorted(keep)
    trace_out = [i for i in range(n) if i not in keep]
    arr = rho.reshape(dims + dims)
    cur_dims = list(dims)
    for idx in sorted(trace_out, reverse=True):
        n_cur = len(cur_dims)
        arr = np.trace(arr, axis1=idx, axis2=idx + n_cur)
        cur_dims.pop(idx)
    d_keep = int(np.prod(cur_dims)) if cur_dims else 1
    return arr.reshape((d_keep, d_keep))


def make_psi_AB(theta):
    phi_plus = np.array([1.0, 0.0, 0.0, 1.0], dtype=complex) / math.sqrt(2.0)
    Ry = expm(-0.5j * theta * SY)
    return np.kron(I2, Ry) @ phi_plus


PSI_PI4 = make_psi_AB(0.25 * math.pi)
PSI_PI6 = make_psi_AB(math.pi / 6.0)


def corr_E(EA, EB, psi_AB):
    return float(np.real(np.vdot(psi_AB, np.kron(EA, EB) @ psi_AB)))


def eval_lf2(E1, E2):
    return (
        corr_E(E1, E1, PSI_PI4)
        + corr_E(E1, E2, PSI_PI4)
        - corr_E(E2, E1, PSI_PI4)
        + corr_E(E2, E2, PSI_PI4)
    )


def eval_lf3(E1, E2, E3):
    return (
        corr_E(E1, E1, PSI_PI6)
        + corr_E(E1, E2, PSI_PI6)
        + corr_E(E2, E2, PSI_PI6)
        + corr_E(E2, E3, PSI_PI6)
        + corr_E(E3, E3, PSI_PI6)
        - corr_E(E3, E1, PSI_PI6)
    )


def build_register_base(N_R=4, seed=123):
    d_R = 2 ** N_R
    X_list, Y_list, Z_list = [], [], []
    M_R = np.zeros((d_R, d_R), dtype=complex)
    G_R = np.zeros((d_R, d_R), dtype=complex)
    for a in range(N_R):
        ox = [I2] * N_R; ox[a] = SX
        Xa = kron_list(ox); X_list.append(Xa); G_R += 0.5 * Xa
        oy = [I2] * N_R; oy[a] = SY
        Y_list.append(kron_list(oy))
        oz = [I2] * N_R; oz[a] = SZ
        Za = kron_list(oz); Z_list.append(Za); M_R += Za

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
    return M_R, G_R, H_scr, Z_list, P_Z2, neel_p, neel_m, O_lin, O_maj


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
    assert np.linalg.norm(H_odd @ neel_p) < 1e-14
    assert np.linalg.norm(H_odd @ neel_m) < 1e-14
    assert np.linalg.norm(H_odd @ P_Z2 + P_Z2 @ H_odd) < 1e-14
    H_gen = H_scr_z2 + eps_z * H_odd
    H_gen /= float(np.linalg.norm(H_gen, "fro") / math.sqrt(d_R))
    return H_gen


def compute_I3_from_branches(phi_p, phi_m, N_R=4):
    d_R = 2 ** N_R
    psi_SR = np.zeros(2 * d_R, dtype=complex)
    psi_SR[:d_R] = phi_p / math.sqrt(2.0)
    psi_SR[d_R:] = phi_m / math.sqrt(2.0)
    rho_SR = np.outer(psi_SR, psi_SR.conj())
    dims = [2] + [2] * N_R
    rho_S = partial_trace(rho_SR, dims, [0])
    H_S = von_neumann_entropy_bits(rho_S)
    I1_list = []
    for a in range(1, N_R + 1):
        rho_SRa = partial_trace(rho_SR, dims, [0, a])
        rho_Ra = partial_trace(rho_SRa, [2, 2], [1])
        I1_list.append(H_S + von_neumann_entropy_bits(rho_Ra) - von_neumann_entropy_bits(rho_SRa))
    I3_list = []
    for a in range(1, N_R + 1):
        for b in range(a + 1, N_R + 1):
            rho_SRab = partial_trace(rho_SR, dims, [0, a, b])
            rho_Rab = partial_trace(rho_SRab, [2, 2, 2], [1, 2])
            Iab = H_S + von_neumann_entropy_bits(rho_Rab) - von_neumann_entropy_bits(rho_SRab)
            I3_list.append(I1_list[a - 1] + I1_list[b - 1] - Iab)
    return float(np.mean(I1_list)), float(np.mean(I3_list))


def build_clock_sparse(d_C, Omega_C, m1, W):
    J_C = Omega_C / 4.0
    off = -J_C * np.ones(d_C - 1, dtype=complex)
    H_C = sp.diags([off, off], [-1, 1], shape=(d_C, d_C), format="csc")
    pi_pre = np.zeros(d_C, dtype=float); pi_pre[:m1] = 1.0
    pi_win = np.zeros(d_C, dtype=float); pi_win[m1 : m1 + W] = 1.0
    pi_post = np.zeros(d_C, dtype=float); pi_post[m1 + W :] = 1.0
    return H_C, sp.diags(pi_pre, format="csc"), sp.diags(pi_win, format="csc"), pi_post


def make_clock_packet(d_C, m0=35.0, sigma_C=4.0, k0=0.5 * math.pi):
    m = np.arange(d_C, dtype=float)
    psi = np.exp(-((m - m0) ** 2) / (4.0 * sigma_C ** 2)) * np.exp(1j * k0 * m)
    psi /= np.linalg.norm(psi)
    return psi


def evolve_multistep(H_sp, psi0, t_W, op_norm_est):
    n_steps = max(8, int(math.ceil(op_norm_est * t_W / 20.0)))
    dt = t_W / float(n_steps)
    psi = psi0.copy()
    for _ in range(n_steps):
        psi = expm_multiply(-1j * dt * H_sp, psi)
    return psi


def eval_ewfs_clock_point(
    kappa_1, Omega_CW, H_scr_eff, M_R, G_R, neel_p, neel_m, O_lin, O_maj,
    J_scr=0.70, t_hold=8.0, d_C=140, m0=35.0, sigma_C=4.0, m1=68, W=10,
):
    """Run one symmetric bi-lab autonomous-clock EWFS point via exact Lemma 21.0 factorization."""
    N_R = 4
    d_R = 16
    M2 = M_R @ M_R

    # Phase 1: Friend holds record
    H_F = J_scr * H_scr_eff - kappa_1 * M2
    U_F = expm(-1j * H_F * t_hold)
    phi_p = U_F @ neel_p
    phi_m = U_F @ neel_m
    I1_F, I3_F = compute_I3_from_branches(phi_p, phi_m, N_R=N_R)

    # Exact Friend pointer readout operators E^(1,lin) and E^(1,maj) (retaining exact delta bias!)
    mp_lin = float(np.real(np.vdot(phi_p, O_lin @ phi_p)))
    mm_lin = float(np.real(np.vdot(phi_m, O_lin @ phi_m)))
    m_lin = 0.5 * (mp_lin - mm_lin)
    delta_lin = 0.5 * (mp_lin + mm_lin)
    E1_lin = np.diag([mp_lin, mm_lin]).astype(complex)

    mp_maj = float(np.real(np.vdot(phi_p, O_maj @ phi_p)))
    mm_maj = float(np.real(np.vdot(phi_m, O_maj @ phi_m)))
    m_maj = 0.5 * (mp_maj - mm_maj)
    delta_maj = 0.5 * (mp_maj + mm_maj)
    E1_maj = np.diag([mp_maj, mm_maj]).astype(complex)

    # Phase 2: Wigner autonomous clock reversal (dual 2240-dim multistep Krylov)
    H_C_sp, Pi_pre_sp, Pi_win_sp, post_mask = build_clock_sparse(d_C, Omega_CW, m1, W)
    psi_C0 = make_clock_packet(d_C, m0=m0, sigma_C=sigma_C)
    Pi_unlatch = 2.0 * kappa_1 * (N_R ** 2) / Omega_CW
    g_W = (math.pi * Omega_CW) / (4.0 * W)

    I_R_sp = sp.eye(d_R, format="csc", dtype=complex)
    I_C_sp = sp.eye(d_C, format="csc", dtype=complex)
    H_base = (
        sp.kron(sp.csc_matrix(J_scr * H_scr_eff), I_C_sp, format="csc")
        - kappa_1 * sp.kron(sp.csc_matrix(M2), Pi_pre_sp, format="csc")
        + sp.kron(I_R_sp, H_C_sp, format="csc")
    )
    H_rev = g_W * sp.kron(sp.csc_matrix(G_R), Pi_win_sp, format="csc")
    H_W_p = H_base - H_rev
    H_W_m = H_base + H_rev

    t_W = 136.0 / Omega_CW
    op_norm_est = 0.5 * Omega_CW + kappa_1 * (N_R ** 2) + g_W * (0.5 * N_R) + 3.0 * J_scr

    psi0_p = np.kron(phi_p, psi_C0)
    psi0_m = np.kron(phi_m, psi_C0)
    E0_p = float(np.real(np.vdot(psi0_p, H_W_p @ psi0_p)))
    E0_m = float(np.real(np.vdot(psi0_m, H_W_m @ psi0_m)))

    psit_p = evolve_multistep(H_W_p, psi0_p, t_W, op_norm_est)
    psit_m = evolve_multistep(H_W_m, psi0_m, t_W, op_norm_est)

    norm_err = max(abs(np.linalg.norm(psit_p) - 1.0), abs(np.linalg.norm(psit_m) - 1.0))
    Et_p = float(np.real(np.vdot(psit_p, H_W_p @ psit_p)))
    Et_m = float(np.real(np.vdot(psit_m, H_W_m @ psit_m)))
    dE_W = 0.5 * (abs(Et_p - E0_p) + abs(Et_m - E0_m))

    Ap = psit_p.reshape(d_R, d_C)
    Am = psit_m.reshape(d_R, d_C)
    post_idx = post_mask > 0.5

    Tp = float(np.sum(np.abs(Ap[:, post_idx]) ** 2))
    Tm = float(np.sum(np.abs(Am[:, post_idx]) ** 2))
    T_trans = 0.5 * (Tp + Tm)

    # Coherence block: c = <Psi_- | Pi_post | Psi_+> = Tr[Pi_post |Psi_+><Psi_-|] = V * e^{i phi}
    c_post = complex(np.vdot(Am[:, post_idx], Ap[:, post_idx]))
    V_loc = float(abs(c_post))
    phi = float(np.angle(c_post)) if V_loc > 1e-15 else 0.0
    V_cond = V_loc / T_trans if T_trans > 1e-12 else 0.0

    # Exact effective single-qubit operators (loophole-free: 0 outside Pi_post)
    # E^(W, Z) = diag(+Tp, -Tm)
    E_WZ = np.diag([Tp, -Tm]).astype(complex)
    # E^(2, opt) = V_loc * SX (optimal local phase alpha* = -phi)
    E2_opt = V_loc * SX
    # E^(2, fix) = V_loc * (cos(phi)*SX + sin(phi)*SY)
    E2_fix = V_loc * (math.cos(phi) * SX + math.sin(phi) * SY)

    # 3-setting Wigner operators (gamma_2 = pi/3, gamma_3 = 2*pi/3)
    s3_2 = 0.5 * math.sqrt(3.0)
    E3_2_opt = 0.5 * E_WZ + s3_2 * E2_opt
    E3_3_opt = -0.5 * E_WZ + s3_2 * E2_opt
    E3_2_fix = 0.5 * E_WZ + s3_2 * E2_fix
    E3_3_fix = -0.5 * E_WZ + s3_2 * E2_fix

    # Post-selected (fair-sampling) conditional operator for Zone III audit
    E2_cond = V_cond * SX
    E_WZ_cond = np.diag([Tp / T_trans, -Tm / T_trans]).astype(complex) if T_trans > 1e-12 else np.zeros((2, 2), dtype=complex)
    E3_2_cond = 0.5 * E_WZ_cond + s3_2 * E2_cond
    E3_3_cond = -0.5 * E_WZ_cond + s3_2 * E2_cond

    # Evaluate all LF & Wigner-only Bell functionals
    S2_lin_opt = eval_lf2(E1_lin, E2_opt)
    S2_maj_opt = eval_lf2(E1_maj, E2_opt)
    S2_lin_fix = eval_lf2(E1_lin, E2_fix)
    S2_maj_fix = eval_lf2(E1_maj, E2_fix)

    S3_lin_opt = eval_lf3(E1_lin, E3_2_opt, E3_3_opt)
    S3_maj_opt = eval_lf3(E1_maj, E3_2_opt, E3_3_opt)
    S3_lin_fix = eval_lf3(E1_lin, E3_2_fix, E3_3_fix)
    S3_maj_fix = eval_lf3(E1_maj, E3_2_fix, E3_3_fix)

    S2_lin_cond = eval_lf2(E1_lin, E2_cond)
    S2_maj_cond = eval_lf2(E1_maj, E2_cond)
    S3_lin_cond = eval_lf3(E1_lin, E3_2_cond, E3_3_cond)

    # Wigner-only Bell (CHSH using only Wigner's post-reversal Z_S and X_S)
    S_Bell_23 = eval_lf2(E_WZ, E2_opt)

    return {
        "kappa_1": float(kappa_1),
        "Omega_CW": float(Omega_CW),
        "Pi_unlatch": float(Pi_unlatch),
        "I1_F": I1_F,
        "I3_F": I3_F,
        "m_lin": m_lin,
        "delta_lin": delta_lin,
        "m_maj": m_maj,
        "delta_maj": delta_maj,
        "T_trans": T_trans,
        "Tp": Tp,
        "Tm": Tm,
        "V_W_loc": V_loc,
        "V_W_cond": V_cond,
        "phi_rad": phi,
        "S2_lin_opt": S2_lin_opt,
        "S2_maj_opt": S2_maj_opt,
        "S2_lin_fix": S2_lin_fix,
        "S2_maj_fix": S2_maj_fix,
        "S3_lin_opt": S3_lin_opt,
        "S3_maj_opt": S3_maj_opt,
        "S3_lin_fix": S3_lin_fix,
        "S3_maj_fix": S3_maj_fix,
        "S2_lin_cond": S2_lin_cond,
        "S2_maj_cond": S2_maj_cond,
        "S3_lin_cond": S3_lin_cond,
        "S_Bell_23": S_Bell_23,
        "norm_err": float(norm_err),
        "dE_W": float(dE_W),
    }


def main():
    t0 = time.time()
    print("=" * 78)
    print("Stage 21B: Closed Autonomous-Clock EWFS — Strict LF-Violating Sub-Island")
    print("=" * 78)

    N_R = 4
    J_scr = 0.70
    M_R, G_R, H_scr_z2, Z_list, P_Z2, neel_p, neel_m, O_lin, O_maj = build_register_base(N_R=N_R, seed=123)
    H_scr_gen = build_generic_scrambler(H_scr_z2, Z_list, P_Z2, neel_p, neel_m, eps_z=0.6, z_seed=2026)

    # 1. 1D kappa_1 slice at Omega_{C,W} = 32.0 (dual-track: generic DFS + strict Z2)
    Omega_main = 32.0
    kappa_slice = [0.0, 0.05, 0.12, 0.20, 0.28, 0.35, 0.45, 0.60, 0.80, 1.00, 1.25, 1.60, 1.80]
    exp1_gen = []
    exp1_z2 = []
    max_norm_err, max_dE = 0.0, 0.0

    print(f"[Exp 1] 1D kappa_1 slice at Omega_CW={Omega_main}:")
    for kap in kappa_slice:
        rg = eval_ewfs_clock_point(kap, Omega_main, H_scr_gen, M_R, G_R, neel_p, neel_m, O_lin, O_maj, J_scr=J_scr)
        rz = eval_ewfs_clock_point(kap, Omega_main, H_scr_z2, M_R, G_R, neel_p, neel_m, O_lin, O_maj, J_scr=J_scr)
        exp1_gen.append(rg)
        exp1_z2.append(rz)
        max_norm_err = max(max_norm_err, rg["norm_err"], rz["norm_err"])
        max_dE = max(max_dE, rg["dE_W"], rz["dE_W"])

        if kap in (0.0, 0.35, 0.60, 1.00, 1.60):
            print(f"  kappa={kap:4.2f}: I3={rg['I3_F']:+.3f}, m(lin/maj)={rg['m_lin']:.3f}/{rg['m_maj']:.3f}, "
                  f"V={rg['V_W_loc']:.3f} (phi={rg['phi_rad']:+.2f}), "
                  f"S2(lin/maj)={rg['S2_lin_opt']:.3f}/{rg['S2_maj_opt']:.3f} (fix={rg['S2_lin_fix']:.3f}), "
                  f"S3(lin/maj)={rg['S3_lin_opt']:.3f}/{rg['S3_maj_opt']:.3f}, "
                  f"S2_cond={rg['S2_lin_cond']:.3f} | Z2: S_Bell23={rz['S_Bell_23']:.3f}, S2_LF={rz['S2_lin_opt']:.3f}")

    # 2. 2D (kappa_1, Omega_{C,W}) four-regime phase diagram
    kappa_2d = [0.0, 0.15, 0.30, 0.45, 0.65, 0.90, 1.20, 1.60]
    omega_2d = [12.0, 18.0, 24.0, 32.0, 40.0, 48.0]
    exp2_phase2d = []
    for om in omega_2d:
        for kap in kappa_2d:
            r2d = eval_ewfs_clock_point(kap, om, H_scr_gen, M_R, G_R, neel_p, neel_m, O_lin, O_maj, J_scr=J_scr)
            max_norm_err = max(max_norm_err, r2d["norm_err"])
            max_dE = max(max_dE, r2d["dE_W"])
            exp2_phase2d.append({
                "kappa_1": kap,
                "Omega_CW": om,
                "Pi_unlatch": r2d["Pi_unlatch"],
                "I3_F": r2d["I3_F"],
                "V_W_loc": r2d["V_W_loc"],
                "m_lin": r2d["m_lin"],
                "m_maj": r2d["m_maj"],
                "S2_lin_opt": r2d["S2_lin_opt"],
                "S2_maj_opt": r2d["S2_maj_opt"],
                "S3_lin_opt": r2d["S3_lin_opt"],
                "S3_maj_opt": r2d["S3_maj_opt"],
                "S2_lin_cond": r2d["S2_lin_cond"],
            })
    print(f"[Exp 2] 2D phase diagram ({len(exp2_phase2d)} pts) done. max_norm_err={max_norm_err:.2e}, max_dE={max_dE:.2e}")

    # ------------------------------------------------------------------
    # Kill Criteria (KC-21B)
    # ------------------------------------------------------------------
    r_z1 = next(r for r in exp1_gen if abs(r["kappa_1"] - 0.0) < 1e-9)
    r_z1_z2 = next(r for r in exp1_z2 if abs(r["kappa_1"] - 0.0) < 1e-9)
    r_z2a = next(r for r in exp1_gen if abs(r["kappa_1"] - 0.35) < 1e-9)
    r_z2b = next(r for r in exp1_gen if abs(r["kappa_1"] - 0.60) < 1e-9)
    r_z3 = next(r for r in exp1_gen if abs(r["kappa_1"] - 1.60) < 1e-9)

    kc = {
        "kc_21b_zone1_scrambling_and_z2_split": bool(
            r_z1["S2_lin_opt"] < 0.50
            and r_z1_z2["S_Bell_23"] > 2.40
            and r_z1_z2["S2_lin_opt"] < 1.00
        ),
        "kc_21b_zone2a_lf_core_island": bool(
            r_z2a["S2_lin_opt"] > 2.20
            and r_z2a["S3_lin_opt"] > 4.10
            and r_z2a["S2_maj_opt"] > 2.20
            and r_z2a["S3_maj_opt"] > 4.10
        ),
        "kc_21b_zone2b_coexist_compliant_ring": bool(
            r_z2b["I3_F"] > 0.80
            and r_z2b["V_W_loc"] > 0.45
            and r_z2b["S2_lin_opt"] < 1.85
            and r_z2b["S3_lin_opt"] < 3.50
            and r_z2b["S2_maj_opt"] < 1.85
            and r_z2b["S3_maj_opt"] < 3.50
        ),
        "kc_21b_zone3_reflection_and_reverse_filter": bool(
            r_z3["S2_lin_opt"] < 1.00
            and r_z3["S2_maj_opt"] < 1.00
            and r_z3["S2_lin_cond"] < 1.80
            and r_z3["S2_maj_cond"] < 1.80
        ),
        "kc_21b_unitarity_energy": bool(max_norm_err <= 1e-12 and max_dE <= 1e-11),
    }
    kc["ALL_PASS"] = all(kc.values())

    output = {
        "stage": "21B",
        "title": "Closed Autonomous-Clock EWFS: Strict LF-Violating Sub-Island",
        "elapsed_sec": round(time.time() - t0, 3),
        "summary": {
            "zone1_kappa0_gen": {
                "I3_F": r_z1["I3_F"], "S2_lin_opt": r_z1["S2_lin_opt"], "S3_lin_opt": r_z1["S3_lin_opt"],
            },
            "zone1_kappa0_strict_z2": {
                "S_Bell_23": r_z1_z2["S_Bell_23"], "S2_lin_opt": r_z1_z2["S2_lin_opt"], "V_W_loc": r_z1_z2["V_W_loc"], "m_lin": r_z1_z2["m_lin"],
            },
            "zone2a_kappa0p35_core": {
                "I3_F": r_z2a["I3_F"], "V_W_loc": r_z2a["V_W_loc"], "phi_rad": r_z2a["phi_rad"],
                "S2_lin_opt": r_z2a["S2_lin_opt"], "S2_maj_opt": r_z2a["S2_maj_opt"],
                "S2_lin_fix": r_z2a["S2_lin_fix"], "S3_lin_opt": r_z2a["S3_lin_opt"], "S3_maj_opt": r_z2a["S3_maj_opt"],
            },
            "zone2b_kappa0p60_ring": {
                "I3_F": r_z2b["I3_F"], "V_W_loc": r_z2b["V_W_loc"],
                "S2_lin_opt": r_z2b["S2_lin_opt"], "S2_maj_opt": r_z2b["S2_maj_opt"],
                "S3_lin_opt": r_z2b["S3_lin_opt"], "S3_maj_opt": r_z2b["S3_maj_opt"],
            },
            "zone3_kappa1p60_reflection": {
                "I3_F": r_z3["I3_F"], "V_W_loc": r_z3["V_W_loc"], "V_W_cond": r_z3["V_W_cond"],
                "S2_lin_opt": r_z3["S2_lin_opt"], "S2_lin_cond": r_z3["S2_lin_cond"], "S2_maj_cond": r_z3["S2_maj_cond"],
            },
            "max_norm_err": max_norm_err,
            "max_dE_W": max_dE,
        },
        "kill_criteria": kc,
        "exp1_1d_slice_generic": exp1_gen,
        "exp1_1d_slice_strict_z2": exp1_z2,
        "exp2_phase_diagram_2d": exp2_phase2d,
    }

    out_name = "stage21b_clock_ewfs_lf.json" if kc["ALL_PASS"] else "stage21b_clock_ewfs_lf_v1_failed.json"
    out_path = os.path.join(OUT_DIR, out_name)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(output, f, indent=2)

    print("-" * 78)
    print(f"KC-21B Results: {kc}")
    print(f"Saved: {out_path} ({output['elapsed_sec']}s)")
    print("=" * 78)
    if not kc["ALL_PASS"]:
        sys.exit(1)


if __name__ == "__main__":
    main()
