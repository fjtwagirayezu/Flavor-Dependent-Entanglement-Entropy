#!/usr/bin/env python3
# lfhqcd_veneziano_entanglement_optionB_factorized_correlated_caseplots_smoothMI_QCDaligned.py
#
# QCD-aligned update:
#   (1) Flavor deformation acts as SCREENING of confinement:
#         U_flav  ->  - c_f * |X_f|^2   (softens the effective potential)
#   (2) Confinement scale softens with lambda (Veneziano screening):
#         kappa_eff(T,mu,lam) decreases mildly with lam, with a floor to preserve confinement.
#   (3) Correlated-spin proxy becomes LESS mixed for heavy flavors (heavy-quark decoupling intuition):
#         spin-mixing amplitude ~ kappa0/(m_f + kappa0)  instead of ~ m_f/kappa0.
#
# Produces:
#   outputs_optionB/
#     SA_vs_lambda_factorized.pdf, SA_vs_lambda_correlated.pdf, SA_vs_lambda_overlay.pdf
#     Flavor_Asymmetry_vs_Lambda_factorized.pdf, ..._correlated.pdf, ..._overlay.pdf
#     SA_vs_Temperature_factorized.pdf, SA_vs_Temperature_correlated.pdf, SA_vs_Temperature_overlay.pdf
#     Multiplicity_Fluctuation_vs_Lambda_factorized.pdf, ..._correlated.pdf, ..._overlay.pdf
#     Mutual_Information_vs_Lambda_factorized.pdf, ..._correlated.pdf, ..._overlay.pdf
#   plus CSVs for each (RAW, unsmoothed MI).
#
# Run:
#   python lfhqcd_veneziano_entanglement_optionB_factorized_correlated_caseplots_smoothMI_QCDaligned.py

import os, math, csv
import numpy as np
import matplotlib.pyplot as plt

# ---- Global plotting style ----
plt.rcParams.update({
    "font.size": 14,
    "axes.labelsize": 16,
    "axes.titlesize": 16,
    "xtick.labelsize": 14,
    "ytick.labelsize": 14,
    "legend.fontsize": 13,
    "lines.linewidth": 3
})

try:
    from scipy.linalg import eigh_tridiagonal
    SCIPY_EIG_OK = True
except Exception:
    SCIPY_EIG_OK = False

try:
    from scipy.signal import savgol_filter
    SCIPY_SAVGOL_OK = True
except Exception:
    SCIPY_SAVGOL_OK = False

HBARC_GEV_FM = 0.1973269804
FM_TO_GEVINV = 1.0 / HBARC_GEV_FM  # 1 fm = 5.06773 GeV^-1


class P:
    # Figure size (change these to increase height everywhere)
    fig_w = 8.0
    fig_h = 4.6

    # Vacuum scale
    kappa0 = 0.54  # GeV

    # Quantum numbers
    J = 1
    Lorb = 0 # L

    # z grid (GeV^-1)
    eps = 2.5e-3
    zmax = 20.0
    Nz = 4000

    # Option B universal confinement crossover in kappa_eff(T,mu)
    Tc_conf = 0.150
    dT_conf = 0.020
    muc_conf = 1.00
    dmu_conf = 0.10
    kappa_floor = 0.55  # kappa_eff -> kappa_floor*kappa0 at high T,mu

    # --- NEW: Veneziano screening in kappa_eff vs lambda ---
    b_lam_kappa = 0.20       # strength of screening vs lambda (0.1–0.3 is "mild")
    kappa_lam_floor = 0.70   # floor factor for lambda-screened kappa (keeps confinement)

    # Flavor deformation strength:
    #   c_f = kappa0^2 * c0*(lam + a lam^2)*w_f*F_T*F_mu
    c0 = 2.0
    a = 0.20
    w_light = 1.0
    w_charm = 1.15

    Tc_flav = 0.150
    dT_flav = 0.020
    muc_flav = 1.00
    dmu_flav = 0.10

    # Scans
    lam_min, lam_max, n_lam = 0.0, 2.0, 81
    T_min, T_max, n_T = 0.0, 0.30, 81

    # Regions
    Ls_fm = 1.0     # SA cut A=[eps, Ls]
    MI_L_fm = 1.0   # MI region length
    MI_d_fm = 1.0   # MI separation

    # Flavor inputs
    m_light = 0.005
    sig_light = (0.250)**3
    m_charm = 1.27
    sig_charm = (0.100)**3

    # Longitudinal profile
    Nx = 500
    x_min = 1e-4
    beta_x = 0.6

    # Correlated spin proxy strength
    spin_eta = 0.9
    # --- NEW: overall scale for correlated-spin mixing (keep small) ---
    spin_rel = 0.05

    # ---- MI plotting stabilization (plot-only) ----
    mi_zero_tol = 1e-12
    mi_enforce_nonnegative = True

    # Smoothing for MI plot (plot-only)
    mi_use_savgol_if_available = True
    mi_savgol_window = 11
    mi_savgol_poly = 3

    # Optional interpolation to finer lambda grid for MI plotting
    mi_interp_factor = 5

    # Moving-average fallback
    mi_movingavg_window = 7


# ---------- Option B: kappa_eff(T,mu,lam) ----------
def logistic_drop(x, x0, dx):
    return 1.0 / (1.0 + np.exp((x - x0) / dx))

def conf_factor_T(T):
    return logistic_drop(T, P.Tc_conf, P.dT_conf)

def conf_factor_mu(mu):
    return logistic_drop(mu, P.muc_conf, P.dmu_conf)

def kappa_eff(T, mu, lam):
    # T,mu crossover factor (1 in vacuum -> kappa0 ; drops to kappa_floor*kappa0 at high T,mu)
    f_TM = float(conf_factor_T(T) * conf_factor_mu(mu))
    kap_TM = P.kappa0 * (P.kappa_floor + (1.0 - P.kappa_floor) * f_TM)

    # Veneziano screening: more flavors => weaker effective confinement scale
    g_lam = 1.0 - P.b_lam_kappa * (float(lam) / (1.0 + float(lam)))
    g_lam = max(P.kappa_lam_floor, g_lam)

    return kap_TM * g_lam


# ---------- Model pieces ----------
def U_phi(z, J, kap):
    kp2 = kap**2
    return (kp2**2) * (z**2) + 2.0 * kp2 * (J - 1.0)

def X_f(z, m_q, sigma, kap):
    alpha = (kap**2) / 2.0
    return (m_q * z + sigma * z**3) * np.exp(-alpha * z**2)

def F_T_flav(T):
    return 1.0 / (1.0 + np.exp((T - P.Tc_flav) / P.dT_flav))

def F_mu_flav(mu):
    return 1.0 / (1.0 + np.exp((mu - P.muc_flav) / P.dmu_flav))

def tilde_c(lam, T, mu, w_f):
    return P.c0 * (lam + P.a * lam**2) * w_f * F_T_flav(T) * F_mu_flav(mu)

def c_f(lam, T, mu, w_f):
    # use kappa0 here to avoid double-counting melt (kappa_eff already melts confinement)
    return (P.kappa0**2) * tilde_c(lam, T, mu, w_f)

def V_eff(z, lam, T, mu, m_q, sigma, w_f):
    kap = kappa_eff(T, mu, lam)
    cent = (P.Lorb**2 - 0.25) / (z**2)

    # --- QCD-aligned screening: flavor term SOFTENS the effective potential ---
    Uflav = - c_f(lam, T, mu, w_f) * (np.abs(X_f(z, m_q, sigma, kap))**2)

    return U_phi(z, P.J, kap) + cent + Uflav


# ---------- Eigenproblem ----------
def ground_state(z, Vz):
    dz = z[1] - z[0]
    Vi = Vz[1:-1]
    Nin = len(Vi)

    off = -1.0 / dz**2 * np.ones(Nin - 1)
    diag = (2.0 / dz**2) * np.ones(Nin) + Vi

    if SCIPY_EIG_OK:
        evals, evecs = eigh_tridiagonal(diag, off, select='i', select_range=(0, 0))
        M2 = float(evals[0])
        psi_in = evecs[:, 0]
    else:
        H = np.diag(diag) + np.diag(off, 1) + np.diag(off, -1)
        evals, evecs = np.linalg.eigh(H)
        M2 = float(evals[0])
        psi_in = evecs[:, 0]

    psi = np.zeros_like(z)
    psi[1:-1] = psi_in
    norm = np.sqrt(np.sum(psi**2) * dz)
    psi /= (norm + 1e-300)

    if psi[np.argmax(np.abs(psi))] < 0:
        psi *= -1.0
    return M2, psi


# ---------- Longitudinal profile ----------
def x_grid_and_varphi():
    x = np.linspace(P.x_min, 1.0 - P.x_min, P.Nx)
    dx = x[1] - x[0]
    v = (x**P.beta_x) * ((1.0 - x)**P.beta_x)
    v = v / np.sqrt(np.sum(v**2) * dx)
    return x, dx, v


# ---------- Low-rank rho^(z) = U U^T ----------
def build_U_factorized_spin(z, psi):
    dz = z[1] - z[0]
    u = np.sqrt(dz) * psi
    return u.reshape(-1, 1)

def build_U_correlated_spin(z, psi, flavor_tag, T, mu, lam):
    dz = z[1] - z[0]
    x, dx, varphi = x_grid_and_varphi()
    w_x = (varphi**2) * dx

    if flavor_tag == "light":
        m_f = P.m_light
    elif flavor_tag == "charm":
        m_f = P.m_charm
    else:
        raise ValueError("flavor_tag must be 'light' or 'charm'")

    A = np.ones_like(x)

    # --- QCD-aligned: heavy flavors are LESS relativistic => weaker spin-orbit mixing ---
    # Old (bad for QCD intuition):  ~ (m_f/kappa0)
    # New (better):                 ~ (kappa0/(m_f+kappa0))
    mass_factor = (P.kappa0 / (m_f + P.kappa0))
    B = P.spin_eta * P.spin_rel * mass_factor * np.sqrt(x * (1.0 - x))

    c0 = 2.0 * np.sum(w_x * (A**2))
    c1 = 2.0 * np.sum(w_x * (B**2))

    kap = kappa_eff(T, mu, lam)
    g = kap * z

    u0 = np.sqrt(dz * c0) * psi
    u1 = np.sqrt(dz * c1) * (g * psi)

    U = np.stack([u0, u1], axis=1)
    tr = float(np.sum(U**2))
    U /= np.sqrt(tr + 1e-300)
    return U


# ---------- Entropy helpers (STABLE) ----------
def binary_entropy(p):
    p = float(np.clip(p, 1e-30, 1.0 - 1e-30))
    return -p * math.log(p) - (1.0 - p) * math.log1p(-p)

def vn_entropy_from_eigs(eigs):
    s = 0.0
    for lam in eigs:
        lam = float(lam)
        if lam > 1e-30:
            s -= lam * math.log(lam)
    return s

def S_region_from_U(U, mask):
    U_R = U[mask, :]
    if U_R.shape[0] == 0:
        return 0.0, 0.0

    p = float(np.sum(U_R * U_R))  # ||U_R||_F^2
    if p <= 1e-30:
        return 0.0, p

    r = U_R.shape[1]

    if r == 1:
        return float(binary_entropy(p)), p

    G = (U_R.T @ U_R) / p
    eigs = np.linalg.eigvalsh(G)
    S1 = vn_entropy_from_eigs(eigs)
    SR = binary_entropy(p) + p * S1
    return float(SR), p


# ---------- Regions ----------
def interval_mask(z, zlo, zhi):
    return (z >= zlo) & (z <= zhi)

def make_A_mask(z):
    Ls = P.Ls_fm * FM_TO_GEVINV
    return interval_mask(z, P.eps, Ls)

def make_MI_masks(z):
    L = P.MI_L_fm * FM_TO_GEVINV
    d = P.MI_d_fm * FM_TO_GEVINV
    zA_lo, zA_hi = P.eps, P.eps + L
    zB_lo, zB_hi = P.eps + L + d, P.eps + 2.0 * L + d
    maskA = interval_mask(z, zA_lo, zA_hi)
    maskB = interval_mask(z, zB_lo, zB_hi)
    maskU = maskA | maskB
    return maskA, maskB, maskU


# ---------- Cache + solve ----------
_SOLVE_CACHE = {}

def solve_point(lam, T, mu, flavor_tag, spin_structure):
    key = (round(float(lam), 10), round(float(T), 10), round(float(mu), 10), flavor_tag, spin_structure)
    if key in _SOLVE_CACHE:
        return _SOLVE_CACHE[key]

    z = np.linspace(P.eps, P.zmax, P.Nz)

    if flavor_tag == "light":
        m_q, sig, w_f = P.m_light, P.sig_light, P.w_light
    elif flavor_tag == "charm":
        m_q, sig, w_f = P.m_charm, P.sig_charm, P.w_charm
    else:
        raise ValueError("flavor_tag must be 'light' or 'charm'")

    Vz = V_eff(z, lam, T, mu, m_q, sig, w_f)
    M2, psi = ground_state(z, Vz)

    if spin_structure == "factorized":
        U = build_U_factorized_spin(z, psi)
    elif spin_structure == "correlated":
        U = build_U_correlated_spin(z, psi, flavor_tag, T, mu, lam)
    else:
        raise ValueError("spin_structure must be 'factorized' or 'correlated'")

    maskA = make_A_mask(z)
    SA, pA = S_region_from_U(U, maskA)

    maskA_mi, maskB_mi, maskU_mi = make_MI_masks(z)
    SA_mi, _ = S_region_from_U(U, maskA_mi)
    SB_mi, _ = S_region_from_U(U, maskB_mi)
    SU_mi, _ = S_region_from_U(U, maskU_mi)

    IAB_raw = float(SA_mi + SB_mi - SU_mi)

    out = {"SA": float(SA), "pA": float(pA), "IAB": IAB_raw, "M2": float(M2)}
    _SOLVE_CACHE[key] = out
    return out


# ---------- MI plot post-processing (plot-only) ----------
def clamp_mi_for_plot(arr, tol):
    arr = np.asarray(arr, dtype=float)
    arr[np.abs(arr) < tol] = 0.0
    if P.mi_enforce_nonnegative:
        arr[arr < 0.0] = 0.0
    return arr

def moving_average(y, w):
    y = np.asarray(y, dtype=float)
    if w <= 1:
        return y
    w = int(w)
    if w % 2 == 0:
        w += 1
    pad = w // 2
    yp = np.pad(y, (pad, pad), mode="edge")
    ker = np.ones(w) / w
    return np.convolve(yp, ker, mode="valid")

def smooth_mi_for_plot(y):
    y = np.asarray(y, dtype=float)
    if P.mi_use_savgol_if_available and SCIPY_SAVGOL_OK:
        w = int(P.mi_savgol_window)
        if w % 2 == 0:
            w += 1
        w = min(w, len(y) if len(y) % 2 == 1 else len(y) - 1)
        if w >= 5:
            poly = min(int(P.mi_savgol_poly), w - 2)
            return savgol_filter(y, window_length=w, polyorder=poly, mode="interp")
        return y
    return moving_average(y, P.mi_movingavg_window)

def interp_fine(x, y, factor):
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    if factor <= 1:
        return x, y
    xf = np.linspace(x[0], x[-1], factor * len(x))
    yf = np.interp(xf, x, y)
    return xf, yf


# ---------- IO ----------
def ensure_outdir():
    outdir = "outputs_optionB"
    os.makedirs(outdir, exist_ok=True)
    return outdir

def write_csv(path, header, rows):
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)

def save_pdf(path, x, y, xlabel, ylabel, title, label=None, vline=None, figsize=None):
    plt.figure(figsize=(P.fig_w, P.fig_h) if figsize is None else figsize)
    if label is None:
        plt.plot(x, y)
    else:
        plt.plot(x, y, label=label)
        plt.legend()
    if vline is not None:
        plt.axvline(vline, linestyle=":")
    plt.xlabel(xlabel)
    plt.ylabel(ylabel)
    plt.title(title)
    plt.tight_layout()
    plt.savefig(path)
    plt.close()

def save_overlay_pdf(
    path, x, y1, y2, xlabel, ylabel, title,
    lab1=r"$\rho_{\otimes}=\rho_z\otimes\rho_s$ (factorized spin)",
    lab2=r"$\rho_{\not\!\otimes}^{(z)}=\mathrm{Tr}_s\!\left(|\Psi\rangle\langle\Psi|\right)$ (correlated spin)",
    vline=None,
    figsize=None
):
    plt.figure(figsize=(P.fig_w, P.fig_h) if figsize is None else figsize)
    plt.plot(x, y1, linestyle="--", label=lab1)
    plt.plot(x, y2, linestyle="-",  label=lab2)
    if vline is not None:
        plt.axvline(vline, linestyle=":")
    plt.xlabel(xlabel)
    plt.ylabel(ylabel)
    plt.title(title)
    plt.legend()
    plt.tight_layout()
    plt.savefig(path)
    plt.close()

def save_SA_T_overlay(path, T_grid,
                      SA_l0_fact, SA_l0_corr,
                      SA_l1_fact, SA_l1_corr,
                      vline=None, figsize=None):
    # One figure, 4 curves:
    plt.figure(figsize=(P.fig_w, P.fig_h) if figsize is None else figsize)
    plt.plot(T_grid, SA_l0_fact, linestyle="--",
             label=r"$\lambda=0,\ \rho_{\otimes}$ (factorized)")
    plt.plot(T_grid, SA_l0_corr, linestyle="-",
             label=r"$\lambda=0,\ \rho_{\not\!\otimes}^{(z)}$ (correlated)")
    plt.plot(T_grid, SA_l1_fact, linestyle="--",
             label=r"$\lambda=1,\ \rho_{\otimes}$ (factorized)")
    plt.plot(T_grid, SA_l1_corr, linestyle="-",
             label=r"$\lambda=1,\ \rho_{\not\!\otimes}^{(z)}$ (correlated)")

    if vline is not None:
        plt.axvline(vline, linestyle=":")

    plt.xlabel(r"$T$ (GeV)")
    plt.ylabel(r"$S_A$")
    plt.title(r"$S_A(T)$ at $\mu=0$ (factorized vs correlated spin)")
    plt.legend()
    plt.tight_layout()
    plt.savefig(path)
    plt.close()


# ---------- Main ----------
def main():
    outdir = ensure_outdir()
    lam_grid = np.linspace(P.lam_min, P.lam_max, P.n_lam)
    T_grid   = np.linspace(P.T_min, P.T_max, P.n_T)

    FACT = "factorized"
    CORR = "correlated"

    # 1) SA vs lambda (T=0, mu=0) light
    SA_lam_fact = [solve_point(lam, 0.0, 0.0, "light", FACT)["SA"] for lam in lam_grid]
    SA_lam_corr = [solve_point(lam, 0.0, 0.0, "light", CORR)["SA"] for lam in lam_grid]

    save_overlay_pdf(os.path.join(outdir, "SA_vs_lambda_overlay.pdf"),
                     lam_grid, SA_lam_fact, SA_lam_corr,
                     r"$\lambda=N_f/N_c$", r"$S_A$",
                     r"$S_A(\lambda)$ at $T=0,\ \mu=0$")

    save_pdf(os.path.join(outdir, "SA_vs_lambda_factorized.pdf"),
             lam_grid, SA_lam_fact, r"$\lambda$", r"$S_A$",
             r"$S_A$ vs $\lambda$ (factorized spin, $T=0,\ \mu=0$)")

    save_pdf(os.path.join(outdir, "SA_vs_lambda_correlated.pdf"),
             lam_grid, SA_lam_corr, r"$\lambda$", r"$S_A$",
             r"$S_A$ vs $\lambda$ (correlated spin, $T=0,\ \mu=0$)")

    write_csv(os.path.join(outdir, "SA_vs_lambda.csv"),
              ["lambda", "SA_factorized", "SA_correlated"],
              list(zip(lam_grid, SA_lam_fact, SA_lam_corr)))

    # 2) Flavor asymmetry (light - charm) vs lambda
    dSA_fact, dSA_corr = [], []
    for lam in lam_grid:
        dSA_fact.append(
            solve_point(lam, 0.0, 0.0, "light", FACT)["SA"] -
            solve_point(lam, 0.0, 0.0, "charm", FACT)["SA"]
        )
        dSA_corr.append(
            solve_point(lam, 0.0, 0.0, "light", CORR)["SA"] -
            solve_point(lam, 0.0, 0.0, "charm", CORR)["SA"]
        )

    save_overlay_pdf(os.path.join(outdir, "Flavor_Asymmetry_vs_Lambda_overlay.pdf"),
                     lam_grid, dSA_fact, dSA_corr,
                     r"$\lambda=N_f/N_c$", r"$\Delta S_A$",
                     r"$\Delta S_A(\lambda)$ at $T=0,\ \mu=0$")

    save_pdf(os.path.join(outdir, "Flavor_Asymmetry_vs_Lambda_factorized.pdf"),
             lam_grid, dSA_fact, r"$\lambda$", r"$\Delta S_A$",
             r"$\Delta S_A$ vs $\lambda$ (factorized spin, $T=0,\ \mu=0$)")

    save_pdf(os.path.join(outdir, "Flavor_Asymmetry_vs_Lambda_correlated.pdf"),
             lam_grid, dSA_corr, r"$\lambda$", r"$\Delta S_A$",
             r"$\Delta S_A$ vs $\lambda$ (correlated spin, $T=0,\ \mu=0$)")

    write_csv(os.path.join(outdir, "Flavor_Asymmetry_vs_Lambda.csv"),
              ["lambda", "Delta_SA_factorized", "Delta_SA_correlated"],
              list(zip(lam_grid, dSA_fact, dSA_corr)))

    # 3) SA vs T (mu=0): compute λ=0 and λ=1 for BOTH spin structures
    SA_T_l0_fact, SA_T_l1_fact = [], []
    SA_T_l0_corr, SA_T_l1_corr = [], []
    for T in T_grid:
        SA_T_l0_fact.append(solve_point(0.0, T, 0.0, "light", FACT)["SA"])
        SA_T_l1_fact.append(solve_point(1.0, T, 0.0, "light", FACT)["SA"])
        SA_T_l0_corr.append(solve_point(0.0, T, 0.0, "light", CORR)["SA"])
        SA_T_l1_corr.append(solve_point(1.0, T, 0.0, "light", CORR)["SA"])

    # Separate PDFs (factorized only, correlated only)
    plt.figure(figsize=(P.fig_w, P.fig_h))
    plt.plot(T_grid, SA_T_l0_fact, linestyle="--", label=r"$\lambda=0$")
    plt.plot(T_grid, SA_T_l1_fact, linestyle="-",  label=r"$\lambda=1$")
    plt.axvline(P.Tc_conf, linestyle=":")
    plt.xlabel(r"$T$ (GeV)")
    plt.ylabel(r"$S_A$")
    plt.title(r"$S_A(T)$ at $\mu=0$ (factorized spin)")
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(outdir, "SA_vs_Temperature_factorized.pdf"))
    plt.close()

    plt.figure(figsize=(P.fig_w, P.fig_h))
    plt.plot(T_grid, SA_T_l0_corr, linestyle="--", label=r"$\lambda=0$")
    plt.plot(T_grid, SA_T_l1_corr, linestyle="-",  label=r"$\lambda=1$")
    plt.axvline(P.Tc_conf, linestyle=":")
    plt.xlabel(r"$T$ (GeV)")
    plt.ylabel(r"$S_A$")
    plt.title(r"$S_A(T)$ at $\mu=0$ (correlated spin)")
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(outdir, "SA_vs_Temperature_correlated.pdf"))
    plt.close()

    # Combined overlay (all four curves in one figure)
    save_SA_T_overlay(
        os.path.join(outdir, "SA_vs_Temperature_overlay.pdf"),
        T_grid,
        SA_T_l0_fact, SA_T_l0_corr,
        SA_T_l1_fact, SA_T_l1_corr,
        vline=P.Tc_conf
         # figsize=(8,6)  # uncomment if you want custom size for this one plot
    )

    write_csv(os.path.join(outdir, "SA_vs_Temperature.csv"),
              ["T", "SA_lam0_factorized", "SA_lam1_factorized", "SA_lam0_correlated", "SA_lam1_correlated"],
              list(zip(T_grid, SA_T_l0_fact, SA_T_l1_fact, SA_T_l0_corr, SA_T_l1_corr)))

    # 4) Multiplicity diagnostic vs lambda: SA * exp(SA)
    mult_fact = np.array(SA_lam_fact) * np.exp(np.array(SA_lam_fact))
    mult_corr = np.array(SA_lam_corr) * np.exp(np.array(SA_lam_corr))

    save_overlay_pdf(os.path.join(outdir, "Multiplicity_Fluctuation_vs_Lambda_overlay.pdf"),
                     lam_grid, mult_fact, mult_corr,
                     r"$\lambda=N_f/N_c$", r"$S_A e^{S_A}$",
                     r"Multiplicity diagnostic vs $\lambda$ at $T=0,\ \mu=0$")

    save_pdf(os.path.join(outdir, "Multiplicity_Fluctuation_vs_Lambda_factorized.pdf"),
             lam_grid, mult_fact, r"$\lambda$", r"$S_A e^{S_A}$",
             r"Multiplicity diagnostic vs $\lambda$ (factorized spin)")

    save_pdf(os.path.join(outdir, "Multiplicity_Fluctuation_vs_Lambda_correlated.pdf"),
             lam_grid, mult_corr, r"$\lambda$", r"$S_A e^{S_A}$",
             r"Multiplicity diagnostic vs $\lambda$ (correlated spin)")

    write_csv(os.path.join(outdir, "Multiplicity_Fluctuation_vs_Lambda.csv"),
              ["lambda", "diagnostic_factorized", "diagnostic_correlated"],
              list(zip(lam_grid, mult_fact.tolist(), mult_corr.tolist())))

    # 5) Mutual information vs lambda (T=0,mu=0) light — raw CSV + smooth plot
    MI_fact_raw = np.array([solve_point(lam, 0.0, 0.0, "light", FACT)["IAB"] for lam in lam_grid], dtype=float)
    MI_corr_raw = np.array([solve_point(lam, 0.0, 0.0, "light", CORR)["IAB"] for lam in lam_grid], dtype=float)

    MI_fact_plot = clamp_mi_for_plot(MI_fact_raw, P.mi_zero_tol)
    MI_corr_plot = clamp_mi_for_plot(MI_corr_raw, P.mi_zero_tol)

    MI_fact_plot = smooth_mi_for_plot(MI_fact_plot)
    MI_corr_plot = smooth_mi_for_plot(MI_corr_plot)

    lam_plot, MI_fact_plot = interp_fine(lam_grid, MI_fact_plot, P.mi_interp_factor)
    _,        MI_corr_plot = interp_fine(lam_grid, MI_corr_plot, P.mi_interp_factor)

    save_overlay_pdf(os.path.join(outdir, "Mutual_Information_vs_Lambda_overlay.pdf"),
                     lam_plot, MI_fact_plot, MI_corr_plot,
                     r"$\lambda=N_f/N_c$", r"$I(A,B)$",
                     r"$I(A,B)$ vs $\lambda$ at $T=0,\ \mu=0$")

    save_pdf(os.path.join(outdir, "Mutual_Information_vs_Lambda_factorized.pdf"),
             lam_plot, MI_fact_plot, r"$\lambda$", r"$I(A,B)$",
             r"$I(A,B)$ vs $\lambda$ (factorized spin, smoothed plot)")

    save_pdf(os.path.join(outdir, "Mutual_Information_vs_Lambda_correlated.pdf"),
             lam_plot, MI_corr_plot, r"$\lambda$", r"$I(A,B)$",
             r"$I(A,B)$ vs $\lambda$ (correlated spin, smoothed plot)")

    write_csv(os.path.join(outdir, "Mutual_Information_vs_Lambda.csv"),
              ["lambda", "IAB_factorized_raw", "IAB_correlated_raw"],
              list(zip(lam_grid, MI_fact_raw.tolist(), MI_corr_raw.tolist())))

    print(f"\nDone. Outputs written to: {os.path.abspath(outdir)}")
    if not SCIPY_EIG_OK:
        print("SciPy eigh_tridiagonal not found -> dense eigensolver used. Install scipy for speed.")
    if P.mi_use_savgol_if_available and not SCIPY_SAVGOL_OK:
        print("SciPy savgol_filter not found -> used moving-average fallback for MI plotting.")


if __name__ == "__main__":
    main()
