#!/usr/bin/env python3
"""
Reproduces the simulation figures of

  Hua & Maksud, "Secret Key Generation from MIMO Channel With or Without Reciprocity," Proc. IEEE CISS 2023, pp. 1-6.

Alice and Bob probe a MIMO channel (generalized channel probing);
Bob then superimposes a random matrix U = [U0, U1, U2] onto his transmissions (generalized pre-processing) and Alice estimates it.
The driver sweeps the SNR and, over many independent realizations, records the element-wise squared error of Alice's estimate of U, before and after the gradient (LS) refinement, for both the reciprocal and the non-reciprocal channel.

  recip     -> fig_U0_errors.jpg          errors in U0  (paper Fig. 2)
               fig_U1_errors.jpg          errors in U1  (paper Fig. 3)
               fig_U2_errors.jpg          errors in U2  (paper Fig. 4)
               fig_accept_pct.jpg         % accepted by lambda<1.5 (paper Fig. 5)
               fig_U1_errors_thresholded.jpg   U1 after thresholding (paper Fig. 6)
  nonrecip  -> fig_Utau_errors.jpg        errors in U_tau (paper Fig. 7)

The estimation core (bisection solver, closed-form H/U1/U2) is the lib/find_sol_grad.py;
the driver adds the measurement noise, the LS refinement (paper eqs. 20-22, 30-31), the non-reciprocal U_tau estimator (paper eq. 35) and the plotting.
All randomness is per-task seeded so results do not depend on the worker count.

    python reproduce_paper.py                 # paper fidelity (default)
    python reproduce_paper.py --preset quick  # fewer realizations, ~1 min
    python reproduce_paper.py --preset smoke  # tiny end-to-end check
    python reproduce_paper.py --only recip --workers 8
"""

import os

for _v in (
    "OPENBLAS_NUM_THREADS",
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
):
    os.environ.setdefault(_v, "1")

import argparse
import logging
import time
import warnings
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import matplotlib

matplotlib.use("Agg")
logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)
warnings.filterwarnings("ignore", message="FigureCanvasAgg is non-interactive")

import matplotlib.pyplot as plt
import seaborn as sns
from tqdm import tqdm

from lib import find_sol_grad as fg

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS_DIR = os.path.join(HERE, "results")
os.makedirs(RESULTS_DIR, exist_ok=True)

# antenna / probing dimensions
N_A, N_B, M_A, M_B = 8, 2, 128, 4
SNR_DB = np.linspace(20.0, 40.0, 7)  # 20 .. 40 dB, 7 points
N_U = N_B * (M_A + M_B - N_B)  # entries of U
LAM_THRESH = 1.5  # acceptance threshold on ||U||^2/n_U

BASE_SEED = 20230501
OFF = {"recip": 0, "nonrecip": 5_000_000}

# split-violin colours: before = light, after = dark (paper Figs. 2-4)
C_BEFORE, C_AFTER = "#a9cce3", "#1f6aa5"
PLOT_MAX = 12000  # subsample per group for the KDE


def herm(A):
    return A.conj().T


# ----------------------------------------------------------------------------
# reciprocal channel (|rho| = 1): estimate U0, U1, U2
# ----------------------------------------------------------------------------
def data_recip(P, n_A=N_A, n_B=N_B, m_A=M_A, m_B=M_B):
    """Unit-variance signals, noise variance 1/P (paper Sec. V normalization).
    Reuses the lib data model and adds W_A, W_B."""
    Alice, We = fg.NCget_com_data(n_A, n_B, m_A, m_B, 1.0)
    X_A, X_B_prime, Y_A, Y_B_prime = Alice
    W_A = fg.NCgen_H(n_A, m_B, 1.0 / P)
    W_B = fg.NCgen_H(n_B, m_A, 1.0 / P)
    Alice = [X_A, X_B_prime, Y_A + W_A, Y_B_prime + W_B]
    return Alice, [We[5], We[6], We[7]]  # Alice's view, [U0, U1, U2]


def estimate_before(Alice, n_B, n_init):
    """Initial estimate: bisection solutions of eq.(26) (up to a few per random
    init), closed-form U1,U2,H per solution, pick the smallest ||U||_F^2."""
    X_A, X_B_prime, Y_A, Y_B_prime = Alice
    X_A_a = X_A[:, :n_B]
    X_Bp_a = X_B_prime[:, :n_B]
    Y_A_a = Y_A[:, :n_B]
    Y_Bp_a = Y_B_prime[:, :n_B]
    Z = Y_A_a.T @ X_A_a
    Y = X_Bp_a - Y_Bp_a
    cands = []
    for _ in range(n_init):
        T1 = X_Bp_a - fg.NCgen_H(n_B, n_B, 1.0)
        for bs in (fg.NCbsect_T1_linear, fg.NCbsect_T1_nonlinear):
            _, T2 = bs(T1.copy(), Y, Z)
            cands.append(Y_Bp_a - T2)
    best, best_norm = None, np.inf
    for U0 in fg.NCget_unik(cands):
        pt = fg.NCget_HU(Alice, U0)  # [H, U0, U1, U2]
        nrm = fg.NCget_Fnorm(pt[1]) + fg.NCget_Fnorm(pt[2]) + fg.NCget_Fnorm(pt[3])
        if np.isfinite(nrm) and nrm < best_norm:
            best, best_norm = pt, nrm
    return best


def refine(Alice, pt, n_B, iters):
    """ML refinement (paper Sec. IV.A): gradient descent on H (eqs. 30-31) with
    the LS estimates of U0,U1,U2 given H (eqs. 20-22) recomputed each step. Step
    size set by backtracking on the cost J (eq. 29)."""
    X_A, X_Bp, Y_A, Y_Bp = Alice
    Xa_a, Xa_b = X_A[:, :n_B], X_A[:, n_B:]
    XBp_a, XBp_b = X_Bp[:, :n_B], X_Bp[:, n_B:]
    YA_a, YA_b = Y_A[:, :n_B], Y_A[:, n_B:]
    YBp_a, YBp_b = Y_Bp[:, :n_B], Y_Bp[:, n_B:]
    I = np.identity(n_B)

    def ls_U(H):
        HhH = herm(H) @ H
        U0 = np.linalg.inv(HhH + I) @ (
            -herm(H) @ (YA_a - H @ XBp_a) + (YBp_a - H.T @ Xa_a)
        )
        U1 = YBp_b - H.T @ Xa_b
        U2 = XBp_b - np.linalg.inv(HhH) @ herm(H) @ YA_b
        return U0, U1, U2

    def dJ_H(H, U0, U1, U2):
        U02, U01 = np.hstack((U0, U2)), np.hstack((U0, U1))
        t1 = (Y_A - H @ (X_Bp - U02)) @ herm(X_Bp - U02)
        t2 = ((Y_Bp - H.T @ X_A - U01) @ herm(X_A)).T
        return -2 * t1 - 2 * t2

    def cost(H, U0, U1, U2):
        U02, U01 = np.hstack((U0, U2)), np.hstack((U0, U1))
        return fg.NCget_Fnorm(Y_A - H @ (X_Bp - U02)) + fg.NCget_Fnorm(
            Y_Bp - H.T @ X_A - U01
        )

    H = pt[0]
    U0, U1, U2 = ls_U(H)
    cur = cost(H, U0, U1, U2)
    s = 1e-3
    for _ in range(iters):
        g = dJ_H(H, U0, U1, U2)
        ss, moved = s, False
        for _bt in range(40):
            Hn = H - ss * g
            U0n, U1n, U2n = ls_U(Hn)
            jn = cost(Hn, U0n, U1n, U2n)
            if jn < cur:
                H, U0, U1, U2, cur, s, moved = Hn, U0n, U1n, U2n, jn, ss * 1.3, True
                break
            ss *= 0.5
        if not moved:
            break
    return [H, U0, U1, U2]


def _sqerr(hat, true):
    return (np.abs(hat - true) ** 2).ravel()


def w_recip(task):
    """One reciprocal realization -> squared errors of U0,U1,U2 (before/after)
    and the detection statistic lambda = ||U_hat||^2 / n_U."""
    P, n_init, iters, seed = task
    np.random.seed(seed)
    Alice, U = data_recip(P)
    pb = estimate_before(Alice, N_B, n_init)
    if pb is None:
        return None
    pa = refine(Alice, pb, N_B, iters)
    lam = (fg.NCget_Fnorm(pb[1]) + fg.NCget_Fnorm(pb[2]) + fg.NCget_Fnorm(pb[3])) / N_U
    return (
        _sqerr(pb[1], U[0]),
        _sqerr(pa[1], U[0]),
        _sqerr(pb[2], U[1]),
        _sqerr(pa[2], U[1]),
        _sqerr(pb[3], U[2]),
        _sqerr(pa[3], U[2]),
        float(lam),
    )


# ----------------------------------------------------------------------------
# non-reciprocal channel (|rho| < 1): estimate U_tau  (paper eq. 35)
# ----------------------------------------------------------------------------
def data_nonrecip(P, n_A=N_A, n_B=N_B, m_A=M_A, m_B=M_B):
    H_BA = fg.NCgen_H(n_B, n_A, 1.0)  # independent of H_AB
    X_A = fg.NCgen_H(n_A, m_A, 1.0)
    W_B = fg.NCgen_H(n_B, m_A, 1.0 / P)
    U_0 = fg.NCgen_H(n_B, n_B, 1.0)
    U_1 = fg.NCgen_H(n_B, m_A - n_B, 1.0)
    Y_B_prime = H_BA @ X_A + W_B + np.hstack((U_0, U_1))
    U_gamma = np.hstack((U_0, U_1))[:, :n_A]  # public part
    U_tau = U_1[:, n_A - n_B :]  # last m_A-n_A columns of U1
    return X_A, Y_B_prime, U_gamma, U_tau


def est_U_tau(X_A, Y_B_prime, U_gamma, n_A):
    """LS estimate of [H_BA, U_tau] from the B->A transmissions (paper eq. 35)."""
    m_A = X_A.shape[1]
    Xg, Xt = X_A[:, :n_A], X_A[:, n_A:]
    Yg, Yt = Y_B_prime[:, :n_A], Y_B_prime[:, n_A:]
    T1 = (Yg - U_gamma) @ herm(Xg) + Yt @ herm(Xt)
    M = np.vstack(
        (
            np.hstack((X_A @ herm(X_A), Xt)),
            np.hstack((herm(Xt), np.identity(m_A - n_A))),
        )
    )
    sol = np.hstack((T1, Yt)) @ np.linalg.inv(M)
    return sol[:, n_A:]


def w_nonrecip(task):
    P, seed = task
    np.random.seed(seed)
    X_A, Y_B_prime, U_gamma, U_tau = data_nonrecip(P)
    return _sqerr(est_U_tau(X_A, Y_B_prime, U_gamma, N_A), U_tau)


# ----------------------------------------------------------------------------
# parallel map with a plain tqdm bar
# ----------------------------------------------------------------------------
def prun(worker, tasks, workers, desc):
    out = []
    if workers and workers > 1 and len(tasks) > 1:
        with ProcessPoolExecutor(max_workers=min(workers, len(tasks))) as ex:
            for r in tqdm(
                ex.map(worker, tasks), total=len(tasks), desc=desc, leave=False
            ):
                out.append(r)
    else:
        for t in tqdm(tasks, desc=desc, leave=False):
            out.append(worker(t))
    return out


# ----------------------------------------------------------------------------
# plotting
# ----------------------------------------------------------------------------
def _snr_labels():
    return [f"{d:.2f}" for d in SNR_DB]


def _sub(a, rng):
    a = np.asarray(a)
    if a.size > PLOT_MAX:
        a = rng.choice(a, PLOT_MAX, replace=False)
    return a


def plot_split_violin(before, after, mse_before, mse_after, ylabel, title, fname):
    """before/after: list (per SNR) of pooled squared-error arrays."""
    rng = np.random.default_rng(0)
    labels = _snr_labels()
    vals, snr, stage = [], [], []
    for i, lab in enumerate(labels):
        for arr, name in (
            (before[i], "Before LS refinement"),
            (after[i], "After LS refinement"),
        ):
            v = np.log10(_sub(arr, rng))
            vals.append(v)
            snr.append(np.full(v.size, lab))
            stage.append(np.full(v.size, name))
    data = dict(
        v=np.concatenate(vals), snr=np.concatenate(snr), stage=np.concatenate(stage)
    )

    plt.figure(figsize=(7, 4.3))
    ax = sns.violinplot(
        x=data["snr"],
        y=data["v"],
        hue=data["stage"],
        hue_order=["Before LS refinement", "After LS refinement"],
        split=True,
        density_norm="width",
        cut=0,
        inner="quartile",
        palette={"Before LS refinement": C_BEFORE, "After LS refinement": C_AFTER},
        linewidth=0.8,
    )
    x = np.arange(len(labels))
    ax.plot(
        x - 0.18,
        np.log10(mse_before),
        "1",
        color="red",
        markersize=11,
        markeredgewidth=1.6,
        linestyle="none",
        label="MSE before LS refinement",
    )
    ax.plot(
        x + 0.18,
        np.log10(mse_after),
        "2",
        color="magenta",
        markersize=11,
        markeredgewidth=1.6,
        linestyle="none",
        label="MSE after LS refinement",
    )
    ax.set_xlabel("SNR (dB)", fontsize=12)
    ax.set_ylabel(ylabel, fontsize=13)
    ax.set_ylim(-6, 1)
    ax.set_title(title, fontsize=11)
    ax.grid(True, axis="y", alpha=0.4)
    ax.legend(loc="lower left", fontsize=8, framealpha=0.9)
    _save(fname)


def plot_single_violin(errs, mse, ylabel, title, fname):
    rng = np.random.default_rng(0)
    labels = _snr_labels()
    vals, snr = [], []
    for i, lab in enumerate(labels):
        v = np.log10(_sub(errs[i], rng))
        vals.append(v)
        snr.append(np.full(v.size, lab))
    plt.figure(figsize=(7, 4.3))
    ax = sns.violinplot(
        x=np.concatenate(snr),
        y=np.concatenate(vals),
        density_norm="width",
        cut=0,
        inner="quartile",
        color=C_BEFORE,
        linewidth=0.8,
    )
    ax.plot(
        np.arange(len(labels)),
        np.log10(mse),
        "x",
        color="red",
        markersize=8,
        markeredgewidth=1.8,
        linestyle="none",
        label="MSE",
    )
    ax.set_xlabel("SNR (dB)", fontsize=12)
    ax.set_ylabel(ylabel, fontsize=13)
    ax.set_ylim(-6, 1)
    ax.set_title(title, fontsize=11)
    ax.grid(True, axis="y", alpha=0.4)
    ax.legend(loc="lower left", fontsize=9)
    _save(fname)


def plot_accept(pct, fname):
    plt.figure(figsize=(6, 4))
    plt.plot(SNR_DB, pct, "-o", color="red", linewidth=1.4, markersize=5)
    plt.xlabel("SNR (dB)", fontsize=12)
    plt.ylabel(r"% of detection under 1.5 threshold", fontsize=11)
    plt.ylim(0, 100)
    plt.grid(True, alpha=0.4)
    _save(fname)


def _save(fname):
    path = os.path.join(RESULTS_DIR, fname)
    plt.savefig(path, dpi=300, bbox_inches="tight", pad_inches=0.03)
    plt.close()
    print(f"  wrote {os.path.relpath(path, HERE)}", flush=True)


def _mse(arrs):
    return np.array([a.mean() for a in arrs])


# ----------------------------------------------------------------------------
# phases
# ----------------------------------------------------------------------------
def phase_recip(cfg, workers):
    R, n_init, iters = cfg["R"], cfg["n_init"], cfg["iters"]
    # pooled squared errors per SNR
    u0b, u0a, u1b, u1a, u2b, u2a = ([[] for _ in SNR_DB] for _ in range(6))
    u1b_th, u1a_th = [[] for _ in SNR_DB], [[] for _ in SNR_DB]
    accept = np.zeros(len(SNR_DB))
    for si, snr in enumerate(SNR_DB):
        P = 10 ** (snr / 10)
        tasks = [
            (P, n_init, iters, BASE_SEED + OFF["recip"] + si * 100_000 + ri)
            for ri in range(R)
        ]
        res = [
            r
            for r in prun(w_recip, tasks, workers, f"recip {snr:.1f}dB")
            if r is not None
        ]
        lam = np.array([r[6] for r in res])
        keep = lam < LAM_THRESH
        accept[si] = 100.0 * np.mean(keep) if len(res) else 0.0
        u0b[si] = np.concatenate([r[0] for r in res])
        u0a[si] = np.concatenate([r[1] for r in res])
        u1b[si] = np.concatenate([r[2] for r in res])
        u1a[si] = np.concatenate([r[3] for r in res])
        u2b[si] = np.concatenate([r[4] for r in res])
        u2a[si] = np.concatenate([r[5] for r in res])
        kres = [r for r, k in zip(res, keep) if k] or res
        u1b_th[si] = np.concatenate([r[2] for r in kres])
        u1a_th[si] = np.concatenate([r[3] for r in kres])

    np.save(os.path.join(RESULTS_DIR, "accept_pct.npy"), accept)
    np.save(os.path.join(RESULTS_DIR, "snr_db.npy"), SNR_DB)
    plot_split_violin(
        u0b,
        u0a,
        _mse(u0b),
        _mse(u0a),
        r"$\log_{10}(|\hat{u}_0-u_0|^2)$",
        r"Squared estimation errors in the elements of $U_0$",
        "fig_U0_errors.jpg",
    )
    plot_split_violin(
        u1b,
        u1a,
        _mse(u1b),
        _mse(u1a),
        r"$\log_{10}(|\hat{u}_1-u_1|^2)$",
        r"Squared estimation errors in the elements of $U_1$",
        "fig_U1_errors.jpg",
    )
    plot_split_violin(
        u2b,
        u2a,
        _mse(u2b),
        _mse(u2a),
        r"$\log_{10}(|\hat{u}_2-u_2|^2)$",
        r"Squared estimation errors in the elements of $U_2$",
        "fig_U2_errors.jpg",
    )
    plot_accept(accept, "fig_accept_pct.jpg")
    plot_split_violin(
        u1b_th,
        u1a_th,
        _mse(u1b_th),
        _mse(u1a_th),
        r"$\log_{10}(|\hat{u}_1-u_1|^2)$",
        r"Errors in the elements of $U_1$ with thresholding",
        "fig_U1_errors_thresholded.jpg",
    )


def phase_nonrecip(cfg, workers):
    R = cfg["R"]
    errs = [[] for _ in SNR_DB]
    for si, snr in enumerate(SNR_DB):
        P = 10 ** (snr / 10)
        tasks = [
            (P, BASE_SEED + OFF["nonrecip"] + si * 100_000 + ri) for ri in range(R)
        ]
        res = prun(w_nonrecip, tasks, workers, f"nonrecip {snr:.1f}dB")
        errs[si] = np.concatenate(res)
    plot_single_violin(
        errs,
        _mse(errs),
        r"$\log_{10}(|\hat{u}_\tau-u_\tau|^2)$",
        r"Squared estimation errors in the elements of $U_\tau$",
        "fig_Utau_errors.jpg",
    )


# ----------------------------------------------------------------------------
def build_config(preset):
    if preset == "full":
        return dict(R=10000, n_init=5, iters=200, preset=preset)
    if preset == "quick":
        return dict(R=120, n_init=5, iters=150, preset=preset)
    if preset == "smoke":
        return dict(R=12, n_init=3, iters=40, preset=preset)
    raise ValueError(preset)


ALL_PHASES = ["recip", "nonrecip"]


def main():
    ap = argparse.ArgumentParser(
        description="Reproduce the CISS'23 GCPP simulation figures."
    )
    ap.add_argument("--preset", choices=["full", "quick", "smoke"], default="full")
    ap.add_argument(
        "--only",
        nargs="+",
        default=["all"],
        help="subset of: " + ", ".join(ALL_PHASES) + ", or 'all'",
    )
    ap.add_argument("--workers", type=int, default=os.cpu_count())
    ap.add_argument(
        "--R",
        type=int,
        default=None,
        help="override the preset's realizations per SNR point",
    )
    args = ap.parse_args()

    cfg = build_config(args.preset)
    if args.R is not None:
        cfg["R"] = args.R
    want = set(ALL_PHASES if "all" in args.only else args.only)
    print(
        f"preset={cfg['preset']}  R={cfg['R']}  workers={args.workers}  "
        f"n_A={N_A} n_B={N_B} m_A={M_A} m_B={M_B}  SNR={SNR_DB[0]:.0f}..{SNR_DB[-1]:.0f} dB",
        flush=True,
    )

    t0 = time.time()
    if "recip" in want:
        print("[recip] estimating U0, U1, U2 over the SNR sweep", flush=True)
        phase_recip(cfg, args.workers)
    if "nonrecip" in want:
        print("[nonrecip] estimating U_tau over the SNR sweep", flush=True)
        phase_nonrecip(cfg, args.workers)
    print(
        f"done in {time.time() - t0:.0f}s  ->  {os.path.relpath(RESULTS_DIR, HERE)}/",
        flush=True,
    )


if __name__ == "__main__":
    main()
