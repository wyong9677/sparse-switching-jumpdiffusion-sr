#!/usr/bin/env python3
from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from clean_phase_solver import Phase2DSolver, load_json, ensure_dir, downsample


def active_mask(phase: np.ndarray) -> np.ndarray:
    return phase == 2


def critical_mask(phase: np.ndarray) -> np.ndarray:
    return phase == 1


def interface_length_est(active: np.ndarray, h: float) -> float:
    horiz = np.logical_xor(active[:, 1:], active[:, :-1]).sum()
    vert = np.logical_xor(active[1:, :], active[:-1, :]).sum()
    return float((horiz + vert) * h)


def boundary_points_from_active(active: np.ndarray, x: np.ndarray) -> np.ndarray:
    pts = []
    n1, n2 = active.shape
    for i in range(n1):
        for j in range(n2):
            if not active[i, j]:
                continue
            is_boundary = False
            for di, dj in [(-1,0),(1,0),(0,-1),(0,1)]:
                ni, nj = i + di, j + dj
                if ni < 0 or ni >= n1 or nj < 0 or nj >= n2 or (not active[ni, nj]):
                    is_boundary = True
                    break
            if is_boundary:
                pts.append((x[i], x[j]))
    if len(pts) == 0:
        return np.zeros((0, 2), dtype=float)
    return np.asarray(pts, dtype=float)


def sym_hausdorff(A: np.ndarray, B: np.ndarray) -> float:
    if len(A) == 0 and len(B) == 0:
        return 0.0
    if len(A) == 0 or len(B) == 0:
        return np.nan
    dAB = np.sqrt(((A[:, None, :] - B[None, :, :]) ** 2).sum(axis=2))
    hAB = dAB.min(axis=1).max()
    hBA = dAB.min(axis=0).max()
    return float(max(hAB, hBA))


def jaccard(mask1: np.ndarray, mask2: np.ndarray) -> float:
    inter = np.logical_and(mask1, mask2).sum()
    union = np.logical_or(mask1, mask2).sum()
    if union == 0:
        return 1.0
    return float(inter / union)


def boundary_band_mask(n: int, k: int) -> np.ndarray:
    out = np.zeros((n, n), dtype=bool)
    out[:k, :] = True
    out[-k:, :] = True
    out[:, :k] = True
    out[:, -k:] = True
    return out


def boundary_band_active_fraction(active: np.ndarray, k: int) -> float:
    band = boundary_band_mask(active.shape[0], k)
    denom = max(int(band.sum()), 1)
    return float(np.logical_and(active, band).sum() / denom)


def grad_stats_on_critical(gap: np.ndarray, phase: np.ndarray, h: float) -> tuple[float, float]:
    crit = critical_mask(phase)
    if crit.sum() == 0:
        return np.nan, np.nan
    gx, gy = np.gradient(gap, h, h)
    gm = np.sqrt(gx**2 + gy**2)
    vals = gm[crit]
    return float(np.nanmin(vals)), float(np.nanmean(vals))


def effective_critical_band_width(phase: np.ndarray, xmax: float, h: float) -> float:
    crit = critical_mask(phase)
    active = active_mask(phase)
    area = float(crit.mean() * (2.0 * xmax) ** 2)
    L = interface_length_est(active, h)
    if L <= 1e-12:
        return np.nan
    return float(area / L)


def phase_metrics_plus(solver: Phase2DSolver, gap: np.ndarray, phase: np.ndarray, band_cells: int) -> dict:
    base = solver.phase_metrics(phase)
    active = active_mask(phase)
    crit = critical_mask(phase)
    L = interface_length_est(active, solver.h)
    grad_min, grad_mean = grad_stats_on_critical(gap, phase, solver.h)
    return {
        **base,
        "interface_length_est": float(L),
        "critical_band_width_eff": float(effective_critical_band_width(phase, solver.xmax, solver.h)),
        "boundary_band_active_fraction": float(boundary_band_active_fraction(active, band_cells)),
        "critical_grad_min": float(grad_min) if not np.isnan(grad_min) else np.nan,
        "critical_grad_mean": float(grad_mean) if not np.isnan(grad_mean) else np.nan
    }


def run_mesh_interface(cfg: dict, cfgv2: dict, outdir: Path):
    ensure_dir(outdir)
    band_cells = int(cfgv2["analysis"]["boundary_band_cells"])
    ref_solver = Phase2DSolver(copy.deepcopy(cfg)).clone_with(n=int(cfg["grid"]["n_ref"]))
    lam = float(cfg["experiments"]["lambda_reconstruct"])
    _, Q_ref = ref_solver.finite_horizon(lam, "dirichlet", store_q0=True)
    gaps_ref = ref_solver.gap_fields_from_Q(Q_ref)

    rows = []
    for n in cfg["experiments"]["coarse_n_list"]:
        solver = Phase2DSolver(copy.deepcopy(cfg)).clone_with(n=int(n))
        _, Q = solver.finite_horizon(lam, "dirichlet", store_q0=True)
        gaps = solver.gap_fields_from_Q(Q)
        for ch in [1, 2]:
            phase = solver.phase_from_gap(gaps[ch])
            ref_phase_small = downsample(ref_solver.phase_from_gap(gaps_ref[ch]), int(n))
            active_hd = sym_hausdorff(
                boundary_points_from_active(active_mask(phase), solver.x),
                boundary_points_from_active(active_mask(ref_phase_small), solver.x)
            )
            row = {
                "n": int(n),
                "channel": ch,
                "lambda": lam,
                "phase_agreement_vs_ref": float((phase == ref_phase_small).mean()),
                "active_jaccard_vs_ref": float(jaccard(active_mask(phase), active_mask(ref_phase_small))),
                "critical_jaccard_vs_ref": float(jaccard(critical_mask(phase), critical_mask(ref_phase_small))),
                "active_interface_hd_vs_ref": float(active_hd) if not np.isnan(active_hd) else np.nan
            }
            row.update(phase_metrics_plus(solver, gaps[ch], phase, band_cells))
            rows.append(row)
    pd.DataFrame(rows).to_csv(outdir / "mesh_interface_refinement_v2.csv", index=False)


def run_local_lambda_refine(cfg: dict, cfgv2: dict, outdir: Path):
    ensure_dir(outdir)
    band_cells = int(cfgv2["analysis"]["boundary_band_cells"])
    solver = Phase2DSolver(cfg)
    rows = []
    for lam in cfgv2["analysis"]["lambda_local_refine"]:
        _, Q = solver.finite_horizon(float(lam), "dirichlet", store_q0=True)
        gaps = solver.gap_fields_from_Q(Q)
        for ch in [1, 2]:
            phase = solver.phase_from_gap(gaps[ch])
            row = {"lambda": float(lam), "channel": ch}
            row.update(phase_metrics_plus(solver, gaps[ch], phase, band_cells))
            rows.append(row)
    df = pd.DataFrame(rows)
    df.to_csv(outdir / "local_lambda_refine.csv", index=False)

    fig, axes = plt.subplots(2, 2, figsize=(10, 7), sharex=True)
    for i, ch in enumerate([1, 2]):
        d = df[df["channel"] == ch].reset_index(drop=True)
        axes[i, 0].plot(d["lambda"], d["active_fraction"], marker="o", label="active frac")
        axes[i, 0].plot(d["lambda"], d["critical_fraction"], marker="s", label="critical frac")
        axes[i, 0].legend()
        axes[i, 0].set_ylabel(f"ch {ch}")
        axes[i, 1].plot(d["lambda"], d["component_count"], marker="o", label="components")
        axes[i, 1].plot(d["lambda"], d["critical_grad_min"], marker="s", label="crit grad min")
        axes[i, 1].legend()
    axes[1, 0].set_xlabel("lambda")
    axes[1, 1].set_xlabel("lambda")
    axes[0, 0].set_title("Local bifurcation refinement")
    axes[0, 1].set_title("Topology / transversality surrogates")
    fig.tight_layout()
    fig.savefig(outdir / "local_lambda_refine.png", dpi=220)
    plt.close(fig)


def run_param_scans(cfg: dict, cfgv2: dict, outdir: Path):
    ensure_dir(outdir)
    band_cells = int(cfgv2["analysis"]["boundary_band_cells"])
    lam = float(cfgv2["analysis"]["lambda_for_param_scans"])

    rows_jump = []
    for eta in cfgv2["analysis"]["jump_eta_scan"]:
        solver = Phase2DSolver(copy.deepcopy(cfg)).clone_with(jump_eta=float(eta))
        _, Q = solver.finite_horizon(lam, "dirichlet", store_q0=True)
        gaps = solver.gap_fields_from_Q(Q)
        for ch in [1, 2]:
            phase = solver.phase_from_gap(gaps[ch])
            row = {"lambda": lam, "jump_eta": float(eta), "channel": ch}
            row.update(phase_metrics_plus(solver, gaps[ch], phase, band_cells))
            rows_jump.append(row)
    df_jump = pd.DataFrame(rows_jump)
    df_jump.to_csv(outdir / "jump_eta_scan.csv", index=False)

    rows_beta = []
    for beta in cfgv2["analysis"]["beta_diff_scan"]:
        solver = Phase2DSolver(copy.deepcopy(cfg)).clone_with(beta_diff=float(beta))
        _, Q = solver.finite_horizon(lam, "dirichlet", store_q0=True)
        gaps = solver.gap_fields_from_Q(Q)
        for ch in [1, 2]:
            phase = solver.phase_from_gap(gaps[ch])
            row = {"lambda": lam, "beta_diff": float(beta), "channel": ch}
            row.update(phase_metrics_plus(solver, gaps[ch], phase, band_cells))
            rows_beta.append(row)
    df_beta = pd.DataFrame(rows_beta)
    df_beta.to_csv(outdir / "beta_diff_scan.csv", index=False)

    fig, axes = plt.subplots(2, 2, figsize=(10, 7), sharex='col')
    for i, ch in enumerate([1, 2]):
        d1 = df_jump[df_jump["channel"] == ch].reset_index(drop=True)
        d2 = df_beta[df_beta["channel"] == ch].reset_index(drop=True)
        axes[i, 0].plot(d1["jump_eta"], d1["active_fraction"], marker="o", label="active frac")
        axes[i, 0].plot(d1["jump_eta"], d1["component_count"], marker="s", label="components")
        axes[i, 0].legend()
        axes[i, 1].plot(d2["beta_diff"], d2["active_fraction"], marker="o", label="active frac")
        axes[i, 1].plot(d2["beta_diff"], d2["component_count"], marker="s", label="components")
        axes[i, 1].legend()
        axes[i, 0].set_ylabel(f"ch {ch}")
    axes[1, 0].set_xlabel("jump_eta")
    axes[1, 1].set_xlabel("beta_diff")
    axes[0, 0].set_title("Jump-amplitude scan")
    axes[0, 1].set_title("Diffusion-sensitivity scan")
    fig.tight_layout()
    fig.savefig(outdir / "param_scans.png", dpi=220)
    plt.close(fig)


def run_boundary_interface(cfg: dict, cfgv2: dict, outdir: Path):
    ensure_dir(outdir)
    band_cells = int(cfgv2["analysis"]["boundary_band_cells"])
    lam = float(cfgv2["analysis"]["lambda_for_boundary"])
    modes = cfg["experiments"]["boundary_modes"]

    solver0 = Phase2DSolver(cfg)
    _, Q0 = solver0.finite_horizon(lam, "dirichlet", store_q0=True)
    gaps0 = solver0.gap_fields_from_Q(Q0)
    phase_dir = {ch: solver0.phase_from_gap(gaps0[ch]) for ch in [1, 2]}

    rows = []
    fig, axes = plt.subplots(2, len(modes), figsize=(4.2 * len(modes), 7), sharex=True, sharey=True)
    if len(modes) == 1:
        axes = np.array([[axes[0]], [axes[1]]])

    for j, mode in enumerate(modes):
        solver = Phase2DSolver(cfg)
        _, Q = solver.finite_horizon(lam, mode, store_q0=True)
        gaps = solver.gap_fields_from_Q(Q)
        for ch in [1, 2]:
            phase = solver.phase_from_gap(gaps[ch])
            hd = sym_hausdorff(
                boundary_points_from_active(active_mask(phase), solver.x),
                boundary_points_from_active(active_mask(phase_dir[ch]), solver.x)
            )
            row = {
                "boundary_mode": mode,
                "channel": ch,
                "lambda": lam,
                "active_jaccard_vs_dirichlet": float(jaccard(active_mask(phase), active_mask(phase_dir[ch]))),
                "critical_jaccard_vs_dirichlet": float(jaccard(critical_mask(phase), critical_mask(phase_dir[ch]))),
                "active_interface_hd_vs_dirichlet": float(hd) if not np.isnan(hd) else np.nan
            }
            row.update(phase_metrics_plus(solver, gaps[ch], phase, band_cells))
            rows.append(row)

            ax = axes[ch - 1, j]
            cmap = matplotlib.colors.ListedColormap(["#d9d9d9", "#ffcc00", "#1f78b4"])
            ax.imshow(
                phase.T, origin="lower",
                extent=[-solver.xmax, solver.xmax, -solver.xmax, solver.xmax],
                cmap=cmap, vmin=0, vmax=2, interpolation="nearest", aspect="equal"
            )
            ax.set_title(f"{mode} | ch {ch}")
            ax.set_xlabel("x1")
            ax.set_ylabel("x2")

    fig.tight_layout()
    fig.savefig(outdir / "boundary_phase_compare_v2.png", dpi=220)
    plt.close(fig)

    pd.DataFrame(rows).to_csv(outdir / "boundary_interface_compare_v2.csv", index=False)


def run_tau_robustness(cfg: dict, cfgv2: dict, outdir: Path):
    ensure_dir(outdir)
    lam = float(cfgv2["analysis"]["lambda_for_tau_robustness"])
    tau0 = float(cfg["phase"]["tau"])
    solver_base = Phase2DSolver(cfg)
    _, Q_base = solver_base.finite_horizon(lam, "dirichlet", store_q0=True)
    gaps_base = solver_base.gap_fields_from_Q(Q_base)

    rows = []
    base_phase = {}
    for ch in [1, 2]:
        base_phase[ch] = solver_base.phase_from_gap(gaps_base[ch])

    for tau in cfgv2["analysis"]["tau_grid"]:
        cfg_tau = copy.deepcopy(cfg)
        cfg_tau["phase"]["tau"] = float(tau)
        solver = Phase2DSolver(cfg_tau)
        _, Q = solver.finite_horizon(lam, "dirichlet", store_q0=True)
        gaps = solver.gap_fields_from_Q(Q)
        for ch in [1, 2]:
            phase = solver.phase_from_gap(gaps[ch])
            row = {
                "tau": float(tau),
                "channel": ch,
                "baseline_tau": tau0,
                "active_jaccard_vs_baseline": float(jaccard(active_mask(phase), active_mask(base_phase[ch]))),
                "critical_jaccard_vs_baseline": float(jaccard(critical_mask(phase), critical_mask(base_phase[ch])))
            }
            row.update(phase_metrics_plus(solver, gaps[ch], phase, int(cfgv2["analysis"]["boundary_band_cells"])))
            rows.append(row)
    pd.DataFrame(rows).to_csv(outdir / "tau_robustness.csv", index=False)


def run_horizon_to_ergodic(cfg: dict, cfgv2: dict, outdir: Path):
    ensure_dir(outdir)
    band_cells = int(cfgv2["analysis"]["boundary_band_cells"])
    rows = []

    for lam in cfgv2["analysis"]["lambda_horizon_to_ergodic"]:
        solver_erg = Phase2DSolver(cfg)
        _, H, Qerg, _ = solver_erg.ergodic_rvi(float(lam), cfg["ergodic"]["boundary_mode"])
        gaps_erg = solver_erg.gap_fields_from_Q(Qerg)
        phase_erg = {ch: solver_erg.phase_from_gap(gaps_erg[ch]) for ch in [1, 2]}

        for Tsteps in cfgv2["analysis"]["T_steps_grid"]:
            cfgT = copy.deepcopy(cfg)
            cfgT["grid"]["T_steps"] = int(Tsteps)
            solver_T = Phase2DSolver(cfgT)
            _, QT = solver_T.finite_horizon(float(lam), cfg["ergodic"]["boundary_mode"], store_q0=True)
            gaps_T = solver_T.gap_fields_from_Q(QT)

            for ch in [1, 2]:
                phase_T = solver_T.phase_from_gap(gaps_T[ch])
                hd = sym_hausdorff(
                    boundary_points_from_active(active_mask(phase_T), solver_T.x),
                    boundary_points_from_active(active_mask(phase_erg[ch]), solver_T.x)
                )
                row = {
                    "lambda": float(lam),
                    "T_steps": int(Tsteps),
                    "channel": ch,
                    "active_jaccard_vs_ergodic": float(jaccard(active_mask(phase_T), active_mask(phase_erg[ch]))),
                    "critical_jaccard_vs_ergodic": float(jaccard(critical_mask(phase_T), critical_mask(phase_erg[ch]))),
                    "active_interface_hd_vs_ergodic": float(hd) if not np.isnan(hd) else np.nan
                }
                row.update(phase_metrics_plus(solver_T, gaps_T[ch], phase_T, band_cells))
                rows.append(row)

    df = pd.DataFrame(rows)
    df.to_csv(outdir / "horizon_to_ergodic.csv", index=False)

    fig, axes = plt.subplots(2, 2, figsize=(10, 7), sharex=True)
    lambdas = cfgv2["analysis"]["lambda_horizon_to_ergodic"][:2]
    for j, lam in enumerate(lambdas):
        d = df[(df["lambda"] == lam) & (df["channel"] == 1)].reset_index(drop=True)
        axes[0, j].plot(d["T_steps"], d["active_jaccard_vs_ergodic"], marker="o", label="active Jaccard")
        axes[0, j].plot(d["T_steps"], d["critical_jaccard_vs_ergodic"], marker="s", label="critical Jaccard")
        axes[0, j].legend()
        axes[0, j].set_title(f"lambda={lam:.2f} | channel 1")
        axes[1, j].plot(d["T_steps"], d["active_interface_hd_vs_ergodic"], marker="o", label="interface HD")
        axes[1, j].legend()
        axes[1, j].set_xlabel("T_steps")
    axes[0, 0].set_ylabel("Jaccard")
    axes[1, 0].set_ylabel("HD")
    fig.tight_layout()
    fig.savefig(outdir / "horizon_to_ergodic.png", dpi=220)
    plt.close(fig)


def write_summary(cfg: dict, cfgv2: dict, outdir: Path):
    ensure_dir(outdir)
    lines = ["# Phase-solver v2 summary", ""]

    path = outdir / "local_lambda_refine" / "local_lambda_refine.csv"
    if path.exists():
        df = pd.read_csv(path)
        for ch in [1, 2]:
            d = df[df["channel"] == ch].sort_values("lambda")
            cc = d["component_count"].to_numpy()
            if len(cc) > 1 and np.any(cc[1:] != cc[:-1]):
                idx = np.where(cc[1:] != cc[:-1])[0][0] + 1
                lam = d.iloc[idx]["lambda"]
                lines.append(f"- Channel {ch}: local lambda refinement detects a topology change near lambda={lam:.3f}.")
            else:
                lines.append(f"- Channel {ch}: no topology change detected on the local lambda refinement grid.")

    path = outdir / "boundary_interface" / "boundary_interface_compare_v2.csv"
    if path.exists():
        df = pd.read_csv(path)
        for ch in [1, 2]:
            d = df[df["channel"] == ch]
            top = d.sort_values("boundary_band_active_fraction", ascending=False).iloc[0]
            lines.append(f"- Channel {ch}: strongest boundary-attached activity occurs under {top['boundary_mode']} closure.")

    path = outdir / "horizon_to_ergodic" / "horizon_to_ergodic.csv"
    if path.exists():
        df = pd.read_csv(path)
        for ch in [1, 2]:
            d = df[df["channel"] == ch].sort_values(["lambda", "T_steps"])
            tail = d.groupby("lambda", as_index=False).tail(1)
            mean_j = tail["active_jaccard_vs_ergodic"].mean()
            lines.append(f"- Channel {ch}: largest-horizon active-phase agreement with ergodic phase averages {mean_j:.3f}.")

    (outdir / "summary.md").write_text("\n".join(lines), encoding="utf-8")


def run_all(cfg: dict, cfgv2: dict, outdir: Path):
    ensure_dir(outdir)
    run_mesh_interface(cfg, cfgv2, outdir / "mesh_interface")
    run_local_lambda_refine(cfg, cfgv2, outdir / "local_lambda_refine")
    run_param_scans(cfg, cfgv2, outdir / "param_scans")
    run_boundary_interface(cfg, cfgv2, outdir / "boundary_interface")
    run_tau_robustness(cfg, cfgv2, outdir / "tau_robustness")
    run_horizon_to_ergodic(cfg, cfgv2, outdir / "horizon_to_ergodic")
    write_summary(cfg, cfgv2, outdir)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("command", choices=["mesh", "lambda_refine", "param_scans", "boundary", "tau", "horizon", "all"])
    ap.add_argument("--config", required=True)
    ap.add_argument("--outdir", required=True)
    args = ap.parse_args()

    cfgv2 = load_json(args.config)
    cfg = load_json(cfgv2["base_config"])
    outdir = Path(args.outdir)
    ensure_dir(outdir)

    if args.command == "mesh":
        run_mesh_interface(cfg, cfgv2, outdir)
    elif args.command == "lambda_refine":
        run_local_lambda_refine(cfg, cfgv2, outdir)
    elif args.command == "param_scans":
        run_param_scans(cfg, cfgv2, outdir)
    elif args.command == "boundary":
        run_boundary_interface(cfg, cfgv2, outdir)
    elif args.command == "tau":
        run_tau_robustness(cfg, cfgv2, outdir)
    elif args.command == "horizon":
        run_horizon_to_ergodic(cfg, cfgv2, outdir)
    elif args.command == "all":
        run_all(cfg, cfgv2, outdir)


if __name__ == "__main__":
    main()
