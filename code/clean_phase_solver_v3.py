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

from clean_phase_solver import Phase2DSolver, load_json, ensure_dir


def active_mask(phase: np.ndarray) -> np.ndarray:
    return phase == 2


def critical_mask(phase: np.ndarray) -> np.ndarray:
    return phase == 1


def component_count(mask: np.ndarray) -> int:
    from collections import deque
    n1, n2 = mask.shape
    seen = np.zeros_like(mask, dtype=bool)
    count = 0
    for i in range(n1):
        for j in range(n2):
            if mask[i, j] and not seen[i, j]:
                count += 1
                q = deque([(i, j)])
                seen[i, j] = True
                while q:
                    a, b = q.popleft()
                    for da, db in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
                        na, nb = a + da, b + db
                        if 0 <= na < n1 and 0 <= nb < n2 and mask[na, nb] and not seen[na, nb]:
                            seen[na, nb] = True
                            q.append((na, nb))
    return count


def interface_length_est(active: np.ndarray, h: float) -> float:
    horiz = np.logical_xor(active[:, 1:], active[:, :-1]).sum()
    vert = np.logical_xor(active[1:, :], active[:-1, :]).sum()
    return float((horiz + vert) * h)


def boundary_points(active: np.ndarray, x: np.ndarray) -> np.ndarray:
    pts = []
    n1, n2 = active.shape
    for i in range(n1):
        for j in range(n2):
            if not active[i, j]:
                continue
            is_bd = False
            for di, dj in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
                ni, nj = i + di, j + dj
                if ni < 0 or ni >= n1 or nj < 0 or nj >= n2 or (not active[ni, nj]):
                    is_bd = True
                    break
            if is_bd:
                pts.append((x[i], x[j]))
    if len(pts) == 0:
        return np.zeros((0, 2), dtype=float)
    return np.asarray(pts, dtype=float)


def sym_hausdorff(A: np.ndarray, B: np.ndarray) -> float:
    if len(A) == 0 and len(B) == 0:
        return 0.0
    if len(A) == 0 or len(B) == 0:
        return np.nan
    d = np.sqrt(((A[:, None, :] - B[None, :, :]) ** 2).sum(axis=2))
    return float(max(d.min(axis=1).max(), d.min(axis=0).max()))


def jaccard(a: np.ndarray, b: np.ndarray) -> float:
    inter = np.logical_and(a, b).sum()
    union = np.logical_or(a, b).sum()
    if union == 0:
        return 1.0
    return float(inter / union)


def grad_stats(gap: np.ndarray, phase: np.ndarray, h: float) -> tuple[float, float]:
    crit = critical_mask(phase)
    if crit.sum() == 0:
        return np.nan, np.nan
    gx, gy = np.gradient(gap, h, h)
    gm = np.sqrt(gx**2 + gy**2)
    vals = gm[crit]
    return float(np.nanmin(vals)), float(np.nanmean(vals))


def boundary_band_mask(n: int, k: int = 4) -> np.ndarray:
    out = np.zeros((n, n), dtype=bool)
    out[:k, :] = True
    out[-k:, :] = True
    out[:, :k] = True
    out[:, -k:] = True
    return out


def boundary_band_active_fraction(active: np.ndarray, k: int = 4) -> float:
    band = boundary_band_mask(active.shape[0], k)
    denom = max(int(band.sum()), 1)
    return float(np.logical_and(active, band).sum() / denom)


def phase_metrics(solver: Phase2DSolver, gap: np.ndarray, phase: np.ndarray) -> dict:
    active = active_mask(phase)
    crit = critical_mask(phase)
    gmin, gmean = grad_stats(gap, phase, solver.h)
    return {
        "active_fraction": float(active.mean()),
        "critical_fraction": float(crit.mean()),
        "component_count": int(component_count(active)),
        "interface_length_est": float(interface_length_est(active, solver.h)),
        "boundary_band_active_fraction": float(boundary_band_active_fraction(active, 4)),
        "critical_grad_min": float(gmin) if not np.isnan(gmin) else np.nan,
        "critical_grad_mean": float(gmean) if not np.isnan(gmean) else np.nan
    }


def solve_phase(cfg: dict, lam: float, boundary_mode: str, *, jump_eta=None, beta_diff=None, tau=None):
    cfg2 = copy.deepcopy(cfg)
    if jump_eta is not None:
        cfg2["model"]["jump_eta"] = float(jump_eta)
    if beta_diff is not None:
        cfg2["model"]["beta_diff"] = float(beta_diff)
    if tau is not None:
        cfg2["phase"]["tau"] = float(tau)
    solver = Phase2DSolver(cfg2)
    _, Q = solver.finite_horizon(float(lam), boundary_mode, store_q0=True)
    gaps = solver.gap_fields_from_Q(Q)
    phases = {ch: solver.phase_from_gap(gaps[ch]) for ch in [1, 2]}
    return solver, gaps, phases


def eval_lambda(cfg: dict, lam: float, boundary_mode: str, channel: int) -> dict:
    solver, gaps, phases = solve_phase(cfg, lam, boundary_mode)
    phase = phases[channel]
    gap = gaps[channel]
    out = {"lambda": float(lam), "channel": int(channel)}
    out.update(phase_metrics(solver, gap, phase))
    return out


def recursive_bifurcation_refine(cfg: dict, boundary_mode: str, channel: int, lo: float, hi: float, depth: int, max_depth: int, min_interval_width: float, rows: list):
    e_lo = eval_lambda(cfg, lo, boundary_mode, channel)
    e_hi = eval_lambda(cfg, hi, boundary_mode, channel)
    rows.append(e_lo)
    rows.append(e_hi)

    cc_lo = e_lo["component_count"]
    cc_hi = e_hi["component_count"]

    if depth >= max_depth or (hi - lo) <= min_interval_width:
        return

    mid = 0.5 * (lo + hi)
    e_mid = eval_lambda(cfg, mid, boundary_mode, channel)
    rows.append(e_mid)

    if cc_lo != cc_hi or cc_lo != e_mid["component_count"] or cc_hi != e_mid["component_count"]:
        recursive_bifurcation_refine(cfg, boundary_mode, channel, lo, mid, depth + 1, max_depth, min_interval_width, rows)
        recursive_bifurcation_refine(cfg, boundary_mode, channel, mid, hi, depth + 1, max_depth, min_interval_width, rows)
    else:
        crit_vals = [e_lo["critical_grad_min"], e_mid["critical_grad_min"], e_hi["critical_grad_min"]]
        crit_vals = [v for v in crit_vals if not pd.isna(v)]
        if len(crit_vals) >= 2 and min(crit_vals) < 0.02:
            recursive_bifurcation_refine(cfg, boundary_mode, channel, lo, mid, depth + 1, max_depth, min_interval_width, rows)
            recursive_bifurcation_refine(cfg, boundary_mode, channel, mid, hi, depth + 1, max_depth, min_interval_width, rows)


def run_bifurcation(cfg: dict, cfg3: dict, outdir: Path):
    ensure_dir(outdir)
    spec = cfg3["analysis_v3"]["bifurcation"]
    rows_all = []
    summary = []

    for ch in spec["channel_list"]:
        rows = []
        grid = [float(x) for x in spec["initial_lambda_grid"]]
        for a, b in zip(grid[:-1], grid[1:]):
            recursive_bifurcation_refine(
                cfg, spec["boundary_mode"], int(ch),
                float(a), float(b),
                0, int(spec["max_depth"]), float(spec["min_interval_width"]),
                rows
            )

        df = pd.DataFrame(rows).drop_duplicates(subset=["lambda", "channel"]).sort_values("lambda").reset_index(drop=True)
        df.to_csv(outdir / f"adaptive_bifurcation_channel_{ch}.csv", index=False)
        rows_all.append(df)

        comp = df["component_count"].to_numpy()
        lam = df["lambda"].to_numpy()
        change_idx = np.where(comp[1:] != comp[:-1])[0]
        if len(change_idx) > 0:
            i = int(change_idx[0])
            summary.append({
                "channel": ch,
                "transition_interval_left": float(lam[i]),
                "transition_interval_right": float(lam[i + 1]),
                "component_left": int(comp[i]),
                "component_right": int(comp[i + 1])
            })
        else:
            summary.append({
                "channel": ch,
                "transition_interval_left": np.nan,
                "transition_interval_right": np.nan,
                "component_left": int(comp[0]),
                "component_right": int(comp[-1])
            })

        fig, ax1 = plt.subplots(figsize=(6.5, 4.6))
        ax1.plot(df["lambda"], df["active_fraction"], marker="o", label="active fraction")
        ax1.plot(df["lambda"], df["critical_fraction"], marker="s", label="critical fraction")
        ax1.set_xlabel("lambda")
        ax1.set_ylabel("fractions")
        ax2 = ax1.twinx()
        ax2.plot(df["lambda"], df["component_count"], marker="^", linestyle="--", label="components")
        ax2.set_ylabel("component count")
        ax1.set_title(f"Adaptive lambda refinement | channel {ch}")
        lines1, labels1 = ax1.get_legend_handles_labels()
        lines2, labels2 = ax2.get_legend_handles_labels()
        ax1.legend(lines1 + lines2, labels1 + labels2, loc="best")
        fig.tight_layout()
        fig.savefig(outdir / f"adaptive_bifurcation_channel_{ch}.png", dpi=220)
        plt.close(fig)

    pd.DataFrame(summary).to_csv(outdir / "adaptive_bifurcation_summary.csv", index=False)


def atlas_matrix(df: pd.DataFrame, xcol: str, ycol: str, value_col: str):
    xs = np.sort(df[xcol].unique())
    ys = np.sort(df[ycol].unique())
    M = np.full((len(ys), len(xs)), np.nan)
    for iy, y in enumerate(ys):
        for ix, x in enumerate(xs):
            sub = df[(df[xcol] == x) & (df[ycol] == y)]
            if len(sub) > 0:
                M[iy, ix] = sub.iloc[0][value_col]
    return xs, ys, M


def plot_heatmap(path: Path, xs, ys, M, title, xlabel, ylabel):
    fig, ax = plt.subplots(figsize=(6.2, 4.8))
    im = ax.imshow(
        M, origin="lower", aspect="auto",
        extent=[xs.min(), xs.max(), ys.min(), ys.max()],
        interpolation="nearest"
    )
    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    fig.colorbar(im, ax=ax)
    fig.tight_layout()
    fig.savefig(path, dpi=220)
    plt.close(fig)


def run_atlas(cfg: dict, cfg3: dict, outdir: Path):
    ensure_dir(outdir)
    spec = cfg3["analysis_v3"]["atlas"]
    rows_jump = []
    rows_beta = []

    for lam in spec["lambda_grid"]:
        for eta in spec["jump_eta_grid"]:
            solver, gaps, phases = solve_phase(cfg, float(lam), spec["boundary_mode"], jump_eta=float(eta))
            for ch in [1, 2]:
                row = {"lambda": float(lam), "jump_eta": float(eta), "channel": ch}
                row.update(phase_metrics(solver, gaps[ch], phases[ch]))
                rows_jump.append(row)

        for beta in spec["beta_diff_grid"]:
            solver, gaps, phases = solve_phase(cfg, float(lam), spec["boundary_mode"], beta_diff=float(beta))
            for ch in [1, 2]:
                row = {"lambda": float(lam), "beta_diff": float(beta), "channel": ch}
                row.update(phase_metrics(solver, gaps[ch], phases[ch]))
                rows_beta.append(row)

    df_jump = pd.DataFrame(rows_jump)
    df_beta = pd.DataFrame(rows_beta)
    df_jump.to_csv(outdir / "phase_atlas_lambda_jump_eta.csv", index=False)
    df_beta.to_csv(outdir / "phase_atlas_lambda_beta_diff.csv", index=False)

    for ch in [1, 2]:
        dj = df_jump[df_jump["channel"] == ch]
        xs, ys, M = atlas_matrix(dj, "lambda", "jump_eta", "active_fraction")
        plot_heatmap(outdir / f"atlas_active_lambda_jump_eta_ch{ch}.png", xs, ys, M,
                     f"Active fraction atlas | channel {ch}", "lambda", "jump_eta")
        xs, ys, M = atlas_matrix(dj, "lambda", "jump_eta", "component_count")
        plot_heatmap(outdir / f"atlas_components_lambda_jump_eta_ch{ch}.png", xs, ys, M,
                     f"Component atlas | channel {ch}", "lambda", "jump_eta")

        db = df_beta[df_beta["channel"] == ch]
        xs, ys, M = atlas_matrix(db, "lambda", "beta_diff", "active_fraction")
        plot_heatmap(outdir / f"atlas_active_lambda_beta_diff_ch{ch}.png", xs, ys, M,
                     f"Active fraction atlas | channel {ch}", "lambda", "beta_diff")
        xs, ys, M = atlas_matrix(db, "lambda", "beta_diff", "component_count")
        plot_heatmap(outdir / f"atlas_components_lambda_beta_diff_ch{ch}.png", xs, ys, M,
                     f"Component atlas | channel {ch}", "lambda", "beta_diff")


def ci95(arr: np.ndarray) -> tuple[float, float]:
    m = float(np.mean(arr))
    s = float(np.std(arr, ddof=1)) if len(arr) > 1 else 0.0
    half = 1.96 * s / np.sqrt(max(len(arr), 1))
    return m - half, m + half


def run_ergodic_mc(cfg: dict, cfg3: dict, outdir: Path):
    ensure_dir(outdir)
    spec = cfg3["analysis_v3"]["ergodic_mc"]
    rows = []

    solver = Phase2DSolver(cfg)
    for lam in spec["lambda_grid"]:
        rho, H, Q, policy_idx = solver.ergodic_rvi(float(lam), spec["boundary_mode"])
        gaps = solver.gap_fields_from_Q(Q)
        phases = {ch: solver.phase_from_gap(gaps[ch]) for ch in [1, 2]}
        for seed in range(int(spec["seed0"]), int(spec["seed0"]) + int(spec["n_seeds"])):
            sim = solver.simulate_stationary(
                policy_idx, float(lam), spec["boundary_mode"], seed,
                int(cfg["ergodic"]["sim_steps"]), int(cfg["ergodic"]["burnin"])
            )
            row = {
                "lambda": float(lam),
                "seed": int(seed),
                "rho_center_norm": float(rho),
                "avg_cost": float(sim["avg_cost"]),
                "active_mass_ch1": float(sim["active_mass_ch1"]),
                "active_mass_ch2": float(sim["active_mass_ch2"]),
                "phase_active_fraction_ch1": float(active_mask(phases[1]).mean()),
                "phase_active_fraction_ch2": float(active_mask(phases[2]).mean())
            }
            rows.append(row)

    df = pd.DataFrame(rows)
    df.to_csv(outdir / "ergodic_multiseed_raw.csv", index=False)

    summary = []
    for lam in spec["lambda_grid"]:
        d = df[df["lambda"] == lam]
        for col in ["avg_cost", "active_mass_ch1", "active_mass_ch2"]:
            lo, hi = ci95(d[col].to_numpy())
            summary.append({
                "lambda": float(lam),
                "metric": col,
                "mean": float(d[col].mean()),
                "std": float(d[col].std(ddof=1)),
                "ci95_lo": float(lo),
                "ci95_hi": float(hi),
                "n_seeds": int(len(d))
            })
    pd.DataFrame(summary).to_csv(outdir / "ergodic_multiseed_summary.csv", index=False)

    fig, axes = plt.subplots(3, 1, figsize=(7, 8), sharex=True)
    for metric, ax in zip(["avg_cost", "active_mass_ch1", "active_mass_ch2"], axes):
        d = pd.DataFrame(summary)
        s = d[d["metric"] == metric].sort_values("lambda")
        ax.errorbar(
            s["lambda"], s["mean"],
            yerr=[s["mean"] - s["ci95_lo"], s["ci95_hi"] - s["mean"]],
            marker="o", capsize=3
        )
        ax.set_ylabel(metric)
    axes[-1].set_xlabel("lambda")
    fig.tight_layout()
    fig.savefig(outdir / "ergodic_multiseed_ci.png", dpi=220)
    plt.close(fig)


def run_boundary_tau(cfg: dict, cfg3: dict, outdir: Path):
    ensure_dir(outdir)
    spec = cfg3["analysis_v3"]["boundary_tau"]
    lam = float(spec["lambda"])
    rows = []

    # baseline dirichlet at baseline tau
    base_tau = float(cfg["phase"]["tau"])
    _, gaps0, phases0 = solve_phase(cfg, lam, "dirichlet", tau=base_tau)

    for tau in spec["tau_grid"]:
        phase_ref = {}
        _, gaps_ref, phases_ref = solve_phase(cfg, lam, "dirichlet", tau=float(tau))
        for ch in [1, 2]:
            phase_ref[ch] = phases_ref[ch]

        for mode in spec["boundary_modes"]:
            _, gaps, phases = solve_phase(cfg, lam, mode, tau=float(tau))
            for ch in [1, 2]:
                phase = phases[ch]
                row = {
                    "tau": float(tau),
                    "boundary_mode": mode,
                    "channel": ch,
                    "active_jaccard_vs_dirichlet_same_tau": float(jaccard(active_mask(phase), active_mask(phase_ref[ch]))),
                    "critical_jaccard_vs_dirichlet_same_tau": float(jaccard(critical_mask(phase), critical_mask(phase_ref[ch]))),
                    "active_interface_hd_vs_dirichlet_same_tau": float(sym_hausdorff(
                        boundary_points(active_mask(phase), Phase2DSolver(cfg).x),
                        boundary_points(active_mask(phase_ref[ch]), Phase2DSolver(cfg).x)
                    ))
                }
                row.update(phase_metrics(Phase2DSolver(cfg), gaps[ch], phase))
                rows.append(row)

    pd.DataFrame(rows).to_csv(outdir / "boundary_tau_robustness.csv", index=False)


def write_summary(cfg: dict, cfg3: dict, outdir: Path):
    lines = ["# Phase solver v3 summary", ""]

    p = outdir / "bifurcation" / "adaptive_bifurcation_summary.csv"
    if p.exists():
        df = pd.read_csv(p)
        for _, r in df.iterrows():
            ch = int(r["channel"])
            if pd.isna(r["transition_interval_left"]):
                lines.append(f"- Channel {ch}: no discrete topology change detected on the adaptive lambda scan.")
            else:
                lines.append(
                    f"- Channel {ch}: candidate topological transition located in lambda in "
                    f"[{r['transition_interval_left']:.4f}, {r['transition_interval_right']:.4f}]."
                )

    p = outdir / "ergodic_mc" / "ergodic_multiseed_summary.csv"
    if p.exists():
        df = pd.read_csv(p)
        for metric in ["avg_cost", "active_mass_ch1", "active_mass_ch2"]:
            d = df[df["metric"] == metric].sort_values("lambda")
            lines.append(f"- Ergodic multiseed CI available for {metric} at lambdas: "
                         + ", ".join(f"{x:.2f}" for x in d["lambda"].to_list()) + ".")

    p = outdir / "boundary_tau" / "boundary_tau_robustness.csv"
    if p.exists():
        df = pd.read_csv(p)
        for ch in [1, 2]:
            d = df[(df["boundary_mode"] == "censor") & (df["channel"] == ch)]
            lines.append(
                f"- Channel {ch}: censoring vs dirichlet active-set Jaccard over tau ranges from "
                f"{d['active_jaccard_vs_dirichlet_same_tau'].min():.3f} to {d['active_jaccard_vs_dirichlet_same_tau'].max():.3f}."
            )

    ensure_dir(outdir)
    (outdir / "summary_v3.md").write_text("\n".join(lines), encoding="utf-8")


def run_all(cfg: dict, cfg3: dict, outdir: Path):
    ensure_dir(outdir)
    run_bifurcation(cfg, cfg3, outdir / "bifurcation")
    run_atlas(cfg, cfg3, outdir / "atlas")
    run_ergodic_mc(cfg, cfg3, outdir / "ergodic_mc")
    run_boundary_tau(cfg, cfg3, outdir / "boundary_tau")
    write_summary(cfg, cfg3, outdir)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("command", choices=["bifurcation", "atlas", "ergodic_mc", "boundary_tau", "all"])
    ap.add_argument("--config", required=True)
    ap.add_argument("--outdir", required=True)
    args = ap.parse_args()

    cfg3 = load_json(args.config)
    cfg = load_json(cfg3["base_config"])
    outdir = Path(args.outdir)
    ensure_dir(outdir)

    if args.command == "bifurcation":
        run_bifurcation(cfg, cfg3, outdir)
    elif args.command == "atlas":
        run_atlas(cfg, cfg3, outdir)
    elif args.command == "ergodic_mc":
        run_ergodic_mc(cfg, cfg3, outdir)
    elif args.command == "boundary_tau":
        run_boundary_tau(cfg, cfg3, outdir)
    elif args.command == "all":
        run_all(cfg, cfg3, outdir)


if __name__ == "__main__":
    main()
