#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
repro_pack.py

A) Fill the reproducibility checklist table from config.yaml (no placeholders allowed).
B) Generate 4 key ablation plots from results/ablation_sweeps.csv:
   1) lambda vs sparsity
   2) N_q vs error
   3) R vs error
   4) theta vs stability region
C) Generate appendix tex:
   - explicit jump distribution formula
   - compensation formula
   - training schedule
   - random seeds

Usage:
  python3 repro_pack.py make-table --config config.yaml --outtex repro_checklist.tex
  python3 repro_pack.py make-appendix --config config.yaml --outtex appendix_repro.tex
  python3 repro_pack.py make-ablation --csv results/ablation_sweeps.csv --outdir figures
"""

from __future__ import annotations

import argparse
import csv
import os
import sys
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple


# ----------------------- YAML loader -----------------------

def load_yaml(path: str) -> Dict[str, Any]:
    """
    Loads YAML using PyYAML. (Install: pip install pyyaml)
    """
    try:
        import yaml  # type: ignore
    except Exception as e:
        raise RuntimeError(
            "PyYAML is required. Install via: pip install pyyaml"
        ) from e

    with open(path, "r", encoding="utf-8") as f:
        obj = yaml.safe_load(f)

    if not isinstance(obj, dict):
        raise ValueError(f"config.yaml must be a mapping at top-level: {path}")
    return obj


def safe_get(cfg: Dict[str, Any], key: str) -> Any:
    """
    Dot-path getter: safe_get(cfg, 'numerics.grid.h')
    Raises KeyError if missing.
    """
    cur: Any = cfg
    for part in key.split("."):
        if not isinstance(cur, dict) or part not in cur:
            raise KeyError(key)
        cur = cur[part]
    return cur


def maybe_get(cfg: Dict[str, Any], key: str, default: Any = None) -> Any:
    try:
        return safe_get(cfg, key)
    except KeyError:
        return default


# ----------------------- Formatting helpers -----------------------

def fmt(v: Any) -> str:
    """
    Format config value into compact LaTeX-ready string.
    """
    if v is None:
        return "TBD"

    if isinstance(v, float):
        return f"{v:.6g}"

    if isinstance(v, (int, bool)):
        return str(v)

    if isinstance(v, str):
        return v

    if isinstance(v, list):
        return ", ".join(fmt(x) for x in v)

    if isinstance(v, dict):
        items = []
        for k in sorted(v.keys()):
            items.append(f"{k}={fmt(v[k])}")
        return "; ".join(items)

    return str(v)


def ensure_no_placeholders(text: str) -> None:
    """
    Hard-fail if any placeholder token remains.
    """
    bad = ["(to be specified)", "to be specified", "TBD"]
    for b in bad:
        if b in text:
            raise RuntimeError(
                f"Found placeholder '{b}' in generated output. "
                "Fill all required fields in config.yaml."
            )


# ----------------------- LaTeX table generation -----------------------

def make_repro_table_tex(cfg: Dict[str, Any]) -> str:
    """
    Produces a non-overflowing LaTeX table using tabularx.
    """

    # Required fields (raise if missing)
    levy_family = safe_get(cfg, "numerics.jump.levy_family")
    alpha = safe_get(cfg, "numerics.jump.alpha")
    tempering_form = safe_get(cfg, "numerics.jump.tempering.form")
    tempering_rate = maybe_get(cfg, "numerics.jump.tempering.rate")
    rate_pos = maybe_get(cfg, "numerics.jump.tempering.rate_pos")
    rate_neg = maybe_get(cfg, "numerics.jump.tempering.rate_neg")
    scale_matrix = safe_get(cfg, "numerics.jump.scale_matrix")
    compensation = safe_get(cfg, "numerics.jump.compensation")

    cutoff_R = safe_get(cfg, "numerics.jump.cutoff_R")
    tail_truncation = safe_get(cfg, "numerics.jump.tail_truncation")
    small_jump_treatment = safe_get(cfg, "numerics.jump.small_jump_treatment")

    L_grid = safe_get(cfg, "numerics.qmc.grid_quadrature_L")
    Nq = safe_get(cfg, "numerics.qmc.qmc_nodes_Nq")
    jump_dim = safe_get(cfg, "numerics.qmc.jump_dimension")
    node_set = safe_get(cfg, "numerics.qmc.node_set")

    h = safe_get(cfg, "numerics.grid.h")
    dt = safe_get(cfg, "numerics.grid.dt")
    cfl_source = safe_get(cfg, "numerics.grid.cfl_source")
    boundary_closure = safe_get(cfg, "numerics.grid.boundary_closure")

    theta = safe_get(cfg, "numerics.imex.theta")
    Lambda_exp = safe_get(cfg, "numerics.imex.explicit_jump_mass_Lambda_exp")

    umax_type = safe_get(cfg, "penalty.u_max.type")
    umax_val = safe_get(cfg, "penalty.u_max.value")
    penalty_convention = safe_get(cfg, "penalty.convention")
    weight_def = safe_get(cfg, "penalty.weights")

    eps = safe_get(cfg, "lambda_update.eps")
    gamma = safe_get(cfg, "lambda_update.gamma")
    lam_min = safe_get(cfg, "lambda_update.lambda_min")
    lam_max = safe_get(cfg, "lambda_update.lambda_max")
    sampling = safe_get(cfg, "lambda_update.sampling_protocol")

    f_width = safe_get(cfg, "fbsde.network.width")
    f_depth = safe_get(cfg, "fbsde.network.depth")
    f_act = safe_get(cfg, "fbsde.network.activation")
    f_batch = safe_get(cfg, "fbsde.training.batch")
    f_lr = safe_get(cfg, "fbsde.training.lr")
    f_epochs = safe_get(cfg, "fbsde.training.epochs")
    f_opt = safe_get(cfg, "fbsde.training.optimizer")
    f_loss = safe_get(cfg, "fbsde.training.loss")
    f_sched = safe_get(cfg, "fbsde.training.schedule")
    f_proj = safe_get(cfg, "fbsde.projection.strategy")

    # Tempering string
    if tempering_rate is not None:
        temp_rate_str = f"rate={fmt(tempering_rate)}"
    else:
        temp_rate_str = f"rate_pos={fmt(rate_pos)}, rate_neg={fmt(rate_neg)}"

    # Penalty string
    if penalty_convention != "l1_weighted":
        penalty_str = f"{penalty_convention} (check scaling)"
    else:
        penalty_str = r"$\|u\|_{1,w}=\sum_i w_i|u_i|$, " + f"{weight_def}"

    umax_str = f"type={umax_type}, value={fmt(umax_val)}"

    # IMPORTANT: use ONE raw f-string block to avoid VSCode confusing concatenation/indentation
    tex = rf"""\begin{{table}}[htbp]
\centering\small
\caption{{Reproducibility checklist (minimum information set).}}
\label{{tab:repro-checklist}}
\renewcommand{{\arraystretch}}{{1.08}}
\setlength{{\tabcolsep}}{{6pt}}
\begin{{tabularx}}{{0.98\linewidth}}{{|>{{\raggedright\arraybackslash}}p{{0.28\linewidth}}|X|}}
\hline
L\'evy / tempering &
{fmt(levy_family)}, $\alpha={fmt(alpha)}$; {fmt(tempering_form)}; {temp_rate_str}; scale={fmt(scale_matrix)}; compensation={fmt(compensation)} \\
\hline
Cutoff / truncation &
cutoff $R={fmt(cutoff_R)}$; tail truncation={fmt(tail_truncation)}; small-jump treatment={fmt(small_jump_treatment)} \\
\hline
QMC / quadrature &
grid quadrature $L={fmt(L_grid)}$; QMC $N_q={fmt(Nq)}$; jump dim={fmt(jump_dim)}; node set={fmt(node_set)} \\
\hline
Discretisation &
$h={fmt(h)}$, $\Delta t={fmt(dt)}$; CFL source={fmt(cfl_source)}; boundary closure={fmt(boundary_closure)} \\
\hline
IMEX &
$\theta={fmt(theta)}$; explicit jump mass $\Lambda_h^{{\mathrm{{exp}}}}={fmt(Lambda_exp)}$ \\
\hline
Control bounds / penalty &
$u_{{\max}}^i$: {umax_str}; penalty: {penalty_str} \\
\hline
Active-set / $\lambda$ update &
$\varepsilon={fmt(eps)}$, $\gamma={fmt(gamma)}$, $\lambda_{{\min}}={fmt(lam_min)}$, $\lambda_{{\max}}={fmt(lam_max)}$; sampling: {fmt(sampling)} \\
\hline
FBSDE network / training &
width {fmt(f_width)}, depth {fmt(f_depth)}, act {fmt(f_act)}; batch {fmt(f_batch)}; lr {fmt(f_lr)}; epochs {fmt(f_epochs)}; opt {fmt(f_opt)}; loss {fmt(f_loss)}; schedule {fmt(f_sched)}; projection {fmt(f_proj)} \\
\hline
\end{{tabularx}}
\end{{table}}
"""

    ensure_no_placeholders(tex)
    return tex


# ----------------------- Appendix tex generation -----------------------

def make_appendix_tex(cfg: Dict[str, Any]) -> str:
    jump_formula = safe_get(cfg, "appendix.jump_density_formula_latex")
    comp_formula = safe_get(cfg, "appendix.compensation_formula_latex")
    sched = safe_get(cfg, "appendix.training_schedule_latex")
    seeds = safe_get(cfg, "appendix.seeds_latex")

    tex = rf"""% Auto-generated appendix (reproducibility details)
\section{{Reproducibility Details (Auto-generated)}}\label{{app:repro}}

\subsection{{Jump law and tempering}}
{jump_formula}

\subsection{{Compensation / generator form}}
{comp_formula}

\subsection{{Training schedule}}
{sched}

\subsection{{Random seeds and common random numbers}}
{seeds}
"""
    ensure_no_placeholders(tex)
    return tex


# ----------------------- Plot generation (ablation) -----------------------

@dataclass
class SweepRow:
    sweep: str
    x: float
    metric: str
    value: float
    stderr: Optional[float]
    note: str


def load_sweep_csv(path: str) -> List[SweepRow]:
    rows: List[SweepRow] = []
    with open(path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        required = {"sweep", "x", "metric", "value"}
        if not required.issubset(set(reader.fieldnames or [])):
            raise ValueError(
                f"{path} must contain columns at least {sorted(required)}; got {reader.fieldnames}"
            )
        for r in reader:
            sweep = (r.get("sweep") or "").strip()
            metric = (r.get("metric") or "").strip()
            note = (r.get("note") or "").strip()
            x = float((r.get("x") or "").strip())
            value = float((r.get("value") or "").strip())
            stderr_raw = (r.get("stderr") or "").strip()
            stderr = float(stderr_raw) if stderr_raw else None
            rows.append(SweepRow(sweep=sweep, x=x, metric=metric, value=value, stderr=stderr, note=note))
    return rows


def series(rows: List[SweepRow], sweep: str, metric: str) -> Tuple[List[float], List[float], List[Optional[float]]]:
    xs, ys, es = [], [], []
    for r in rows:
        if r.sweep == sweep and r.metric == metric:
            xs.append(r.x)
            ys.append(r.value)
            es.append(r.stderr)
    order = sorted(range(len(xs)), key=lambda i: xs[i])
    xs = [xs[i] for i in order]
    ys = [ys[i] for i in order]
    es = [es[i] for i in order]
    return xs, ys, es


def plot_sweeps(csv_path: str, outdir: str) -> List[str]:
    try:
        import matplotlib.pyplot as plt
    except Exception as e:
        raise RuntimeError("matplotlib required: pip install matplotlib") from e

    rows = load_sweep_csv(csv_path)
    os.makedirs(outdir, exist_ok=True)
    outs: List[str] = []

    def do_plot(sweep: str, metric: str, xlabel: str, ylabel: str, filename: str) -> None:
        xs, ys, es = series(rows, sweep, metric)
        if not xs:
            print(f"[warn] No data for sweep={sweep}, metric={metric}. Skipping {filename}.")
            return

        plt.figure()

        # error bars only if every point has stderr
        if all(e is not None for e in es):
            plt.errorbar(xs, ys, yerr=[e for e in es], fmt="o-")
        else:
            plt.plot(xs, ys, marker="o")

        plt.xlabel(xlabel)
        plt.ylabel(ylabel)
        plt.tight_layout()
        outpath = os.path.join(outdir, filename)
        plt.savefig(outpath)
        plt.close()
        outs.append(outpath)

    # 1) λ vs sparsity (off-rate)
    do_plot(
        sweep="lambda",
        metric="sparsity",
        xlabel=r"$\lambda$",
        ylabel="Sparsity (off-rate)",
        filename="lambda_vs_sparsity.pdf",
    )

    # 2) N_q vs error
    do_plot(
        sweep="Nq",
        metric="linf_error",
        xlabel=r"$N_q$",
        ylabel=r"$\|V - V_h\|_\infty$ (proxy)",
        filename="Nq_vs_error.pdf",
    )

    # 3) R vs error
    do_plot(
        sweep="R",
        metric="linf_error",
        xlabel=r"Cutoff $R$",
        ylabel=r"$\|V - V_h\|_\infty$ (proxy)",
        filename="R_vs_error.pdf",
    )

    # 4) θ vs stability region (max stable dt)
    do_plot(
        sweep="theta",
        metric="stable_dt_max",
        xlabel=r"IMEX $\theta$",
        ylabel=r"Max stable $\Delta t$ (empirical)",
        filename="theta_vs_stability.pdf",
    )

    return outs


# ----------------------- I/O helpers -----------------------

def write_text(path: str, content: str) -> None:
    with open(path, "w", encoding="utf-8") as f:
        f.write(content)


# ----------------------- CLI -----------------------

def main(argv: List[str]) -> int:
    ap = argparse.ArgumentParser(prog="repro_pack.py")
    sub = ap.add_subparsers(dest="cmd", required=True)

    ap_table = sub.add_parser("make-table", help="Generate reproducibility checklist table tex.")
    ap_table.add_argument("--config", required=True, help="Path to config.yaml")
    ap_table.add_argument("--outtex", required=True, help="Output .tex file")

    ap_app = sub.add_parser("make-appendix", help="Generate reproducibility appendix tex.")
    ap_app.add_argument("--config", required=True, help="Path to config.yaml")
    ap_app.add_argument("--outtex", required=True, help="Output .tex file")

    ap_plot = sub.add_parser("make-ablation", help="Generate 4 key ablation plots from a sweep CSV.")
    ap_plot.add_argument("--csv", required=True, help="Path to results/ablation_sweeps.csv")
    ap_plot.add_argument("--outdir", required=True, help="Output directory for figures")

    args = ap.parse_args(argv)

    if args.cmd == "make-table":
        cfg = load_yaml(args.config)
        tex = make_repro_table_tex(cfg)
        write_text(args.outtex, tex)
        print(f"[ok] Wrote table: {args.outtex}")
        return 0

    if args.cmd == "make-appendix":
        cfg = load_yaml(args.config)
        tex = make_appendix_tex(cfg)
        write_text(args.outtex, tex)
        print(f"[ok] Wrote appendix: {args.outtex}")
        return 0

    if args.cmd == "make-ablation":
        outs = plot_sweeps(args.csv, args.outdir)
        if outs:
            print("[ok] Wrote plots:")
            for p in outs:
                print("  -", p)
        else:
            print("[warn] No plots produced; check CSV contents.")
        return 0

    ap.print_help()
    return 2


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))