#!/usr/bin/env python3
from __future__ import annotations

import argparse
import copy
import itertools
import json
import math
from collections import deque
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def load_json(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def component_count(mask: np.ndarray) -> int:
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


def boundary_contact_ratio(mask: np.ndarray) -> float:
    bd = np.zeros_like(mask, dtype=bool)
    bd[0, :] = True
    bd[-1, :] = True
    bd[:, 0] = True
    bd[:, -1] = True
    denom = max(int(bd.sum()), 1)
    return float(np.logical_and(mask, bd).sum() / denom)


def downsample(arr: np.ndarray, n_small: int) -> np.ndarray:
    idx = np.linspace(0, arr.shape[0] - 1, n_small).round().astype(int)
    return arr[np.ix_(idx, idx)]


class Phase2DSolver:
    def __init__(self, cfg: dict):
        self.cfg = cfg
        g = cfg["grid"]
        c = cfg["control"]
        p = cfg["phase"]
        m = cfg["model"]
        cost = cfg["cost"]

        self.n = int(g["n"])
        self.xmax = float(g["xmax"])
        self.dt = float(g["dt"])
        self.T_steps = int(g["T_steps"])
        self.u_max = np.asarray(c["u_max"], dtype=float)

        self.phase_tau = float(p["tau"])
        self.tol_zero = float(p["tol_zero"])

        self.a1 = float(m["a1"])
        self.a2 = float(m["a2"])
        self.cross12 = float(m["cross12"])
        self.cross21 = float(m["cross21"])
        self.sigma0 = np.asarray(m["sigma0"], dtype=float)
        self.beta_diff = float(m["beta_diff"])
        self.jump_eta = float(m["jump_eta"])
        self.jump_intensity = float(m["jump_intensity"])
        self.jump_matrix = np.asarray(m["jump_matrix"], dtype=float)
        self.jump_nodes = np.asarray(m["jump_nodes"], dtype=float)
        self.jump_weights = np.asarray(m["jump_weights"], dtype=float)
        self.jump_weights = self.jump_weights / self.jump_weights.sum()

        self.q_state = np.asarray(cost["q_state"], dtype=float)
        self.r_quad = np.asarray(cost["r_quad"], dtype=float)
        self.terminal_mult = float(cost["terminal_mult"])
        self.boundary_value = float(cost["boundary_value"])
        self.exit_penalty = float(cost["exit_penalty"])

        self.x = np.linspace(-self.xmax, self.xmax, self.n)
        self.h = float(self.x[1] - self.x[0])
        self.X1, self.X2 = np.meshgrid(self.x, self.x, indexing="ij")

        self.controls = np.array(list(itertools.product(
            [-self.u_max[0], 0.0, self.u_max[0]],
            [-self.u_max[1], 0.0, self.u_max[1]]
        )), dtype=float)

        self.center_idx = self.n // 2

    def clone_with(self, **updates):
        cfg2 = copy.deepcopy(self.cfg)
        if "n" in updates:
            cfg2["grid"]["n"] = int(updates["n"])
        if "beta_diff" in updates:
            cfg2["model"]["beta_diff"] = float(updates["beta_diff"])
        if "jump_eta" in updates:
            cfg2["model"]["jump_eta"] = float(updates["jump_eta"])
        return Phase2DSolver(cfg2)

    def drift(self, u: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        u1, u2 = float(u[0]), float(u[1])
        b1 = -self.a1 * self.X1 + self.cross12 * self.X2 + u1
        b2 = -self.a2 * self.X2 - self.cross21 * self.X1 + u2
        return b1, b2

    def sigma(self, u: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        u1, u2 = abs(float(u[0])), abs(float(u[1]))
        s1 = self.sigma0[0] * (1.0 + self.beta_diff * u1)
        s2 = self.sigma0[1] * (1.0 + 0.9 * self.beta_diff * u2)
        return s1 * np.ones_like(self.X1), s2 * np.ones_like(self.X2)

    def stage_cost(self, u: np.ndarray, lam: float) -> np.ndarray:
        sparse_pen = lam * (abs(float(u[0])) / self.u_max[0] + abs(float(u[1])) / self.u_max[1])
        quad_u = self.r_quad[0] * float(u[0]) ** 2 + self.r_quad[1] * float(u[1]) ** 2
        state = self.q_state[0] * self.X1 ** 2 + self.q_state[1] * self.X2 ** 2
        return self.dt * (state + quad_u + sparse_pen)

    def terminal_value(self) -> np.ndarray:
        state = self.q_state[0] * self.X1 ** 2 + self.q_state[1] * self.X2 ** 2
        return self.terminal_mult * state

    def _interp(self, V: np.ndarray, qx: np.ndarray, qy: np.ndarray, boundary_mode: str) -> np.ndarray:
        xmin, xmax = -self.xmax, self.xmax
        if boundary_mode == "censor":
            outside = np.zeros_like(qx, dtype=bool)
            qx_use = np.clip(qx, xmin, xmax)
            qy_use = np.clip(qy, xmin, xmax)
        else:
            outside = (qx < xmin) | (qx > xmax) | (qy < xmin) | (qy > xmax)
            qx_use = np.clip(qx, xmin, xmax)
            qy_use = np.clip(qy, xmin, xmax)

        fx = (qx_use - xmin) / self.h
        fy = (qy_use - xmin) / self.h

        i = np.floor(fx).astype(int)
        j = np.floor(fy).astype(int)

        i = np.clip(i, 0, self.n - 2)
        j = np.clip(j, 0, self.n - 2)

        tx = fx - i
        ty = fy - j

        v00 = V[i, j]
        v10 = V[i + 1, j]
        v01 = V[i, j + 1]
        v11 = V[i + 1, j + 1]

        vals = (
            (1 - tx) * (1 - ty) * v00
            + tx * (1 - ty) * v10
            + (1 - tx) * ty * v01
            + tx * ty * v11
        )

        if boundary_mode == "dirichlet":
            vals[outside] = self.boundary_value
        elif boundary_mode == "exit_penalty":
            vals[outside] = self.exit_penalty

        return vals

    def transition_expectation(self, V_next: np.ndarray, u: np.ndarray, boundary_mode: str) -> np.ndarray:
        b1, b2 = self.drift(u)
        s1, s2 = self.sigma(u)

        mu1 = self.X1 + self.dt * b1
        mu2 = self.X2 + self.dt * b2

        sd1 = np.sqrt(self.dt) * s1
        sd2 = np.sqrt(self.dt) * s2

        jump_prob = min(self.jump_intensity * self.dt, 0.45)
        nojump_prob = 1.0 - jump_prob

        diff_val = np.zeros_like(V_next)
        for sign1 in (-1.0, 1.0):
            for sign2 in (-1.0, 1.0):
                qx = mu1 + sign1 * sd1
                qy = mu2 + sign2 * sd2
                diff_val += self._interp(V_next, qx, qy, boundary_mode)
        diff_val *= 0.25 * nojump_prob

        jump_val = np.zeros_like(V_next)
        for z, w in zip(self.jump_nodes, self.jump_weights):
            jump_vec = self.jump_eta * (self.jump_matrix @ z)
            qx = mu1 + jump_vec[0]
            qy = mu2 + jump_vec[1]
            jump_val += float(w) * self._interp(V_next, qx, qy, boundary_mode)
        jump_val *= jump_prob

        return diff_val + jump_val

    def bellman_stack(self, V_next: np.ndarray, lam: float, boundary_mode: str) -> np.ndarray:
        Qs = []
        for u in self.controls:
            q = self.stage_cost(u, lam) + self.transition_expectation(V_next, u, boundary_mode)
            Qs.append(q)
        return np.stack(Qs, axis=0)

    def gap_fields_from_Q(self, Q: np.ndarray) -> dict[int, np.ndarray]:
        full_min = Q.min(axis=0)
        out = {}
        for i in [0, 1]:
            subset = [k for k, u in enumerate(self.controls) if abs(u[i]) < 1e-14]
            out[i + 1] = Q[subset].min(axis=0) - full_min
        return out

    def phase_from_gap(self, gap: np.ndarray) -> np.ndarray:
        phase = np.zeros_like(gap, dtype=np.int8)
        phase[(gap > self.tol_zero) & (gap <= self.phase_tau)] = 1
        phase[gap > self.phase_tau] = 2
        return phase

    def phase_metrics(self, phase: np.ndarray) -> dict:
        active = phase == 2
        critical = phase == 1
        off = phase == 0
        return {
            "active_fraction": float(active.mean()),
            "critical_fraction": float(critical.mean()),
            "off_fraction": float(off.mean()),
            "component_count": int(component_count(active)),
            "boundary_contact_active": float(boundary_contact_ratio(active)),
            "boundary_contact_critical": float(boundary_contact_ratio(critical)),
            "critical_width_proxy": float(critical.sum() * self.h)
        }

    def finite_horizon(self, lam: float, boundary_mode: str, store_q0: bool = True):
        V = self.terminal_value()
        Q0 = None
        for m in range(self.T_steps - 1, -1, -1):
            Q = self.bellman_stack(V, lam, boundary_mode)
            V = Q.min(axis=0)
            if m == 0 and store_q0:
                Q0 = Q.copy()
        return V, Q0

    def ergodic_rvi(self, lam: float, boundary_mode: str):
        erg = self.cfg["ergodic"]
        max_iter = int(erg["max_iter"])
        tol = float(erg["tol"])
        damping = float(erg["damping"])

        H = np.zeros((self.n, self.n), dtype=float)
        rho = 0.0

        for _ in range(max_iter):
            Q = self.bellman_stack(H, lam, boundary_mode)
            M = Q.min(axis=0)
            rho_new = float(M[self.center_idx, self.center_idx])
            H_new = M - rho_new
            H_new = H_new - H_new[self.center_idx, self.center_idx]
            err = float(np.max(np.abs(H_new - H)))
            H = damping * H_new + (1.0 - damping) * H
            rho = rho_new
            if err < tol:
                break

        Q_final = self.bellman_stack(H, lam, boundary_mode)
        policy_idx = np.argmin(Q_final, axis=0)
        return rho, H, Q_final, policy_idx

    def simulate_stationary(self, policy_idx: np.ndarray, lam: float, boundary_mode: str, seed: int, steps: int, burnin: int):
        rng = np.random.default_rng(seed)
        x = np.zeros(2, dtype=float)

        costs = []
        a1 = []
        a2 = []

        for t in range(steps):
            i = int(np.clip(np.round((x[0] + self.xmax) / self.h), 0, self.n - 1))
            j = int(np.clip(np.round((x[1] + self.xmax) / self.h), 0, self.n - 1))

            u = self.controls[int(policy_idx[i, j])]
            stage = (
                self.q_state[0] * x[0] ** 2
                + self.q_state[1] * x[1] ** 2
                + self.r_quad[0] * u[0] ** 2
                + self.r_quad[1] * u[1] ** 2
                + lam * (abs(u[0]) / self.u_max[0] + abs(u[1]) / self.u_max[1])
            )

            b1 = -self.a1 * x[0] + self.cross12 * x[1] + u[0]
            b2 = -self.a2 * x[1] - self.cross21 * x[0] + u[1]

            s1 = self.sigma0[0] * (1.0 + self.beta_diff * abs(u[0]))
            s2 = self.sigma0[1] * (1.0 + 0.9 * self.beta_diff * abs(u[1]))

            x_new = np.array([
                x[0] + self.dt * b1 + math.sqrt(self.dt) * s1 * rng.normal(),
                x[1] + self.dt * b2 + math.sqrt(self.dt) * s2 * rng.normal()
            ], dtype=float)

            if rng.random() < min(self.jump_intensity * self.dt, 0.45):
                idx = rng.choice(len(self.jump_weights), p=self.jump_weights)
                z = self.jump_nodes[idx]
                jump_vec = self.jump_eta * (self.jump_matrix @ z)
                x_new = x_new + jump_vec

            if boundary_mode == "censor":
                x_new = np.clip(x_new, -self.xmax, self.xmax)
            elif boundary_mode == "dirichlet":
                x_new = np.clip(x_new, -self.xmax, self.xmax)
            elif boundary_mode == "exit_penalty":
                x_new = np.clip(x_new, -self.xmax, self.xmax)

            x = x_new

            if t >= burnin:
                costs.append(stage)
                a1.append(float(abs(u[0]) > 1e-12))
                a2.append(float(abs(u[1]) > 1e-12))

        return {
            "avg_cost": float(np.mean(costs)),
            "active_mass_ch1": float(np.mean(a1)),
            "active_mass_ch2": float(np.mean(a2))
        }

    def save_phase_map(self, path: Path, phase: np.ndarray, title: str):
        fig, ax = plt.subplots(figsize=(5.2, 4.4))
        cmap = matplotlib.colors.ListedColormap(["#d9d9d9", "#ffcc00", "#1f78b4"])
        im = ax.imshow(
            phase.T,
            origin="lower",
            extent=[-self.xmax, self.xmax, -self.xmax, self.xmax],
            cmap=cmap,
            vmin=0,
            vmax=2,
            interpolation="nearest",
            aspect="equal"
        )
        ax.set_xlabel("x1")
        ax.set_ylabel("x2")
        ax.set_title(title)
        cbar = fig.colorbar(im, ax=ax, ticks=[0, 1, 2])
        cbar.ax.set_yticklabels(["off", "critical", "active"])
        fig.tight_layout()
        fig.savefig(path, dpi=220)
        plt.close(fig)


def run_reconstruct(cfg: dict, outdir: Path):
    ensure_dir(outdir)
    exp = cfg["experiments"]
    lam = float(exp["lambda_reconstruct"])
    boundary_mode = "dirichlet"

    ref_solver = Phase2DSolver(copy.deepcopy(cfg))
    ref_solver = ref_solver.clone_with(n=int(cfg["grid"]["n_ref"]))
    _, Q_ref = ref_solver.finite_horizon(lam, boundary_mode, store_q0=True)
    gaps_ref = ref_solver.gap_fields_from_Q(Q_ref)

    rows = []
    for ch in [1, 2]:
        phase_ref = ref_solver.phase_from_gap(gaps_ref[ch])
        ref_solver.save_phase_map(
            outdir / f"reference_phase_channel_{ch}.png",
            phase_ref,
            f"Reference phase map | channel {ch}"
        )

    for n in exp["coarse_n_list"]:
        cfg_n = copy.deepcopy(cfg)
        cfg_n["grid"]["n"] = int(n)
        solver = Phase2DSolver(cfg_n)
        _, Q = solver.finite_horizon(lam, boundary_mode, store_q0=True)
        gaps = solver.gap_fields_from_Q(Q)

        for ch in [1, 2]:
            phase = solver.phase_from_gap(gaps[ch])
            ref_phase_small = downsample(ref_solver.phase_from_gap(gaps_ref[ch]), int(n))
            agree = float((phase == ref_phase_small).mean())
            row = {
                "n": int(n),
                "channel": ch,
                "lambda": lam,
                "boundary_mode": boundary_mode,
                "phase_agreement_vs_ref": agree
            }
            row.update(solver.phase_metrics(phase))
            rows.append(row)
            solver.save_phase_map(
                outdir / f"phase_n{n}_channel_{ch}.png",
                phase,
                f"Finite-horizon phase | n={n} | ch {ch}"
            )

    pd.DataFrame(rows).to_csv(outdir / "phase_mesh_refinement.csv", index=False)


def run_continuation(cfg: dict, outdir: Path):
    ensure_dir(outdir)
    exp = cfg["experiments"]
    solver = Phase2DSolver(cfg)
    rows = []

    for lam in exp["lambda_grid"]:
        _, Q = solver.finite_horizon(float(lam), "dirichlet", store_q0=True)
        gaps = solver.gap_fields_from_Q(Q)
        for ch in [1, 2]:
            phase = solver.phase_from_gap(gaps[ch])
            row = {"lambda": float(lam), "channel": ch}
            row.update(solver.phase_metrics(phase))
            rows.append(row)

    df = pd.DataFrame(rows)
    df.to_csv(outdir / "phase_continuation.csv", index=False)

    fig, axes = plt.subplots(2, 2, figsize=(9, 7), sharex=True)
    for idx, ch in enumerate([1, 2]):
        d = df[df["channel"] == ch].reset_index(drop=True)
        axes[idx, 0].plot(d["lambda"], d["active_fraction"], marker="o")
        axes[idx, 1].plot(d["lambda"], d["component_count"], marker="o")
        axes[idx, 0].set_ylabel(f"ch {ch} active fraction")
        axes[idx, 1].set_ylabel(f"ch {ch} component count")
    axes[1, 0].set_xlabel("lambda")
    axes[1, 1].set_xlabel("lambda")
    axes[0, 0].set_title("Continuation of active phase")
    axes[0, 1].set_title("Component-count changes")
    fig.tight_layout()
    fig.savefig(outdir / "phase_continuation.png", dpi=220)
    plt.close(fig)


def run_boundary(cfg: dict, outdir: Path):
    ensure_dir(outdir)
    exp = cfg["experiments"]
    lam = float(exp["lambda_reconstruct"])
    solver = Phase2DSolver(cfg)
    rows = []

    modes = exp["boundary_modes"]
    fig, axes = plt.subplots(2, len(modes), figsize=(4.2 * len(modes), 7), sharex=True, sharey=True)

    if len(modes) == 1:
        axes = np.array([[axes[0]], [axes[1]]])

    for j, mode in enumerate(modes):
        _, Q = solver.finite_horizon(lam, mode, store_q0=True)
        gaps = solver.gap_fields_from_Q(Q)
        for ch in [1, 2]:
            phase = solver.phase_from_gap(gaps[ch])
            row = {"boundary_mode": mode, "channel": ch, "lambda": lam}
            row.update(solver.phase_metrics(phase))
            rows.append(row)

            ax = axes[ch - 1, j]
            cmap = matplotlib.colors.ListedColormap(["#d9d9d9", "#ffcc00", "#1f78b4"])
            ax.imshow(
                phase.T,
                origin="lower",
                extent=[-solver.xmax, solver.xmax, -solver.xmax, solver.xmax],
                cmap=cmap,
                vmin=0,
                vmax=2,
                interpolation="nearest",
                aspect="equal"
            )
            ax.set_title(f"{mode} | ch {ch}")
            ax.set_xlabel("x1")
            ax.set_ylabel("x2")

    fig.tight_layout()
    fig.savefig(outdir / "boundary_phase_compare.png", dpi=220)
    plt.close(fig)

    pd.DataFrame(rows).to_csv(outdir / "boundary_compare.csv", index=False)


def run_ergodic(cfg: dict, outdir: Path):
    ensure_dir(outdir)
    exp = cfg["experiments"]
    erg = cfg["ergodic"]
    solver = Phase2DSolver(cfg)
    rows = []

    last_phase = {}

    for lam in exp["lambda_grid"]:
        rho, H, Q, policy_idx = solver.ergodic_rvi(float(lam), erg["boundary_mode"])
        gaps = solver.gap_fields_from_Q(Q)
        sim = solver.simulate_stationary(
            policy_idx,
            float(lam),
            erg["boundary_mode"],
            int(erg["seed"]),
            int(erg["sim_steps"]),
            int(erg["burnin"])
        )

        for ch in [1, 2]:
            phase = solver.phase_from_gap(gaps[ch])
            last_phase[ch] = phase.copy()
            row = {
                "lambda": float(lam),
                "channel": ch,
                "rho_center_norm": float(rho),
                "avg_cost_sim": float(sim["avg_cost"]),
                "invariant_active_mass_ch1": float(sim["active_mass_ch1"]),
                "invariant_active_mass_ch2": float(sim["active_mass_ch2"])
            }
            row.update(solver.phase_metrics(phase))
            rows.append(row)

    df = pd.DataFrame(rows)
    df.to_csv(outdir / "ergodic_phase_summary.csv", index=False)

    fig, axes = plt.subplots(2, 1, figsize=(7, 7), sharex=True)
    for ch in [1, 2]:
        d = df[df["channel"] == ch].reset_index(drop=True)
        axes[ch - 1].plot(d["lambda"], d["avg_cost_sim"], marker="o", label="avg cost")
        if ch == 1:
            axes[ch - 1].plot(d["lambda"], d["invariant_active_mass_ch1"], marker="s", label="active mass ch1")
        else:
            axes[ch - 1].plot(d["lambda"], d["invariant_active_mass_ch2"], marker="s", label="active mass ch2")
        axes[ch - 1].legend()
        axes[ch - 1].set_ylabel(f"channel {ch}")
    axes[1].set_xlabel("lambda")
    fig.tight_layout()
    fig.savefig(outdir / "ergodic_phase_sensitivity.png", dpi=220)
    plt.close(fig)

    for ch in [1, 2]:
        solver.save_phase_map(
            outdir / f"stationary_phase_channel_{ch}.png",
            last_phase[ch],
            f"Stationary phase map | channel {ch}"
        )


def run_all(cfg: dict, outdir: Path):
    ensure_dir(outdir)
    run_reconstruct(cfg, outdir / "phase_reconstruction")
    run_continuation(cfg, outdir / "continuation")
    run_boundary(cfg, outdir / "boundary")
    run_ergodic(cfg, outdir / "ergodic")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("command", choices=["reconstruct", "continuation", "boundary", "ergodic", "all"])
    ap.add_argument("--config", required=True)
    ap.add_argument("--outdir", required=True)
    args = ap.parse_args()

    cfg = load_json(args.config)
    outdir = Path(args.outdir)
    ensure_dir(outdir)

    if args.command == "reconstruct":
        run_reconstruct(cfg, outdir)
    elif args.command == "continuation":
        run_continuation(cfg, outdir)
    elif args.command == "boundary":
        run_boundary(cfg, outdir)
    elif args.command == "ergodic":
        run_ergodic(cfg, outdir)
    elif args.command == "all":
        run_all(cfg, outdir)


if __name__ == "__main__":
    main()
