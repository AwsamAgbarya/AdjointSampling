"""
Figures and numbers for the milestone report (Sections "Energy Functions and Reference
Samples", "Baseline and Evaluation" and the appendix).

    python report_figures.py                 # from the project folder (next to the notebook)

Needs   ref/dw4, ref/lj13          MCMC references (notebook / dataset.py)
        test_split_DW4.npy, test_split_LJ13-1000.npy   iDEM test sets
        runs/dw4_mlp               trained prototype (notebook / trainer.py)
Caches  ref/dw4_mh, ref/lj13_mh    MH runs (generated once, ~1 min)
Writes  Figures/*.pdf and Figures/numbers.txt (every number marked \\fillin{} in the report,
        labelled; the report's red values are the ones from a test run)
"""
import itertools
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from scipy.optimize import linear_sum_assignment

import visualizations as V
from dataset import get_reference, train_test_splits
from energy import DW_energy, EnergyWrapper
from samplers import MH, HMC
from trainer import load_model, euler_maruyama, terminal_cost_and_grad
from utils import load_run, autocorr_time, split_rhat, run_mcmc, init_gaussian

torch.set_default_dtype(torch.float64)
V.set_style()
FIG_DIR = "Figures"                  # same folder as the report's other figures
os.makedirs(FIG_DIR, exist_ok=True)
DW4, LJ13 = V.dw4_system(), V.lj13_system()
N = 1024            # samples per set for all metrics
REPEATS = 3         # independent draws -> mean +- std
rng = np.random.default_rng(0)
numbers = {}


def note(key, value, fmt="{:.3g}"):
    numbers[key] = fmt.format(value) if not isinstance(value, str) else value
    print(f"  {key:42s} {numbers[key]}")


def save(fig, name):
    fig.savefig(f"{FIG_DIR}/{name}.pdf", bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------
def energy_w2(Ea, Eb):
    """1D Wasserstein-2 between two energy samples of equal size (sorted matching)."""
    a, b = np.sort(np.asarray(Ea)), np.sort(np.asarray(Eb))
    return float(np.sqrt(np.mean((a - b) ** 2)))


PERMS4 = np.array(list(itertools.permutations(range(4))))


def geometric_sqdist_dw4(A, B):
    """min over permutations P and R in O(2) of ||a - (P x R) b||^2, for all pairs (exact):
    24 permutations x {identity, reflection}, optimal 2D rotation in closed form."""
    A = A - A.mean(1, keepdims=True)
    B = B - B.mean(1, keepdims=True)
    nA = (A ** 2).sum((1, 2))[:, None]
    nB = (B ** 2).sum((1, 2))[None]
    best = np.full((len(A), len(B)), np.inf)
    for flip in (np.array([1.0, 1.0]), np.array([1.0, -1.0])):
        Bf = B * flip
        for p in PERMS4:
            Bp = Bf[:, p]
            dot = np.einsum("ikd,jkd->ij", A, Bp)
            cross = A[..., 1] @ Bp[..., 0].T - A[..., 0] @ Bp[..., 1].T
            best = np.minimum(best, nA + nB - 2 * np.sqrt(dot ** 2 + cross ** 2))
    return np.maximum(best, 0.0)


def geometric_w2_dw4(A, B):
    """Geometric W2 (paper Eq. 70-71) between two equal-size sets: optimal assignment."""
    C = geometric_sqdist_dw4(np.asarray(A, float), np.asarray(B, float))
    r, c = linear_sum_assignment(C)
    return float(np.sqrt(C[r, c].mean()))


def short_pair_fractions(X):
    """Fraction of DW-4 configurations with k = 0..6 pairs closer than d0 = 4."""
    k = (V.pair_distances(DW4, X) < 4.0).sum(1)
    return np.bincount(k, minlength=7) / len(k)


def mean_std(values, fmt="{:.2f}"):
    v = np.asarray(values, float)
    return (fmt + " \\pm " + fmt).format(v.mean(), v.std())


# sanity check of the exact geometric distance: a relabelled, rotated, reflected copy has d = 0
_x = np.random.default_rng(1).normal(size=(1, 4, 2))
_R = np.array([[np.cos(1.0), -np.sin(1.0)], [np.sin(1.0), np.cos(1.0)]]) @ np.diag([1, -1])
assert geometric_sqdist_dw4(_x, (_x @ _R.T)[:, [2, 0, 3, 1]])[0, 0] < 1e-10


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------
def reference(system, folder):
    X = np.load(f"{folder}/x.npy", mmap_mode="r")
    chain = np.load(f"{folder}/chain.npy")
    train, val, test = train_test_splits(len(X), chain=chain)          # same split as the loader
    return X, train, val, test


def draw(X, idx, n):
    """n random samples (fewer if the split is smaller) from the given split indices."""
    return np.asarray(X[np.sort(rng.choice(idx, min(n, len(idx)), replace=False))], dtype=float)


Xdw, dw_train, dw_val, dw_test = reference("dw4", "ref/dw4")
Xlj, lj_train, lj_val, lj_test = reference("lj13", "ref/lj13")
idem_dw = np.load("test_split_DW4.npy").reshape(-1, 4, 2)
idem_dw = idem_dw - idem_dw.mean(1, keepdims=True)                     # iDEM DW-4 is not centred
idem_lj = np.load("test_split_LJ13-1000.npy").reshape(-1, 13, 3)

print("energy landscape")
mins_dw, E_dw, basin_dw = V.distinct_minima(DW4, draw(Xdw, dw_train, 300))
mins_lj, E_lj, basin_lj = V.distinct_minima(LJ13, draw(Xlj, lj_train, 200))
for i, (e, c) in enumerate(zip(E_dw, basin_dw)):
    k = int((V.pair_distances(DW4, mins_dw[i:i + 1])[0] < 4).sum())
    note(f"dw4 minimum {i}: E / short pairs / basin %", f"{e:.2f} / {k} / {100 * c / basin_dw.sum():.0f}%", "{}")
note("lj13 lowest minima E", " ".join(f"{e:.2f}" for e in E_lj[:4]), "{}")
note("lj13 % of samples relaxing to global minimum", 100 * basin_lj[0] / basin_lj.sum(), "{:.0f}")

# ---------------------------------------------------------------------------
# Appendix figure: lowest local minima of both systems
# ---------------------------------------------------------------------------
fig = plt.figure(figsize=(13, 5.0), layout="constrained")
for sf, S, mins in zip(fig.subfigures(2, 1), (DW4, LJ13), (mins_dw, mins_lj)):
    k = min(5, len(mins))
    axs = sf.subplots(1, 5)
    lim = max(V._config_lim(S, V.project(x, V.frame(S, x))[:, :2]) for x in mins[:k])
    for ax, x, e in zip(axs, mins[:k], V.energies(S, mins[:k])):
        V.plot_configuration(S, x, ax=ax, lim=lim, title=f"E = {e:.2f}")
    for ax in axs[k:]:
        ax.axis("off")
    sf.suptitle(f"{S.name}: lowest local minima (relaxed reference samples)", fontsize=10)
save(fig, "fig_minima")

# ---------------------------------------------------------------------------
# Figure 2: reference samples vs. iDEM
# ---------------------------------------------------------------------------
print("reference vs. iDEM")
ref_dw_test = draw(Xdw, dw_test, 10000)
ref_lj_test = draw(Xlj, lj_test, 10000)
fig, axs = plt.subplots(1, 4, figsize=(16, 3.6), layout="constrained")
V.plot_energy_hist(DW4, {"MCMC (ours)": ref_dw_test, "iDEM": idem_dw}, ax=axs[0])
V.plot_pair_distance_sets(DW4, {"MCMC (ours)": ref_dw_test, "iDEM": idem_dw}, ax=axs[1])
V.plot_energy_hist(LJ13, {"MCMC (ours)": ref_lj_test, "iDEM": idem_lj}, ax=axs[2])
V.plot_pair_distance_sets(LJ13, {"MCMC (ours)": ref_lj_test, "iDEM": idem_lj}, ax=axs[3])
save(fig, "fig_reference")
for name, S, ours, idem in [("dw4", DW4, ref_dw_test, idem_dw), ("lj13", LJ13, ref_lj_test, idem_lj)]:
    Eo, Ei = V.energies(S, ours), V.energies(S, idem)
    n = min(len(Eo), len(Ei))
    note(f"{name} mean E ours / iDEM", f"{Eo.mean():.2f} / {Ei.mean():.2f}", "{}")
    note(f"{name} E-W2 ours vs iDEM", energy_w2(rng.choice(Eo, n, False), rng.choice(Ei, n, False)))
pf_ours, pf_idem = short_pair_fractions(ref_dw_test), short_pair_fractions(idem_dw)
note("dw4 P(2 short) / P(4 short), ours", f"{100 * pf_ours[2]:.1f}% / {100 * pf_ours[4]:.1f}%", "{}")
note("dw4 P(2 short) / P(4 short), iDEM", f"{100 * pf_idem[2]:.1f}% / {100 * pf_idem[4]:.1f}%", "{}")

# restart HMC from iDEM samples: do the mode populations stay put?
target = EnergyWrapper(DW_energy, p=4, d=2)
x0 = torch.tensor(idem_dw[:512]).reshape(512, 8)
step = load_run("ref/dw4")["step_size"]
res = run_mcmc(target, HMC(step_size=step, traj_len=1.0), x0, warmup=0, steps=6000, thin=10,
               adapt=False, log_every=0, seed=1)
late = short_pair_fractions(res["samples"][150:].reshape(-1, 4, 2))
note("dw4 HMC restarted from iDEM, P(2)/P(4) after 1500 steps",
     f"{100 * late[2]:.1f}% / {100 * late[4]:.1f}%", "{}")

# ---------------------------------------------------------------------------
# MCMC diagnostics (Table 1) and appendix figures
# ---------------------------------------------------------------------------
print("MCMC diagnostics")
runs = {
    "dw4 HMC": load_run("ref/dw4", samples=True),
    "dw4 MH": get_reference("dw4", "ref/dw4_mh", samples=True, sampler="mh", chains=512,
                            warmup=2000, steps=20000, thin=10),
    "lj13 HMC": load_run("ref/lj13", samples=True),
    "lj13 MH": get_reference("lj13", "ref/lj13_mh", samples=True, sampler="mh", chains=128,
                             warmup=2000, steps=30000, thin=10),
}


def slow_observable(name, S):
    """(T, B) trace of the slowest observable we track: DW-4 short-pair count, LJ-13 Rg^2."""
    P = np.asarray(S, dtype=np.float32)
    T, B, _ = P.shape
    if name.startswith("dw4"):
        return (V.pair_distances(DW4, P.reshape(-1, 4, 2)) < 4).sum(1).reshape(T, B)
    P = P.reshape(T, B, 13, 3)
    P = P - P.mean(2, keepdims=True)
    return (P ** 2).sum((-1, -2)) / 13


for name, r in runs.items():
    s, meta = r["summary"], r["meta"]
    slow = slow_observable(name, r["samples"])
    L = meta["params"].get("n_leapfrog") or 1
    steps = meta["samples_per_chain"] * meta["thin"]
    evals = r.get("grad_evals") or (meta["warmup"] + steps) * meta["n_chains"] * L
    note(f"{name}: chains / steps / step size / L / accept",
         f"{meta['n_chains']} / {steps} / {s['step_size']:.3g} / {L} / {s['accept']:.2f}", "{}")
    note(f"{name}: tau_E [steps] / tau_slow [steps]",
         f"{s['tau_E_steps']:.0f} / {meta['thin'] * autocorr_time(slow):.0f}", "{}")
    note(f"{name}: R-hat E / R-hat slow", f"{s['rhat_E']:.3f} / {split_rhat(slow):.3f}", "{}")
    note(f"{name}: energy (gradient) evaluations", evals, "{:.2e}")

fig, _ = V.plot_mcmc_diagnostics({"HMC": runs["dw4 HMC"], "MH": runs["dw4 MH"]}, max_lag=300,
                                 window=(0, 4000))
save(fig, "fig_mcmc_dw4")
fig, _ = V.plot_mcmc_diagnostics({"HMC": runs["lj13 HMC"], "MH": runs["lj13 MH"]}, max_lag=3000,
                                 window=(0, 10000))
save(fig, "fig_mcmc_lj13")
fig = plt.figure(figsize=(13, 4.4), layout="constrained")
for sf, S, X in zip(fig.subfigures(2, 1), (DW4, LJ13), (draw(Xdw, dw_test, 8), draw(Xlj, lj_test, 8))):
    V.plot_config_grid(S, X, 1, 8, axes=sf.subplots(1, 8))
    sf.suptitle(f"{S.name}: MCMC reference samples (test split)", fontsize=10)
save(fig, "fig_samples")

# ---------------------------------------------------------------------------
# Learned sampler vs. MCMC on DW-4 (results table, cost figure, prototype figure)
# ---------------------------------------------------------------------------
print("learned sampler vs. MCMC (DW-4)")
model, hist = load_model("runs/dw4_mlp", device="cpu")
budget = int(hist["energy_evals"][-1])               # energy-gradient evaluations used in training
note("prototype energy-gradient evaluations", budget, "{:.2e}")
note("prototype outer iterations", len(hist["outer"]), "{}")
LIMIT = 10 * float(np.sqrt(model.schedule.nu1))      # same rule as the training filter (= 30)
EM_STEPS = (200, 1000)                               # training setting, and a finer grid
MH_BUDGETS = sorted({int(1e5), budget, int(2.5e6), int(1e7)})


def valid(X):
    """Non-diverged samples: finite energy and all coordinates within LIMIT."""
    E = V.energies(DW4, X)
    return np.isfinite(E) & (np.abs(X).reshape(len(X), -1).max(1) <= LIMIT)


def model_samples(n, n_steps, seed):
    """n non-diverged prototype samples (diverged trajectories are counted separately)."""
    torch.manual_seed(seed)
    out = []
    while sum(len(o) for o in out) < n:
        X = euler_maruyama(model, n, n_steps=n_steps)[0].cpu().numpy().astype(float)
        out.append(X[valid(X)])
    return np.concatenate(out)[:n]


def divergence_rate(n_steps, n=20000, seed=123):
    torch.manual_seed(seed)
    X = euler_maruyama(model, n, n_steps=n_steps)[0].cpu().numpy().astype(float)
    return 1.0 - valid(X).mean()


def path_metrics(n_steps, n=2000, seed=0):
    """SOC objective J over non-diverged paths and the normalised path-ESS (eq. 74-75)."""
    torch.manual_seed(seed)
    x1, path = euler_maruyama(model, n, n_steps)
    E, g, _ = terminal_cost_and_grad(x1, DW_energy, model.schedule)
    ok = torch.as_tensor(valid(x1.cpu().numpy().astype(float)))
    J = path["control_cost"] + g
    logw = -(path["control_cost"] + path["stoch_int"] + g)
    logw = torch.where(ok & torch.isfinite(logw), logw, torch.tensor(-np.inf, dtype=logw.dtype))
    ess = float(torch.exp(2 * torch.logsumexp(logw, 0) - torch.logsumexp(2 * logw, 0)) / n)
    return float(J[ok].mean()), ess


def mh_samples(seed, evals):
    """MH with a total budget of `evals` energy evaluations: N chains, final states."""
    steps = max(evals // N, 2)
    x0 = init_gaussian(N, 4, 2, scale=2.5, seed=100 + seed)
    r = run_mcmc(target, MH(step_size=0.3), x0, warmup=steps // 2, steps=steps - steps // 2,
                 thin=max(steps - steps // 2, 1), log_every=0, seed=seed)
    return r["x_final"].reshape(-1, 4, 2)


def metrics(ref, X):
    E_ref, E_x = V.energies(DW4, ref), V.energies(DW4, X)
    pf = short_pair_fractions(X)
    return energy_w2(E_ref, E_x), geometric_w2_dw4(ref, X), 100 * pf[2], 100 * pf[4]


rows = {"noise floor": [], "iDEM test set": []}
rows.update({f"MH {b:.1e}": [] for b in MH_BUDGETS})
rows.update({f"AS {k} EM steps": [] for k in EM_STEPS})
for rep in range(REPEATS):
    ref = draw(Xdw, dw_test, N)
    cands = {"noise floor": draw(Xdw, dw_val, N),
             "iDEM test set": idem_dw[rng.choice(len(idem_dw), N, replace=False)]}
    cands.update({f"MH {b:.1e}": mh_samples(rep, b) for b in MH_BUDGETS})
    cands.update({f"AS {k} EM steps": model_samples(N, k, seed=rep) for k in EM_STEPS})
    for label, X in cands.items():
        rows[label].append(metrics(ref, X))
summary = {}
for label, out in rows.items():
    o = np.array(out)
    summary[label] = o
    note(f"T {label}: E-W2", mean_std(o[:, 0]), "{}")
    note(f"T {label}: geometric W2", mean_std(o[:, 1]), "{}")
    note(f"T {label}: P(2 short) / P(4 short) %", f"{o[:, 2].mean():.0f} / {o[:, 3].mean():.0f}", "{}")
pf_ref = short_pair_fractions(draw(Xdw, dw_test, 20000))
note("T reference: P(2 short) / P(4 short) %", f"{100 * pf_ref[2]:.0f} / {100 * pf_ref[4]:.0f}", "{}")
for k in EM_STEPS:
    note(f"T AS {k} EM steps: diverged trajectories %", 100 * divergence_rate(k), "{:.2f}")
    pm = [path_metrics(k, seed=s) for s in range(REPEATS)]
    note(f"T AS {k} EM steps: SOC objective J", mean_std([p[0] for p in pm]), "{}")
    note(f"T AS {k} EM steps: path-ESS", mean_std([p[1] for p in pm], "{:.3f}"), "{}")
proto = model_samples(3 * N, EM_STEPS[0], seed=99)
note("prototype mean E / reference mean E",
     f"{V.energies(DW4, proto).mean():.2f} / {V.energies(DW4, ref_dw_test).mean():.2f}", "{}")
pf_p = short_pair_fractions(proto)
note("prototype % with 3 / 5 short pairs", f"{100 * pf_p[3]:.0f} / {100 * pf_p[5]:.0f}", "{}")

# cost figure: MH over budgets against the prototype
fig, axs = plt.subplots(1, 3, figsize=(15, 3.6), layout="constrained")
xb = np.array(MH_BUDGETS, float)
for ax, j, title, ref_line in [(axs[0], 1, "geometric W2", None), (axs[1], 0, "energy-W2", None),
                               (axs[2], 2, "% with two short pairs", 100 * pf_ref[2])]:
    mh = np.array([summary[f"MH {b:.1e}"][:, j] for b in MH_BUDGETS])
    ax.errorbar(xb, mh.mean(1), yerr=mh.std(1), color=V.SERIES[2], marker="o", ms=5, capsize=3,
                label="MH (N chains, final states)")
    for k, marker in zip(EM_STEPS, ("D", "s")):
        a = summary[f"AS {k} EM steps"][:, j]
        ax.errorbar([budget], [a.mean()], yerr=[a.std()], color=V.SERIES[1], marker=marker, ms=7,
                    capsize=3, ls="", label=f"Adjoint Sampling (MLP), {k} EM steps")
    if ref_line is None:
        nf = summary["noise floor"][:, j]
        ax.axhspan(nf.mean() - nf.std(), nf.mean() + nf.std(), color=V.GRID, alpha=0.9, lw=0,
                   label="noise floor (reference vs. reference)")
    else:
        ax.axhline(ref_line, color=V.MUTED, ls="--", lw=1, label="reference")
    ax.set(xscale="log", xlabel="energy evaluations", title=f"DW-4: {title}")
axs[0].legend(loc="upper right", fontsize=7.5)
save(fig, "fig_cost")

# prototype figure: distributions at the matched budget
mh = mh_samples(99, budget)
fig, axs = plt.subplots(1, 3, figsize=(15, 3.7), layout="constrained",
                        gridspec_kw={"width_ratios": [1, 1, 0.8]})
sets_fig = {"MCMC reference": ref_dw_test[:len(proto)], "Adjoint Sampling (MLP)": proto,
            "MH, same budget": mh}
V.plot_energy_hist(DW4, sets_fig, ax=axs[0], q=(0.001, 0.99))       # tail of the prototype cut
V.plot_pair_distance_sets(DW4, sets_fig, ax=axs[1])
width = 0.8 / len(sets_fig)
for i, (label, X) in enumerate(sets_fig.items()):
    axs[2].bar(np.arange(7) + (i - (len(sets_fig) - 1) / 2) * width, short_pair_fractions(X),
               width=width * 0.92, color=V.SERIES[i], label=label)
axs[2].set(xticks=range(7), xlabel="pairs with r < 4 (short pairs)", ylabel="fraction",
           title="DW-4: mode populations")
axs[2].legend(loc="upper right")
save(fig, "fig_prototype")
fig, _ = V.plot_training_history({"MLP": hist})
save(fig, "fig_training")

with open(f"{FIG_DIR}/numbers.txt", "w") as f:
    for k, v in numbers.items():
        f.write(f"{k:55s} {v}\n")
print(f"\nwrote {FIG_DIR}/*.pdf and {FIG_DIR}/numbers.txt")