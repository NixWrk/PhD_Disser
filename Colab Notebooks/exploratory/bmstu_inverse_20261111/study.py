"""Fit tissue parameters with a deterministically projected FEM operator.

Each reported baseline is checked by the original full-size CEM equations.
Projection error and unresolved numerical/physiological uncertainty stay separate.
"""
from concurrent.futures import ThreadPoolExecutor
import json
import time

import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.optimize import least_squares
from threadpoolctl import threadpool_limits

from run import ALIASES, HERE, WORK, read, write, request, digest

PORTS = np.array([[1., 0.], [0., 1.], [0., -1.], [-1., 0.]])
BOUNDS = (np.log(.1), np.log(100.))
MODELS = ("merged", "separate", "five")


def mapping(model):
    if model == "five": return np.eye(5), [0, 1, 2, 3, 4]
    if model == "separate": return np.eye(5)[:, [0, 1, 4]], [0, 1, 4]
    if model == "merged":
        return np.array([[1., 0.], [0., 1.], [0., 0.], [0., 0.], [1., 0.]]), [0, 1]
    raise ValueError(model)


def decode(x, model, fixed):
    matrix, _ = mapping(model)
    return np.exp(np.log(fixed)*(1-matrix.sum(axis=1))+matrix@x)


class Operator:
    def __init__(self, subject):
        data = read(WORK / subject / "reduced.local.json")
        self.ranks = [c["rank"] for c in data["cases"]]
        self.parts = [np.asarray(c["parts"]) for c in data["cases"]]
        self.contact = [np.asarray(c["contact"]) for c in data["cases"]]
        self.count = data["snapshot_count"]

    def __call__(self, rho):
        z, jac = [], []
        for parts, contact in zip(self.parts, self.contact):
            rank = parts.shape[1]
            h = contact.copy()
            h[:rank, :rank] += np.sum(parts/np.asarray(rho)[:, None, None], axis=0)
            rhs = np.zeros((rank+4, 2)); rhs[-4:] = PORTS
            u = cho_solve(cho_factor(h, lower=True, check_finite=False), rhs, check_finite=False)
            z.append((PORTS.T@u[-4:])[1, 0])
            jac.append([u[:rank, 1]@(a@u[:rank, 0])/r for a, r in zip(parts, rho)])
        return np.asarray(z), np.asarray(jac)


def starts(model, fixed, extra=None):
    _, active = mapping(model)
    initial = np.asarray(fixed)[active].copy()
    if model == "merged": initial[0] = np.sqrt(fixed[0]*fixed[4])
    values = [initial, np.full(len(active), 5.), np.full(len(active), 20.),
              np.asarray([1.5, 30., 60., 3., 12.])[active]]
    if extra is not None: values.insert(0, np.exp(extra))
    return [np.clip(np.log(v), BOUNDS[0]+1e-8, BOUNDS[1]-1e-8) for v in values]


def fit(op, model, fixed, y, indices=None, extra=None, multistart=True, initial_guesses=None):
    matrix, _ = mapping(model)
    ids = np.arange(len(y)) if indices is None else np.asarray(indices)
    last_x, last_z, last_j = None, None, None
    def evaluate(x):
        nonlocal last_x, last_z, last_j
        if last_x is None or not np.array_equal(x, last_x):
            last_z, j = op(decode(x, model, fixed)); last_j = j@matrix; last_x = x.copy()
        return last_z, last_j
    solutions = []
    guesses = starts(model, fixed, extra)
    if initial_guesses is not None: guesses = initial_guesses
    if not multistart: guesses = guesses[:1]
    for guess in guesses:
        result = least_squares(lambda x: evaluate(x)[0][ids]-y[ids], guess,
            jac=lambda x: evaluate(x)[1][ids], bounds=BOUNDS, max_nfev=500,
            ftol=1e-10, xtol=1e-9, gtol=1e-8)
        solutions.append(dict(x=result.x.tolist(), cost=float(2*result.cost),
            optimality=float(result.optimality), status=int(result.status), nfev=int(result.nfev)))
    best = min(solutions, key=lambda s: s["cost"])
    x = np.asarray(best["x"]); rho = decode(x, model, fixed); z, j = op(rho)
    return dict(model=model, rho_ohm_m=rho.tolist(), parameters_logrho=x.tolist(),
        prediction_ohm=z.tolist(), J_all_logrho_ohm=j.tolist(), cost=float(np.sum((z[ids]-y[ids])**2)),
        multistart=solutions, fit_indices=ids.tolist(), snapshot_count=op.count)


def full_arrays(answer):
    rows = answer["rows"] if isinstance(answer["rows"], list) else [answer["rows"]]
    return np.asarray([r["Z_ohm"] for r in rows]), np.asarray([r["J_logrho_ohm"] for r in rows])


def baseline(subject):
    folder = WORK / subject
    while not (folder / "seed_verification.local.json").exists():
        if (folder / "exit.local.json").exists(): raise RuntimeError(f"{subject} worker exited before seed")
        time.sleep(1)
    p = read(folder / "plan.local.json")
    fixed, y = np.asarray(p["initial_rho_ohm_m"]), np.asarray(p["measured_Z_ohm"])
    results = []
    for model in MODELS:
        filename = folder / f"baseline_{model}.local.json"
        if filename.exists():
            results.append(read(filename)); continue
        history = []; extra = None
        for iteration in range(12):
            op = Operator(subject)
            candidate = fit(op, model, fixed, y, extra=extra)
            answer = request(subject, candidate["rho_ohm_m"], enrich=True)
            z, j = full_arrays(answer)
            projected_z = np.asarray(candidate["prediction_ohm"])
            projected_j = np.asarray(candidate["J_all_logrho_ohm"])
            ze = abs(z-projected_z); je = abs(j-projected_j)
            matrix, active = mapping(model)
            residual = z-y
            gradient = (j@matrix).T@residual
            x = np.asarray(candidate["parameters_logrho"])
            at_lower = x-BOUNDS[0] < 1e-4
            at_upper = BOUNDS[1]-x < 1e-4
            pg = gradient.copy(); pg[at_lower & (gradient>0)] = 0; pg[at_upper & (gradient<0)] = 0
            scale = np.maximum(np.linalg.norm(j@matrix, axis=0)*np.linalg.norm(residual), 1.)
            accepted = bool(np.all(ze <= .001+1e-5*abs(z))
                and np.all(je <= .0002+.003*abs(j)) and max(abs(pg)/scale) < .003)
            trial = dict(**candidate, iteration=iteration, full_prediction_ohm=z.tolist(),
                full_J_all_logrho_ohm=j.tolist(), full_RMSE_ohm=float(np.sqrt(np.mean(residual**2))),
                max_projection_Z_error_ohm=float(ze.max()), max_projection_J_error_ohm=float(je.max()),
                projected_gradient_scaled=(pg/scale).tolist(), bound_parameters=np.flatnonzero(at_lower | at_upper).tolist(),
                projection_accepted=accepted, full_answer=answer["answer_file"], full_answer_sha256=digest(answer["answer_file"]),
                is_global_optimum_proven=False)
            history.append(trial)
            write(folder / f"baseline_{model}_progress.local.json", dict(model=model, history=history))
            print(subject, model, iteration, "rho", np.round(candidate["rho_ohm_m"], 5),
                  "RMSE",round(trial["full_RMSE_ohm"],5),"projection",round(ze.max(),6),"accepted",accepted,flush=True)
            extra = x
            if accepted: break
        best = min(history, key=lambda h: h["full_RMSE_ohm"])
        # Retain the accepted final point; an earlier lower residual outside
        # the projection tolerance is not silently substituted for it.
        if history[-1]["projection_accepted"]: best = history[-1]
        result = dict(participant=p["participant"], subject_alias=subject, model=model, best=best,
            history=history, numerical_status="FEM_checked_local_fit" if best["projection_accepted"] else "projection_or_stationarity_unresolved",
            global_mesh_convergence_proven=False, physiological_validation=False,
            status="exploratory_hypothesis_not_validated")
        write(filename, result); results.append(result)
    write(folder / "baselines.local.json", results)
    return results


if __name__ == "__main__":
    with threadpool_limits(limits=1), ThreadPoolExecutor(max_workers=2) as pool:
        list(pool.map(baseline, ALIASES))
