"""Чтение именной выдачи field7. Нет импорта решателя и диспетчера очереди."""
import re
from collections import Counter, defaultdict
from functools import cached_property
from pathlib import Path

from inverse9 import phases as ph, source as src
from inverse9.intervals import require


def checkpoints(folder, job):
    """Неполная серия real не допускается даже для предварительных оценок."""
    seen, units = set(), []
    for i, unit in enumerate(job["units"]):
        if unit["group"] != "real":
            continue
        tag = unit["set_id"], unit["anchor"]
        require(tag not in seen and len(set(unit["ids"])) == len(unit["ids"]) == 8, "unit_scope")
        seen.add(tag)
        path = folder / f"case{i:04d}.json"
        require(path.is_file(), "pending_real")
        cp, digest = ph.catalog.read(path)
        require(type(cp["passed"]) is bool and cp["domain"] == job["domain"]
                and set(cp["answers"]) == set(unit["ids"]), "checkpoint")
        if cp["passed"]:
            ph.gate(cp, job["domain"], unit["ids"])
        units.append((i, unit, cp, digest))
    require(units, "no_real_units")
    return units


def eligibility(unit, cp, parents, packets, retry=None):
    members = [parents[k] for k in unit["ids"]]
    require(all(p["set_id"] == unit["set_id"] and p["anchor"] == unit["anchor"]
                and p["record_id"] == members[0]["record_id"] and p["leads"] == members[0]["leads"]
                for p in members), "mixed_session")
    require({(p["level"], p["points"], p["policy"]) for p in members} == ph.REPEATS,
            "incomplete_repeats")
    if not cp["passed"]:
        return "grid_not_accepted"
    if retry is not None and any(p["source"] == "retry" for p in members):
        require(all(p["source"] == "retry" and p["batch_id"] not in packets for p in members),
                "mixed_origin")
        role = retry.sets[unit["set_id"]]["role"]
        return "pair_pending" if role == "pair_pending" else "accepted"
    for p in members:
        k = p["batch_id"]
        if k not in packets:
            require(p["source"] == "retry", "missing_original_vii")
        else:
            ph.binding(packets[k], p, unit)
    if any(k not in packets for k in unit["ids"]):
        return "no_vii_model"
    if any(packets[k].meta["setup"] == "pair_pending" for k in unit["ids"]):
        return "pair_pending"
    return "accepted"


class Retry:
    """Отдельная опора для исправленной сетки. Исходные пакеты VII не заменяются."""
    def __init__(self, parents):
        from retry9 import references
        self.api = references
        self.proof = dict(program=src.sha(Path(references.__file__)), plan=references.PLAN,
                          complete=references.COMPLETE)
        self.book = references.inventory({k: p for k, p in parents.items() if p["source"] == "retry"})
        self.sets = self.book["setups"]

    def load(self, unit, cp, parents, ctx, expected):
        packages, block = {}, {}
        for k in unit["ids"]:
            p = parents[k]
            model, vi, *_ = self.api.packet(p, self.book)
            setup = self.sets[p["set_id"]]
            require(model.meta["source"] == p["source"] == "retry"
                    and model.meta["request_sha"] == p["request_sha"]
                    and model.meta["accepted7_sha"] == self.book["answers"][k]
                    and all(model.meta[f] == str(p[f]) for f in ph.field.LINK)
                    and setup["person"] == p["subject"] and model.meta["setup"] == setup["role"]
                    and model.meta["record_id"] == setup["record_id"] == (p["record_id"] or "")
                    and list(model.leads) == p["leads"] == setup["leads"].split("+"), "retry_scope")
            issues = []
            receipt, result = ph.check7.load_group(ctx["root"]/k/"real", p, vi, "real", ctx,
                                                   expected, issues.append)
            require(not issues and receipt["status"] == "accepted"
                    and receipt["accepted_sha"] == cp["answers"][k], "retry_receipt")
            series = result["states"]
            require(list(series) == list(expected) and all(set(t) == set(model.leads)
                    for t in series.values()), "retry_incomplete_phase")
            block[p["level"], p["points"], p["policy"]] = {
                (key, lead): row for key, rows in series.items() for lead, row in rows.items()}
            packages[k] = model, series
        ph.verify_grid(block, cp["checks"])
        return packages.values()


class Intake:
    """Каталог КТ участвует в проверке входов. В модель передаётся только таблица VII."""
    def __init__(self, run, queue_sha, *, retry9=False):
        require(re.fullmatch("[0-9a-f]{20}", run) and re.fullmatch("[0-9a-f]{64}", queue_sha),
                "run_or_sha")
        self.folder = src.BASE / "weekend" / "private" / run
        root = src.BASE / "field7" / "private" / run
        job, _ = ph.catalog.read(self.folder / "queue.json", queue_sha)
        require(job["run"] == run and job["mode"] in ("parents", "final") and not job["blocked"]
                and job["domain"] in ("strict", "expanded"), "queue")
        self.units = checkpoints(self.folder, job)
        self.packets, versions = src.accepted()
        require(src.PHASES == ph.catalog.CHECKS, "catalog_version")
        self.states = ph.catalog.catalog()[1]
        stage = "final" if job["mode"] == "final" else "real"
        data = ph.named_index(stage, job["domain"], self.states)
        self.parents = data["parents"]
        self.ctx = ph.check7.plan_scope(root, job["domain"], data["parents_sha"], data["families"])
        require(self.ctx["preview"] is False and self.ctx["geometry"] == stage
                and job["parents"] == data["parents_sha"] and self.ctx["plan_sha"] == job["plan"]
                and self.ctx["receipt_sha"] == data["receipt_sha"]
                and job["index"] == self.ctx["index"][1] == data["index"][1], "plan")
        self.ctx.update(root=root, origin=ph.original_home())
        keys = [k for _, unit, _, _ in self.units for k in unit["ids"]]
        require(len(keys) == len(set(keys)) and set(keys) == self.parents.keys(), "unit_coverage")
        self.retry = Retry(self.parents) if retry9 else None
        status = {i: eligibility(unit, cp, self.parents, self.packets, self.retry)
                  for i, unit, cp, _ in self.units}
        require("accepted" in status.values(), "no_eligible_unit")
        self.proof = dict(run=run, queue=queue_sha, plan=job["plan"], domain=job["domain"],
                          parents=job["parents"], geometry=data["receipt_sha"], index=job["index"],
                          driver=self.ctx["driver"], catalog=src.PHASES, tables=versions,
                          checks={str(i): dict(sha=h, status=status[i]) for i, _, _, h in self.units},
                          retry9=self.retry.proof if self.retry else None, counts=dict(Counter(status.values())))

    @cached_property
    def refs(self):
        refs = defaultdict(dict)
        for p in ph.catalog.catalog()[0].values():
            refs[p["anchor"]][p["start"], p["stop"]] = p
        return refs

    def __iter__(self):
        for i, unit, cp, digest in self.units:
            if self.proof["checks"][str(i)]["status"] == "accepted":
                expected = self.states[unit["anchor"]]["real"]
                if self.parents[unit["ids"][0]]["source"] == "retry":
                    for packet, series in self.retry.load(unit, cp, self.parents, self.ctx, expected):
                        yield i, packet, series
                else:
                    ph.check_requests(unit, self.packets, self.parents, self.ctx, expected)
                    block = ph.load_unit(unit, cp, self.packets, self.parents, self.ctx, expected)
                    for k in unit["ids"]:
                        yield i, self.packets[k], block[k]
            src.checked(self.folder / f"case{i:04d}.json", digest)
        src.checked(self.folder / "queue.json", self.proof["queue"])
        src.checked(self.ctx["root"] / "plan.json", self.proof["plan"])
        if self.retry:
            src.checked(Path(self.retry.api.__file__), self.retry.proof["program"])
