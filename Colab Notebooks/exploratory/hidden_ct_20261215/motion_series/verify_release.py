"""Read-only verification of the released tables, exact local queue package and source pins."""
import re
from urllib.parse import unquote

from inputs_iv import HERE, PRIVATE, check, sha, queue
from prepare import Preparation


def verify():
    hashes = (HERE / "SHA256SUMS.txt").read_text(encoding="utf-8").splitlines()
    for entry in hashes:
        digest, name = entry.split("  ")
        check(sha(HERE / name) == digest, "Changed release file " + name)
    for name in ("RUN.md", "README.md"):
        md = (HERE / name).read_text(encoding="utf-8")
        for path in re.findall(r"\]\(([^)]+)\)", md):
            check((HERE / unquote(path)).is_file(), "Broken relative link")
    r = queue.read(HERE / "release.json")
    prep = Preparation()
    check(prep.version == r["version"], "Different input, software or environment version")
    out = PRIVATE / "runs" / r["version"]
    plan = queue.read(out / "plan.json")
    check(plan == prep.plan and queue.validate_plan(plan) == r["version"], "Changed plan")
    for k in ("study", "role", "status", "electrical", "frequency_hz", "future_device",
              "signal_inputs", "code", "environment", "placements", "tasks", "policies",
              "composition_controls", "blocked"):
        check(r[k] == plan[k], "Manifest mismatch " + k)
    check(queue.digest(queue.encode(plan["sources"])) == r["sources_sha256"] and
          queue.digest(queue.encode(plan["dependencies"])) == r["dependency_set_sha256"],
          "Source set mismatch")
    check(sha(out/"manifest.json") == r["results_sha256"], "Unexpected local release")
    for name, digest in queue.read(out/"manifest.json").items():
        check(sha(out / name) == digest, "Damaged local artifact " + name)
    for name, digest in r["tables"].items():
        check(sha(HERE / name) == sha(out / name) == digest, "Unverified public table")
    snapshot = queue.read(out/"status.json")
    states = snapshot["jobs"]
    check(snapshot["version"] == r["version"], "Wrong queue version")
    check(not any(state in ("pending", "running", "waiting") for state in states.values()),
          "Incomplete queue snapshot. Verify after the preparation pass finishes.")
    for job in plan["tasks"]:
        key = job["id"]
        if job.get("hold"):
            check(states[key] == "excluded" and not (out/key/"accepted.json").exists(), key)
            continue
        rec = queue.read(out/key/"accepted.json")
        check(states[key] == "ok" and rec["id"] == key and rec["version"] == r["version"] and
              rec["sha256"] == queue.digest(queue.encode(rec["payload"])), key)
        prep.accept(job, rec["payload"])
        if job["kind"] == "geometry":
            # Independent subtraction of two whole-mask overlaps, without the XOR code.
            data = rec["payload"]
            for row in data["steps"].values():
                start = data["phases"][str(row["start"])]
                stop = data["phases"][str(row["stop"])]
                for tissue in ("lung", "fat"):
                    field = "displaced_" + tissue + "_ml"
                    observed = stop[field] - start[field]
                    net = row["soft_occupied_" + tissue + "_ml"] - row["soft_released_" + tissue + "_ml"]
                    check(abs(net - observed) <= 1e-8, "Independent displacement check")
    print("verified", len(hashes), "files,", len(prep.files), "sources,", r["version"])


if __name__ == "__main__":
    verify()
