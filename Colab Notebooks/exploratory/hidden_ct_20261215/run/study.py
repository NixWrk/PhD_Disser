"""Run in the project checkout. Only reviewed aggregates go in RUN."""

from inputs import inventory, WORK, RUN, sha, js, sys, json
from launch import matlab
import geometry
import signals
import nonlinear
import predict
import score
import measured
import diagnosis
import subprocess


def digest_files():
    files = [WORK / "answers.npy", WORK / "support.mat", WORK / "audit.mat"]
    for k in ("primary", "check", "variation", "second", "pair"):
        names = WORK / (k + ".txt")
        files.append(names)
        for tag in names.read_text(encoding="ascii").splitlines():
            files.extend([WORK / (tag + ".mat"), WORK / ("out_" + tag + ".mat")])
    assert len(set(files)) == len(files) == 94
    return {f.name: sha(f) for f in files}


def main(mode):
    if not __debug__:
        raise RuntimeError("Run without -O")
    inventory()
    signals.extract()
    stored = WORK / "calculation.json"
    if mode == "full":
        matlab("audit")
        geometry.main()
        matlab("primary")
        predict.predict(False)
        score.score()
        for stage in ("check", "variation"):
            matlab(stage)
        table = nonlinear.construct()
        matlab("pair")
        nonlinear.verify(table)
        geometry.main(second=True)
        matlab("second")
    if mode == "reuse":
        assert digest_files() == js(stored), "Change in the local FEM calculation"
    else:
        stored.write_text(json.dumps(digest_files(), indent=2), encoding="utf-8")
    fields, contrasts = predict.predict(True)
    score.score()
    measured.compare(fields, contrasts)
    diagnosis.diagnose(fields, contrasts)
    from figure import render

    render()
    # Verify both nonlinear simulations against the same target without rewriting inputs.
    table = nonlinear.construct(save=False)
    nonlinear.verify(table)
    meta = dict(
        status="exploratory_hypothesis_not_validated",
        frequency_hz=100000,
        instrument="Scorpion",
        record="004",
        date="2026-10-22",
        subject="У1",
        sampling_hz=1000,
        annotation="pending_manual_review",
        simultaneous_with_CT=False,
        mesh="v5",
        anchor_rr1_pct=14,
        extra_anchor_rr2_pct=1,
        independent_participants=1,
        held_out_pairs=2,
        original_passport=sha(RUN / "inputs.json"),
        current_task=sha(RUN.parent / "TASK.md"),
        code={f.name: sha(f) for f in sorted(RUN.iterdir()) if f.suffix in [".py", ".m"]},
        solver=js(WORK / "predictions.json")["checks"],
        matlab_full_solves=44,
    )
    (RUN / "release.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n"
    )
    subprocess.run([sys.executable, "-B", str(RUN / "test_skt.py"), "-v"], check=True)
    print(meta["solver"])


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=("full", "reuse"))
    main(parser.parse_args().mode)
