"""Инвентаризация метаданных дерева Git. Измерения и программы проекта не открываются."""
import argparse
import csv
import hashlib
import io
import subprocess
from collections import Counter, defaultdict
from pathlib import Path, PurePosixPath

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
REV = "8fe68ee6f3608139ae435cc5813aeb506cd6605d"
C = "Colab Notebooks/"
E = C + "exploratory/"
M = "MATLAB_TRKG4_real_subjects/"
OUT = M + "output/exploratory/"
FIG = "docs/research_results/apparent_resistivity_202611/"
REPORT = C + "Отчёт_ГПХ_РНЦХ/"


def tree():
    raw = subprocess.check_output(
        ["git", "--no-optional-locks", "ls-tree", "-r", "-z", "--full-tree", REV],
        cwd=ROOT,
    )
    for entry in raw.rstrip(b"\0").split(b"\0"):
        meta, name = entry.split(b"\t", 1)
        mode, kind, oid = meta.decode("ascii").split()
        yield name.decode("utf-8"), mode, kind, oid


def classify(path):
    """Группа описывает роль файла или каталога, не подтверждает происхождение записи."""
    f = PurePosixPath(path)
    name = f.name
    if path.startswith(REPORT):
        return "frozen", "report"
    if path.startswith("Experiments/"):
        return "preserve", "register_protocol_photos"
    if path.startswith((C + "archive/", C + "audits/", "research/legacy/", "research/corrections/")):
        return "preserve", "versions_and_reviews"
    if path.startswith("Old_code/"):
        return ("review", "ide_metadata") if "/.vs/" in path else ("preserve", "early_sphere")
    if path.startswith((C + "00.", C + "config/exp0", "docs/BMSTU_", C + "MIGRATION_MANIFEST")):
        return "preserve", "provenance"
    if path.startswith(C) and path.count("/") == 1:
        n = name[:5]
        if n.startswith("70."):
            return "preserve", "exp01_reo32"
        if n in {"10.10", "10.11", "11.11", "11.12", "40.11", "40.12", "40.14", "50.11"}:
            return "frozen", "exp03_passports_and_analysis"
        if n in {"10.00", "10.01", "10.02", "11.01", "11.02", "12.01", "40.01", "50.01"}:
            return ("derived" if f.suffix == ".html" else "preserve"), "exp02_series"
        if n.startswith(("33.", "34.")) or n in {"20.10", "40.02", "40.03", "40.04"}:
            return "review", "exp02_methods_and_geometry"
        if n in {"40.20", "40.21", "40.22", "60.04"}:
            return "review", "downstream"
    if path.endswith("/importers/reo32.py") or path.startswith((C + "plot_bmstu_", "tests/test_bmstu_",
            M + "tools/bmstu_", M + "src/run_bmstu_", M + "tests/test_bmstu_")):
        return "legacy_code", "reo32_import" if name == "reo32.py" else "exp02_tools"
    if path in {C + "two_layer_model.py", M + "src/trkg4_lateral_cem_response.m",
                M + "src/trkg4_scorpion_tissue_worker.m"}:
        return "reuse", "physical_models"
    if path in {C + s for s in ("notebook_runtime.py", "record_qc.py", "exploratory_analysis.py",
                               "ttrkg_analysis.py", "tools/rebuild_notebooks.py")} or path.startswith(C + "tests/"):
        return "mixed", "runtime_qc_tests"
    if path in {M + "run_pipeline.m", M + "src/trkg4_warm_tissue_worker.m",
                M + "src/trkg4_bmstu_inverse_worker.m", M + "src/trkg4_back_controls.m"}:
        return "mixed", "matlab_dispatch_and_workers"
    if path.startswith(C + "scorpion_v2/"):
        if "equipment" in name or name in {"build_session_subject_reports.py", "build_scorpion_integrated_report.py",
                                          "build_session_20261022_report.py", "session_report_figures.py"}:
            return "mixed", "device_comparison"
        return "review", "scorpion_tree"
    if path.startswith(FIG):
        if path.startswith(FIG + "figures/bmstu_"):
            return "derived", "exp02_figures"
        if path.startswith(FIG + "figures/scorpion_"):
            return "preserve", "scorpion_figures"
        return "mixed", "joint_summary"
    if path.startswith(E):
        folder = path[len(E):].split("/")[0]
        if folder == "bmstu_inverse_20261111":
            return "mixed", "inverse_both_devices"
        if folder.startswith("bmstu_") and folder.endswith("_20261110"):
            if name == "prepare.py" or "comparison_U1_U2" in name:
                return "review", "pilot_links"
            if f.suffix in {".py", ".m"}:
                return "legacy_code", "exp02_pilots"
            if f.suffix in {".png", ".svg", ".csv"}:
                return "derived", "exp02_pilots"
            return "preserve", "exp02_pilot_evidence"
        if folder in {"electrode_model_diagnosis_20261111", "electrode_summary_20261113",
                      "flat_ct_comparison_20261111", "rho_overestimation_20261111",
                      "back_placements_20261111"}:
            return "mixed", folder.rsplit("_", 1)[0]
        if folder in {"posterior_lv_20261209", "stroke_volume_calibration_20261209",
                      "scorpion_result_audit_20261110"}:
            return "review", "scorpion_and_report_dependencies"
        if folder == "back_measurement_20261123":
            return "review", "november_posterior"
    if path.startswith((OUT + "lateral_real_application_20260915/", OUT + "lateral_fat_inverse_20260916/")):
        if name in {"observations.csv", "pulse_inputs.csv"}:
            return "preserve", "exp02_dependency_tables"
        if "/before_" in path or name.startswith(("segmentation", "notebook_anatomy")):
            return "preserve", "geometry_and_prior_versions"
        if f.suffix in {".csv", ".html", ".png", ".svg"}:
            return "derived", "exp02_fem"
        return "preserve", "exp02_fem_execution_history"
    if path.startswith((M + "tools/", M + "src/", M + "notebooks/")) and any(
        s in name for s in ("lateral_real_application", "lateral_fat_inverse", "lateral_array_design_prepare")
    ):
        return "review", "lateral_input_dependencies"
    return "outside", "not_classified"


def as_csv(header, rows):
    buf = io.StringIO(newline="")
    writer = csv.writer(buf, lineterminator="\n")
    writer.writerow(header)
    writer.writerows(rows)
    return buf.getvalue()


def build(entries):
    groups = defaultdict(list)
    by_oid = defaultdict(Counter)
    historical = []
    for path, mode, kind, oid in entries:
        role, group = classify(path)
        groups[role, group].append((path, mode, kind, oid))
        if role in {"legacy_code", "derived"}:
            locator = path
            if path.startswith(E + "bmstu_") and "_all_sizes_" in path and not path.startswith(E + "bmstu_all_"):
                locator = E + "bmstu_*_all_sizes_20261110/" + PurePosixPath(path).name
            historical.append((role, group, locator, oid))
        # Закрытые группы и технические пустышки не сравниваются.
        if role != "frozen" and kind == "blob" and mode.startswith("100") and not path.endswith("/.gitkeep"):
            by_oid[oid][role + "/" + group] += 1
    summary = []
    for (role, group), members in sorted(groups.items()):
        digest = hashlib.sha256()
        for item in sorted(members):
            digest.update(("\0".join(item) + "\0").encode("utf-8"))
        summary.append((role, group, len(members), len({r[3] for r in members}), digest.hexdigest()))
    copies = []
    for oid, counts in sorted(by_oid.items()):
        total = sum(counts.values())
        if total > 1 and counts["outside/not_classified"] != total:
            copies.append((oid, total, " | ".join(f"{k}={v}" for k, v in sorted(counts.items()))))
    return {
        "groups.csv": as_csv(["role", "group", "tracked", "distinct_objects", "membership_sha256"], summary),
        "historical.csv": as_csv(["role", "group", "tracked_locator", "git_blob"], sorted(historical)),
        "overlaps.csv": as_csv(["git_blob", "tracked_paths", "groups"], copies),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--create", action="store_true", help="Создать только отсутствующий комплект таблиц")
    mode.add_argument("--check", action="store_true", help="Сверить сохранённые таблицы с деревом Git")
    args = parser.parse_args()
    tables = build(tree())
    if args.create and any((HERE / name).exists() for name in tables):
        parser.error("Таблицы уже существуют. Для проверки используйте --check.")
    for name, content in tables.items():
        if args.create:
            with (HERE / name).open("x", encoding="utf-8", newline="") as out:
                out.write(content)
        elif (HERE / name).read_text(encoding="utf-8") != content:
            raise SystemExit("Несовпадение: " + name)
        print(name, len(content.splitlines()) - 1, "OK")


if __name__ == "__main__":
    main()
