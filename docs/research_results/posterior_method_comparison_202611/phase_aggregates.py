"""Publish feature-level time shifts and the 1–21% cardiac mixture comparison.

Pass the local study directory containing lead_timing_summary.csv and
composition_signals.csv. Exports contain aggregate results and no recording
identifiers, source hashes, individual beats or scans.
"""
import argparse
import csv
import io
from pathlib import Path


HERE = Path(__file__).resolve().parent


def rows(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def save(name, table, check):
    with io.StringIO(newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=table[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(table)
        text = stream.getvalue()
    path = HERE / name
    if check:
        if path.read_text(encoding="utf-8-sig") != text:
            raise ValueError(f"{name} differs from the study aggregates")
    else:
        path.write_text(text, encoding="utf-8", newline="\n")


def summarize(study, check):
    fields = ("posture","size_mm","band_hz","method","from_pct","to_pct","n_rr","lag_min_ms",
              "lag_q25_ms","lag_median_ms","lag_q75_ms","lag_max_ms","n_back_later","n_equal",
              "n_back_earlier","n_at_boundary")
    timing = [{k:r[k] for k in fields} for r in rows(study/"lead_timing_summary.csv")]
    keys = {(r["posture"],r["size_mm"],r["band_hz"],r["method"],r["to_pct"]) for r in timing}
    if len(keys) != len(timing) or len(timing) != 48:
        raise ValueError("Incomplete feature-level timing comparison")
    effects = []
    for r in rows(study/"composition_signals.csv"):
        if (r["lead"],r["from_pct"],r["to_pct"]) != ("arm","1","21"):
            continue
        out = {k:r[k] for k in ("set_id","definition","law","volume_only_mohm","composition_term_mohm",
                                 "combined_prediction_mohm","observed_mohm","observed_minus_prediction_mohm")}
        out["fraction_change_percentage_points"] = 100*float(r["ct_fraction_change"])
        effects.append(out)
    if len(effects) != 24 or len({(r["set_id"],r["definition"],r["law"]) for r in effects}) != len(effects):
        raise ValueError("Incomplete mixture comparison")
    save("timing_by_feature.csv", timing, check)
    save("cardiac_mixture_effects.csv", effects, check)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study", type=Path)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    summarize(args.study, args.check)
