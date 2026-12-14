"""Convert the author's exported EIT tables only. Standard library, Python >= 3.10."""
import argparse
import csv
import hashlib
import io
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent
MODELS = ("base", "sternum", "sternum-lr", "shell-lr", "shellfree-lr")
FRAMES = (204, 82, 281, 462, 659, 854, 1029, 1208)
SETS = ("FRC down1cm",) + tuple(f"rec08 step {i}" for i in range(1, 8))
GROUPS = ("lungs ventral", "lungs dorsal", "lungs all")
GEN = ("stlheart", "stlheart-h300", "stlheart-split", "stlheart-h300-split")
COMMON = "model record step set frame"
MEAS = "rho_ohm_m delta_rho_ohm_m swing_rho_pct sigma_S_m swing_sigma_pct dsigma_mS_per_m"
HEADERS = {
    "reference": COMMON + " compartment free " + MEAS + " volume_ml conv_free source_line",
    "lung_groups": COMMON + " group " + MEAS + " conv_free source_line",
    "quality": COMMON + " beats gn_residual_pct conv_free conv_lvfix res_lvfix_pct res_frc_pct "
               "gn_start_pct linear_hold_mean_pct pulse_res_pct pulse_res_plain_pct noise_pct "
               "dV_rel_pct pulse_line fit_line",
    "other_levels": "model record step compartment hold_median_rho_ohm_m hold_swing_pct "
                    "step5_lvfix_rho_ohm_m frc_layout_rho_ohm_m source_line",
    "genfem_swing": "variant record step compartment swing_rho_pct beats pulse_resid_beat_pct source_line",
    "sources": "id file data_rows sha256",
}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def finite(v):
    x = float(v)
    require(math.isfinite(x), "Nonfinite input")
    return x


def close(a, b, where):
    require(math.isclose(finite(a), finite(b), rel_tol=2e-11, abs_tol=2e-11), f"Inconsistent {where}")


def read(path, tag, outputs):
    data = path.read_bytes()
    rd = csv.DictReader(io.StringIO(data.decode("utf-8-sig"), newline=""))
    require(rd.fieldnames and len(set(rd.fieldnames)) == len(rd.fieldnames), f"Invalid header: {tag}")
    records = []
    for row in rd:
        require(None not in row and None not in row.values(), f"Malformed {tag} line {rd.line_num}")
        records.append(dict(row, line=rd.line_num))
    outputs["sources"].append([tag, path.name, len(records), hashlib.sha256(data).hexdigest()])
    return records


def index(records, *keys):
    result = {}
    for row in records:
        key = tuple(row[k] for k in keys)
        require(key not in result, f"Duplicate: {key}")
        result[key] = row
    return result


def anatomy(model):
    names = ["background", "blood", "bones"]
    fixed = {"bones"}
    if model.startswith("sternum"):
        names += ["sternum"]
        fixed.add("sternum")
    if model.startswith("shell"):
        names += ["shell_ribs", "shell_cartilage", "shell_sternum"]
        fixed.add("shell_sternum")
        if model == "shell-lr":
            fixed.update(("shell_ribs", "shell_cartilage"))
    sides = ("_left", "_right") if model.endswith("-lr") else ("",)
    names += ["lungs_" + region + side for region in ("ventral", "dorsal") for side in sides]
    return names, fixed


def measures(row):
    # Preserve the source strings. Only the absolute resistivity change is new.
    rho, sig, p, q, ds = (finite(row[k]) for k in
                          ("rho", "sigma", "swing_rho_pct", "swing_sigma_pct", "dsigma_mS_per_m"))
    require(min(rho, sig) > 0 and min(p, q) > -100, "Nonpositive electrical state")
    close(rho * sig, 1, "rho*sigma")
    close((1+p/100) * (1+q/100), 1, "reciprocal swings")
    close(ds, sig*q*10, "conductivity units")
    drho = rho*p/100
    close(rho+drho, 1/(sig+ds/1000), "delta rho")
    if row.get("free") == "0":
        require(p == q == ds == 0, "Fixed tissue changed")
    return [row["rho"], format(drho, ".15g"), row["swing_rho_pct"], row["sigma"],
            row["swing_sigma_pct"], row["dsigma_mS_per_m"]]


def group_check(group, row, tissues):
    prefix = "lungs_" if group == "lungs all" else group.replace(" ", "_")
    parts = [v for k, v in tissues.items() if k.startswith(prefix)]
    volume = sum(finite(t["volume_ml"]) for t in parts)
    for metric in ("sigma", "dsigma_mS_per_m"):
        mean = sum(finite(t["volume_ml"]) * finite(t[metric]) for t in parts) / volume
        close(mean, row[metric], f"{group} {metric}")


def other_values(model, step, name, fit, rho):
    key = "heart" if name == "blood" else name
    if not step:
        # Some archives omit swing_background_pct. The hold median is not the ED denominator.
        return [fit.get(f"rho_{key}", ""), fit.get(f"swing_{key}_pct", ""), "", ""]
    if name == "background":
        return [""] * 4
    if model == "base" and name == "lungs_ventral":
        close(rho, fit["rho_lv_step5_free"], name)
        return ["", "", fit["rho_lv_fixed_frc"], fit["rho_lv_fixed_frc"]]
    if model == "base" and name == "lungs_dorsal":
        key = "ld"
    close(rho, fit[f"rho_{key}_step5_free"], f"free GN {model} {step} {name}")
    return ["", "", fit[f"rho_{key}_step5_lvfix"], fit[f"rho_{key}_frc"]]


def genfem(folder, outputs):
    # Different signal statistic and geometry. No absolute delta from swing.csv.
    for variant in GEN:
        root = folder / ("pulse-rec08-down1cm-envelope-photo-" + variant)
        quality = index(read(root / "pulse-residual.csv", variant, outputs), "step")
        swing = index(read(root / "swing.csv", variant, outputs), "step")
        require(set(swing) == set(quality) == {(str(i),) for i in range(1, 8)}, "GenFEM steps")
        regions = ("_ventral", "_dorsal") if variant.endswith("-split") else ("",)
        names = ["background", "heart"] + ["lung_"+s+z for s in ("left", "right") for z in regions]
        for k in sorted(swing):
            g, q = swing[k], quality[k]
            require(set(g) == {"step", "line", *names}, "GenFEM compartment labels")
            for name in names:
                finite(g[name])
                outputs["genfem_swing"].append([variant, "08", k[0], name, g[name], q["beats"],
                                                q["pulse_resid_beat_pct"], g["line"]])


def convert(root):
    reports = root / "reports" if (root / "reports").is_dir() else root
    matches = list(reports.glob("*-sep2026-ribcage-shell"))
    require(len(matches) == 1, "Expected one *-sep2026-ribcage-shell under reports")
    shell = matches[0]
    prefix = shell.name.removesuffix("-sep2026-ribcage-shell")
    outputs = {key: [] for key in HEADERS}

    def pulse_table(stem, *extra):
        data = read(shell / ("pulse-" + stem + ".csv"), "pulse", outputs)
        return index((t for t in data if t["set"] in SETS), "model", "set", *extra)

    tissues = pulse_table("compartments", "compartment")
    groups = pulse_table("lungs", "group")
    quality = pulse_table("residual")
    for model in MODELS:
        suffix = "" if model == "base" else "-" + model
        folder = reports / (prefix + "-sep2026-photo-calibration" + suffix)
        hold = read(folder / "frc-summary.csv", model, outputs)
        frc, = [v for v in hold if v["record"] == "6" and v["level"] == "down1cm"]
        stages = index(read(folder / "step5-lvfix-plateaus.csv", model, outputs), "step")
        require(set(stages) == {(str(i),) for i in range(1, 8)}, "Expected seven steps")
        names, fixed = anatomy(model)
        for step, label in enumerate(SETS):
            fit = stages[str(step),] if step else frc
            require(int(fit["frame"]) == FRAMES[step], f"Wrong frame for {label}")
            rec = "08" if step else "06"
            fields = [model, rec, step, label, FRAMES[step]]
            q = quality.pop((model, label))
            cv = fit.get("conv_free", "")
            if step:
                require(cv in ("0", "1") and fit["conv_lvfix"] in ("0", "1"), "Missing convergence flag")
            gn = fit["res_step5_free_pct"] if step else fit["gn_win_pct"]
            require(int(q["beats"]) > 0 and finite(gn) >= 0, "Invalid fit or beat count")
            metrics = [q[k] for k in ("pulse_res_pct", "pulse_res_plain_pct", "noise_pct", "dV_rel_pct")]
            require(all(finite(v) >= 0 for v in metrics), "Invalid pulse quality")
            outputs["quality"].append(fields + [q["beats"], gn, cv, fit.get("conv_lvfix", ""),
                fit.get("res_step5_lvfix_pct", ""), fit.get("res_frc_pct", ""), fit.get("gn_start_pct", ""),
                fit.get("linear_hold_mean_pct", ""), *metrics, q["line"], fit["line"]])
            block = {name: tissues.pop((model, label, name)) for name in names}
            for name, row in block.items():
                require(row["free"] == str(int(name not in fixed)), f"Invalid free flag: {model} {name}")
                require(finite(row["volume_ml"]) > 0, "Invalid volume")
                outputs["reference"].append(fields + [name, row["free"], *measures(row),
                                                       row["volume_ml"], cv, row["line"]])
                if name not in fixed:
                    other = other_values(model, step, name, fit, row["rho"])
                    if any(other):
                        for v in other:
                            if v:
                                finite(v)
                        outputs["other_levels"].append([model, rec, step, name, *other, fit["line"]])
            for name in GROUPS:
                row = groups.pop((model, label, name))
                group_check(name, row, block)
                outputs["lung_groups"].append(fields + [name, *measures(row), cv, row["line"]])
    require(not (quality or tissues or groups), "Unexpected rows in the selected recordings")
    generic = reports / (prefix + "-genfem")
    if generic.is_dir():
        genfem(generic, outputs)
    return outputs


def render(name, rows):
    stream = io.StringIO(newline="")
    writer = csv.writer(stream, lineterminator="\n")
    header = HEADERS[name].split()
    writer.writerow(header)
    for row in rows:
        require(len(row) == len(header), f"Wrong row width in {name}")
        writer.writerow(row)
    return stream.getvalue().encode("utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="Local pipeline root or its reports directory")
    parser.add_argument("--out", type=Path, default=HERE)
    parser.add_argument("--write", action="store_true", help="Create CSVs in a new or empty destination")
    args = parser.parse_args()
    outputs = convert(args.source)
    files = {args.out/(name+".csv"): render(name, rows) for name, rows in outputs.items() if rows}
    if args.write:
        require(not any(f.exists() for f in files), "Output exists. Choose a fresh --out directory")
        args.out.mkdir(exist_ok=True, parents=True)
        for f, data in files.items():
            with f.open("xb") as stream:
                stream.write(data)
    else:
        for f, data in files.items():
            require(f.read_bytes().replace(b"\r\n", b"\n") == data, f"Mismatch: {f.name}")
    print("Created" if args.write else "Verified", {k: len(v) for k, v in outputs.items() if v})


if __name__ == "__main__":
    main()
