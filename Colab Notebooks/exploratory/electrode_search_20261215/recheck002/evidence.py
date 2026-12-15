"""ЭС1.5. Проба 002. Проверка сохранённых чисел без решения электрических задач."""
import base64
import csv
from decimal import Decimal
import hashlib
import io
import json
from pathlib import Path
import statistics
import sys
import zipfile

import numpy as np
from bs4 import BeautifulSoup

HERE = Path(__file__).resolve().parent
NB = HERE.parents[2]
ROOT = NB.parent
PRIVATE = NB / ".notebook-runs/electrode_search_20261215/replay002"
V = NB / "scorpion_v2"
M = ROOT / "MATLAB_TRKG4_real_subjects"
X = M / "output/exploratory"
Q = X / "georg_quality_rebuild_20261013"
E = Q / "contact_corrected_v2/extension40"
REVIEW = V / "reviews/2026-10-12_scorpion_protocol_and_corrected_calculation_review.json"
RID = "SCV2-G-002"
STATUS = "exploratory_hypothesis_not_validated"
sys.path[:0] = [str(V), str(HERE.parents[1] / "scorpion_20261214"), str(M / "tools")]
import limits
from lateral_pilot import candidate_windows
from scorpion_protocol import channel_assignment
from georg_quality_comparison import difference

HASHES = {}


def check(condition, message):
    if not condition:
        raise ValueError(message)


def sha(path):
    path = Path(path).resolve()
    if path not in HASHES:
        with path.open("rb") as f:
            HASHES[path] = hashlib.file_digest(f, "sha256").hexdigest()
    return HASHES[path]


def read(path):
    sha(path)
    return Path(path).read_text(encoding="utf-8-sig")


def obj(path):
    return json.loads(read(path))


def single(items):
    item, = items
    return item


def save(path, text, write):
    if write and not path.exists():
        path.parent.mkdir(exist_ok=True, parents=True)
        with path.open("x", encoding="utf-8", newline="") as out:
            out.write(text)
    check(path.read_text(encoding="utf-8") == text, f"Нужно проверить расхождение в {path.name}")


def csv_text(rows):
    buf = io.StringIO(newline="")
    writer = csv.DictWriter(buf, list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return buf.getvalue()


def book(num, ext="ipynb"):
    return single(V.glob(f"{num}_*.{ext}"))


def tables(notebook, cell):
    for output in notebook["cells"][cell]["outputs"]:
        html = "".join(output.get("data", {}).get("text/html", []))
        if "<table" in html and "Plotly.newPlot" not in html:
            for tbl in BeautifulSoup(html, "html.parser").select("table"):
                yield [[c.get_text(" ", strip=True) for c in tr.select("th,td")]
                       for tr in tbl.select("tr")]


def traces(html):
    text = html.rsplit("Plotly.newPlot(", 1)[1].split(",", 1)[1].lstrip()
    return json.JSONDecoder().raw_decode(text)[0]


def plot(notebook, cell):
    return traces(single(html for o in notebook["cells"][cell]["outputs"]
                         if "Plotly.newPlot(" in (html := "".join(o.get("data", {}).get("text/html", [])))))


def array(value):
    if isinstance(value, dict):
        a = np.frombuffer(base64.b64decode(value["bdata"], validate=True), dtype=value["dtype"])
        if "shape" in value:
            return a.reshape(tuple(map(int, value["shape"].split(","))))
        return a
    return np.asarray(value)


def real(s):
    return float(s.replace(",", ".").replace("−", "-").replace(" ", ""))


def raw_record():
    """Два независимых способа вычисления медианы. COUNT используется только для контроля."""
    data = ROOT / "Experiments/scorpion_v2_georg"
    inv = obj(data / "metadata/inventory.local.json")
    check((inv["instrument"], inv["experiment_date"], inv["instrument_excitation_hz"]) ==
          ("Scorpion v2", "2026-10-05", 100000), "Прибор, сеанс или частота")
    log = csv.DictReader(io.StringIO(read(data / "metadata/session_log.local.csv")))
    rates = obj(data / inv["binary_review"]["working_rates_relative_to_experiment"])
    annot = obj(data / "annotations/scorpion_review/annotations_candidates.local.json")
    f, row, rate, mark = [single(x for x in group if x["record_id"] == RID)
                          for group in (inv["files"], log, rates["records"], annot["records"])]
    path = data / f["raw_relative_path"]
    check(sha(path) == f["sha256"] == row["sha256"] == rate["txt_sha256"] == mark["source_sha256"],
          "Контрольные суммы TXT не совпали")
    check(rate["working_sample_rate_hz"] == mark["fs_hz_scenario"] == 1000
          and rate["bin_match"] is None and not rate["independent_device_protocol_confirmation"]
          and mark["status"] == "pending_manual_review" and not mark["breathing"]["author_accepted"],
          "Изменился статус разметки или частоты")
    roles = channel_assignment(RID)
    arm = roles["ttrkg"]
    check(roles["physical_channel_roles"] == {"1": "ttrkg", "2": "lateral_horizontal"}
          and roles["status"].startswith("author_confirmed") and arm["variant"] == "1x1"
          and arm["status"] == "author_confirmed" and arm["probe_frequency_hz"] == 100000
          and arm["excitation_scenario"] == "own_drive", "Привязка каналов")
    lines = read(path).splitlines()
    cols = lines[0].split("\t")
    idx = [cols.index(key) for key in ["COUNT", "BEI1ohm_100kHz", "BEI2ohm_100kHz"]]
    signal = np.loadtxt(io.StringIO("\n".join(lines[1:]).replace(",", ".")), delimiter="\t", usecols=idx)
    n = len(signal)
    check(n == int(row["rows"]) == f["text_qc"]["rows"] == 85093 and np.isfinite(signal).all()
          and np.all(np.diff(signal[:, 0]) % 256 == 1), "Строки 002 или COUNT")
    win = candidate_windows(mark["breathing"], 1000, n)
    check(win == {"inhale": [30000, 40000], "exhale": [73000, 80093]}, "Границы окон")
    medians = {}
    for state, (start, end) in win.items():
        z = np.median(signal[start:end, 1:], axis=0)
        exact = [statistics.median(Decimal(line.split("\t")[i].replace(",", "."))
                                   for line in lines[1+start:1+end]) for i in idx[1:]]
        np.testing.assert_allclose(z, list(map(float, exact)), rtol=0, atol=2e-14)
        medians[state] = list(map(float, exact))
    archive = ROOT.parent / "Данные/Скорпион/2026-10-05"
    copies = [a for a in archive.glob("*.zip") if a.stat().st_size == inv["source_archive_bytes"]]
    if copies:
        a = single(copies)
        check(sha(a) == inv["source_archive_sha256"], "Архив записи")
        with zipfile.ZipFile(a) as z:
            member = single(i for i in z.infolist() if i.file_size == f["bytes"]
                            and f"{i.CRC:08x}" == f["zip_crc32"])
            check(hashlib.sha256(z.read(member)).hexdigest() == sha(path), "Повторное чтение TXT из ZIP")
    return dict(rows=n, record_id=RID, instrument=inv["instrument"], frequency_hz=100000,
                session=inv["experiment_date"], txt_sha256=sha(path), zip_checked=bool(copies),
                channels=roles["physical_channel_roles"], windows_samples=win, rate_hz_assumed=1000,
                bin_match=False, status=mark["status"], medians_ohm=medians)


def archived_scene():
    """Геометрическая сверка с 20.20. Координаты отсюда не подменяют план 33.25."""
    import trimesh
    scene_review = obj(V / "reviews/2026-10-11_ct_surface_shared_fem_and_placement_review.json")
    b = book("20.20")
    check(sha(b) == single(i["sha256"] for i in scene_review["reader_inventory"]
                           if ROOT / i["path"] == b), "Версия 20.20")
    nb = obj(b)
    rows = plot(nb, 7)
    def coords(t, keys="xyz"):
        return np.column_stack([array(t[k]) for k in keys])
    side = coords(single(t for t in rows if t["name"] == "Боковая сборка 140 мм"))
    groups = [coords(t) for t in rows if t.get("legendgroup", "").startswith(("1x4-", "2x2-"))]
    check([len(g) for g in groups] == [1, 4, 4, 1, 2, 2, 2, 2], "Набор контактов рук")
    active = np.stack([g[int(i in (1, 2))] for i, g in enumerate(groups[:4])])
    arms = np.unique(np.vstack(groups), axis=0)
    idle = arms[np.linalg.norm(arms[:, None] - active, axis=2).min(axis=1) > 1e-8]
    points = np.vstack([active, side, idle]).astype("<f8")
    check(len(arms) == 12 and len(np.unique(points, axis=0)) == 16, "Повтор контактов")
    np.testing.assert_allclose(side[:, 1:], np.column_stack((np.zeros(4), [-280, -245, -175, -140])),
                               rtol=0, atol=1e-9)
    surface = trimesh.Trimesh(coords(rows[0]), coords(rows[0], "ijk"), process=False)
    distances = surface.nearest.on_surface(points)[1]
    check(surface.is_watertight and surface.volume > 0 and distances.max() < 1e-7, "Поверхность 20.20")
    grids = [t for t in tables(nb, 20)]
    mesh = single(t for t in grids if "Тетраэдры" in t[0])
    independent = single(t for t in grids if "Сетка 4 мм — Z, Ом" in t[0])
    check(len(independent) == 20 and all(t[-1] == "Нет" for t in independent[1:]), "20.20, контроль")
    standalone = single(t for t in independent if t[0] == "ТТРКГ 1×1")
    return dict(centres_mm=points.tolist(), centres_sha256=hashlib.sha256(points.tobytes()).hexdigest(),
                surface_nodes=len(surface.vertices), triangles=len(surface.faces),
                surface_volume_ml=surface.volume/1000, maximum_distance_mm=float(distances.max()),
                nominal_z_mm=[-280, -245, -175, -140], standalone_arm_difference_ohm=real(standalone[3]),
                size_h6_h4=[[int(row[i]) for i in [1, 2]] for row in mesh[2:]],
                nominal_confirmed_for_solver=False)


def historical():
    check(sha(REVIEW) == "1b2057202aeba53f5d30926f996c335abe0dd65d3a52b9c5590804ce02c50c45",
          "Паспорт 33.25 изменён")
    review = obj(REVIEW)
    for ext in ("ipynb", "html", "md"):
        b = book("33.25", ext)
        check(sha(b) == single(i["sha256"] for i in review["reader_artifacts"] if ROOT / i["path"] == b),
              "Изменена редакция 33.25")
    runs = review["computational"]
    check(runs["finite_contact_qc_passed"] and runs["own_source_quadrature_passed"]
          and not runs["common_mesh_convergence_passed"] and not runs["quantitative_inversion_allowed"],
          "Статус 33.25")
    z, controls = {}, {}
    for item in runs["mesh_controls"]:
        lo, hi = map(int, item["Сетки, мм"].split(" → "))
        ch = {"ТТРКГ": 1, "Боковая 140 мм": 2}[item["Отведение"]]
        a, b = [item[k] for k in ("Первая сетка: Z, Ом", "Следующая сетка: Z, Ом")]
        for level, value in ((lo, a), (hi, b)):
            check(z.setdefault((level, ch), value) == value, "Разные значения Z на общей сетке")
        controls[lo, hi, ch] = item
    check(len(controls) == 4 and len(z) == 6, "Неполная таблица")
    return z, controls


def metric(a, b, relative=0.005):
    signed = b - a
    limit = 0.02 + relative * abs(b)
    return dict(left_ohm=a, right_ohm=b, delta_ohm=signed, abs_delta_ohm=abs(signed),
                tolerance_ohm=limit, ratio=abs(signed)/limit, excess_ohm=abs(signed)-limit,
                passed=bool(abs(signed) <= limit))


def mesh_rows(z, controls=None):
    rows = []
    for lo, hi in [(6, 4), (4, 3), (6, 3)]:
        for ch in [1, 2]:
            a, b = z[lo, ch], z[hi, ch]
            row = metric(a, b)
            dec = abs(Decimal(str(b))-Decimal(str(a)))
            threshold = Decimal("0.02") + Decimal("0.005")*abs(Decimal(str(b)))
            check((dec <= threshold) == row["passed"] == difference([a], [b])["passed"],
                  "Расхождение независимых вычислений")
            if controls is not None and (lo, hi) != (6, 3):
                old = controls[lo, hi, ch]
                check((row["abs_delta_ohm"], row["tolerance_ohm"], row["passed"]) ==
                      (old["Разность, Ом"], old["Допуск, Ом"], old["Критерий пройден"]),
                      "Расхождение с паспортом")
            rows.append(dict(channel=ch, coarser_mm=lo, finer_mm=hi,
                             test="endpoint_only" if lo == 6 and hi == 3 else "original", **row))
    return rows
