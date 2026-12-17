"""VIII, КО3.1–2. Условные циклы замкнутого кровообращения для проверки КР5."""
import os
for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
            "NUMEXPR_NUM_THREADS", "BLIS_NUM_THREADS"):
    os.environ[key] = "1"

from dataclasses import replace
from hashlib import sha256
from pathlib import Path
import sys
import numpy as np

HERE = Path(__file__).resolve().parent
SOURCE = HERE.parent / "flow"
HASHES = {
    "flow.py": "6d60745da7af87c23977d378af86015a8ee07c124675de03785ac3e34e9c9b5c",
    "checks.py": "4210e9bb220363427181076af440706d32a5e1680bab4eb1ab5ce51f75fb8146",
}


def digest(path):
    return sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


for filename, expected in HASHES.items():
    if digest(SOURCE / filename) != expected:
        raise RuntimeError(f"Изменилась версия {filename}")
sys.path.insert(0, str(SOURCE))
try:
    import flow
    import checks
finally:
    sys.path.pop(0)
if any(Path(m.__file__).resolve().parent != SOURCE for m in (flow, checks)):
    raise ImportError("Ожидаются модули из vi_viii/flow")

BASE = flow.Parameters()
STEPS = 1600
PROFILES = {"main": (0.18, 0.15), "altered": (0.225, 0.105)}
TARGETS = ((140, 70), (175, 70), (140, 56), (175, 56))
TOTAL = sum(BASE.unstressed_ml) + sum(BASE.initial_excess_ml)
V0 = BASE.unstressed_ml[0]
VEIN = flow.NODES.index("sys_vein")
TOL = 0.002


def parameters(profile, active, scale):
    """Масштаб избытка крови задаёт начальное состояние при неизменной сумме."""
    if not (0.5 <= active <= 4 and 0.60 <= scale <= 1.50):
        raise ValueError("Вне технического диапазона жёсткости или наполнения")
    rise, fall = PROFILES[profile]
    zeros = list(BASE.unstressed_ml)
    zeros[VEIN] += (1 - scale) * sum(BASE.initial_excess_ml)
    return replace(BASE, active=(active, *BASE.active[1:]),
                   rise_s=(rise, *BASE.rise_s[1:]), fall_s=(fall, *BASE.fall_s[1:]),
                   unstressed_ml=zeros, initial_excess_ml=np.multiply(scale, BASE.initial_excess_ml))


def ventricle(c, name):
    """События по мгновенному расходу, границы объёмов по переносу за шаг."""
    if name not in ("LV", "RV"):
        raise ValueError("Нужен желудочек")
    inlet, outlet = ("MV", "AV") if name == "LV" else ("TV", "PV")
    i, j = checks.ejection(c, outlet)
    transfer = c.transfer_ml[:, flow.FLOWS.index(outlet)]
    idx = np.flatnonzero(transfer > 0)
    if not len(idx) or np.any(np.diff(idx) != 1):
        raise ValueError("Нет непрерывного переноса через выходной клапан")
    first, end = idx[0], idx[-1]+1
    if first < 1 or end >= len(transfer) or first not in (i-1, i) or end not in (j-1, j):
        raise ValueError("Неполный эпизод изгнания")
    if np.any(c.transfer_ml[first:end, flow.FLOWS.index(inlet)] != 0):
        raise ValueError("Во время изгнания обнаружен приток")
    edv, esv = c.stock(name)[[first, end]]
    sv = edv - esv
    if not (edv > esv > 0 and abs(sv-transfer.sum()) <= 1e-6):
        raise ArithmeticError("Нарушена связь расхода с УО")
    return edv, esv, sv, i, j


def solve(profile, edv, sv, *, report=None):
    """Метод секущих по 1/E_act. Уточнение на полной сетке без правки кривых."""
    if (edv, sv) not in TARGETS or profile not in PROFILES:
        raise ValueError("Требуется сочетание из протокола")
    ratio = (edv - V0) / sv
    history = []
    x, scale = 0.5, 1.0
    prev = None
    dg = 0.
    for steps in (400, 400, 400, 400, STEPS, STEPS, STEPS):
        p = parameters(profile, 1/x, scale)
        c = flow.simulate(p, steps=steps, max_periods=100)
        measured, _, volume, _, _ = ventricle(c, "LV")
        y = (measured - V0) / volume - ratio
        record = dict(steps=steps, periods=c.periods, active=1/x, scale=scale,
                      EDV_ml=float(measured), SV_ml=float(volume))
        history.append(record)
        if report is not None:
            report(record)
        if steps == STEPS and max(abs(measured-edv), abs(volume-sv)) <= TOL:
            return c, history
        g = volume / scale
        if prev is None:
            slope = 2.
        else:
            old_x, old_y, old_g, old_steps = prev
            dx = x - old_x
            if old_steps == steps and abs(dx) > 1e-5:
                slope, dg = (y - old_y)/dx, (g - old_g)/dx
            if not np.isfinite(slope) or slope <= 0:
                raise ArithmeticError("Не удалось определить направление изменения жёсткости")
        prev = (x, y, g, steps)
        scale = sv / (g - dg * y / slope)
        x -= y / slope
    raise RuntimeError(f"{profile} {edv} {sv}: превышен предел итераций {history[-1]}")
