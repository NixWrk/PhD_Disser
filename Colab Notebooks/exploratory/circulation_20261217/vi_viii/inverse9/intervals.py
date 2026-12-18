"""IX. Проекция совместных ограничений на ΔH, без доступа к файлам и эталонам."""
from dataclasses import dataclass
from itertools import product, pairwise
from math import isfinite

H = (-6., 0., 6.)
Z = (-.5, -.25, 0., .25, .5)
NODES = tuple(product(H, Z))
EPS = 1.e-10  # только округление на общей границе


def require(ok, message):
    if not ok:
        raise ValueError(message)


def merge(parts):
    """Объединение замкнутых интервалов. Изолированная точка имеет длину ноль."""
    out = []
    for lo, hi in sorted(parts):
        require(isfinite(lo) and isfinite(hi) and lo <= hi, "границы интервала")
        if out and lo <= out[-1][1] + EPS:
            out[-1] = (out[-1][0], max(out[-1][1], hi))
        else:
            out.append((lo, hi))
    return tuple(out)


def length(parts):
    return sum(hi - lo for lo, hi in parts)


def distance(parts, x):
    return min((max(lo - x, 0., x - hi) for lo, hi in parts), default=None)


def contains(parts, x):
    return bool(parts) and distance(parts, x) <= EPS


def center(parts):
    """Минимаксная точка среди допустимых. При равенстве выбираем меньшую."""
    if not parts:
        return None
    mid = (parts[0][0] + parts[-1][1]) / 2
    return min((min(hi, max(lo, mid)) for lo, hi in parts),
               key=lambda v: (abs(v - mid), v))


def cells(mode):
    if mode == "nodes":
        return tuple((p,) for p in NODES)
    if mode == "fixed":
        return tuple(((a, 0.), (b, 0.)) for a, b in pairwise(H))
    require(mode in ("free", "omit"), "режим движения")
    out = []
    for a, b in pairwise(H):
        for c, d in pairwise(Z if mode == "free" else Z[::2]):
            out += [((a, c), (b, c), (b, d)), ((a, c), (a, d), (b, d))]
    return tuple(out)


DOMAINS = {key: cells(key) for key in ("free", "fixed", "nodes", "omit")}


def plane(cell, table):
    """Коэффициенты a, b, c отклика a·ΔH + b·z + c на ячейке."""
    (h, z), *other = cell
    y = table[h, z]
    a = b = 0.
    if other:
        u, v = other[0]
        if u != h:
            a = (table[u, v] - y) / (u - h)
        else:
            b = (table[u, v] - y) / (v - z)
        if len(other) == 2:
            r, s = other[1]
            if r == u:
                b = (table[r, s] - table[u, v]) / (s - v)
            else:
                a = (table[r, s] - table[u, v]) / (r - u)
    return a, b, y - a*h - b*z


@dataclass(frozen=True)
class Field:
    mode: str
    planes: tuple

    @classmethod
    def build(cls, table, mode="free"):
        require(mode in DOMAINS, "режим поля")
        domain = DOMAINS[mode]
        expected = {p for cell in domain for p in cell}
        require(table.keys() == expected and all(map(isfinite, table.values())),
                "неполная таблица или посторонние узлы")
        return cls(mode, tuple(plane(cell, table) for cell in domain))


def clip(poly, a, b, c):
    """Пересечение с полуплоскостью a·ΔH + b·z + c ≤ 0, включая касание."""
    last_x, last_y = poly[-1]
    prev = a*last_x + b*last_y + c
    out = []
    for x, y in poly:
        cur = a*x + b*y + c
        if (cur <= EPS) != (prev <= EPS):
            t = max(0., min(1., prev / (prev - cur)))
            out.append((last_x + t*(x-last_x), last_y + t*(y-last_y)))
        if cur <= EPS:
            out.append((x, y))
        last_x, last_y, prev = x, y, cur
    return out


@dataclass(frozen=True)
class Fit:
    mode: str
    regions: tuple

    def project(self, field=None):
        """Образ найденных областей по ΔH либо по заданному позднее полю."""
        require(field is None or field.mode == self.mode, "разные сетки проекции")
        intervals = []
        for i, poly in self.regions:
            a, b, c = (1., 0., 0.) if field is None else field.planes[i]
            values = [a*h + b*z + c for h, z in poly]
            intervals.append((min(values), max(values)))
        return merge(intervals)


def invert(fields, observed, tolerance_mohm=1.):
    """Только открытые каналы одной конфигурации. Все каналы имеют общие ΔH и z."""
    require(fields and fields.keys() == observed.keys(), "несогласованные каналы")
    require(isfinite(tolerance_mohm) and tolerance_mohm >= 0, "допуск")
    mode = next(iter(fields.values())).mode
    require(all(v.mode == mode for v in fields.values()) and all(map(isfinite, observed.values())),
            "смешаны режимы или нечисловое наблюдение")
    constraints = [(field.planes, observed[k]) for k, field in fields.items()]
    regions = []
    for i, poly in enumerate(DOMAINS[mode]):
        for planes, value in constraints:
            a, b, c = planes[i]
            poly = clip(poly, a, b, c - value - tolerance_mohm)
            if poly:
                poly = clip(poly, -a, -b, value - c - tolerance_mohm)
            if not poly:
                break
        if poly:
            regions.append((i, tuple(poly)))
    return Fit(mode, tuple(regions))
