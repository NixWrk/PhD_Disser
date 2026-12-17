"""VIII, КО3.2 и КО3.5. Условные пульсовые ряды. Расчёта поля здесь нет."""

from dataclasses import dataclass, replace
from itertools import product

import numpy as np
from scipy.optimize import lsq_linear

STATUS = "exploratory_hypothesis_not_validated"
SOURCES = ("lung", "soft", "fat")
_ROUNDOFF = 1e-12


def _finite(value, ndim, name):
    x = np.asarray(value, dtype=float)
    if x.ndim != ndim or not x.size or not np.isfinite(x).all():
        raise ValueError(f"{name}: неверная размерность или неконечное значение")
    return x


def _clock(period_s, mark_s):
    period = float(_finite(period_s, 0, "период"))
    mark = float(_finite(mark_s, 0, "метка"))
    if period <= 0 or abs(mark) >= period:
        raise ValueError("Нужны положительный период и |смещение метки| < периода")
    return period, mark


@dataclass(frozen=True)
class Timing:
    delays: tuple[float, ...]
    gamma: float = 1.0
    mode: str = "seconds"

    def seconds(self, period_s):
        period, _ = _clock(period_s, 0)
        if self.mode not in ("seconds", "fraction"):
            raise ValueError("Укажите seconds или fraction")
        lag = _finite(self.delays, 1, "задержки")
        if self.mode == "fraction":
            lag = lag * period
        if np.any((lag < 0) | (lag >= period)):
            raise ValueError("Задержка должна лежать в [0, T)")
        if float(_finite(self.gamma, 0, "степень")) <= 0:
            raise ValueError("Нужна положительная степень")
        return lag


def wave_inputs(t_s, *, period_s, mark_s, amplitudes, timing, profiles=None):
    """Центрированные изменения по областям, без исходных запасов и закона смеси.

    Время — скаляр либо вектор в секундах. Профили — N × число областей,
    равномерная сетка одного периода без правого конца. Нормировка задаётся
    всем профилем, поэтому не зависит от того, какие моменты запросили.
    """
    t = np.asarray(t_s, dtype=float)
    if t.ndim > 1 or not t.size or not np.isfinite(t).all():
        raise ValueError("Требуется конечное время")
    period, mark = _clock(period_s, mark_s)
    a = _finite(amplitudes, 1, "амплитуды")
    lag = timing.seconds(period)
    if lag.shape != a.shape or np.any(a < 0):
        raise ValueError("Каждой задержке нужна неотрицательная амплитуда")
    if profiles is None:
        x = (1 - np.cos(2 * np.pi * np.arange(80) / 80)) / 2
        profiles = np.broadcast_to(x[:, None], (len(x), len(a)))
    u = _finite(profiles, 2, "профили")
    if u.shape[1] != len(a) or len(u) < 3 or np.any(u < 0):
        raise ValueError("Для каждой области нужен неотрицательный профиль")
    span = np.ptp(u, axis=0)
    if np.any((span == 0) & (a > 0)):
        raise ValueError("Ненулевая амплитуда при постоянном профиле")
    v = (u - u.min(axis=0)) / np.where(span > 0, span, 1.)
    v = v ** timing.gamma
    # У переменного профиля минимум равен 0, максимум 1 при любом γ > 0.
    g = v - v.mean(axis=0)
    phase = np.remainder((t[..., None] - mark - lag) / period, 1.0)
    if not np.isfinite(phase).all():
        raise ValueError("Не удалось вычислить фазу")
    pos = phase * len(g)
    i = np.floor(pos).astype(int)
    w = pos - i
    j = np.arange(len(a))
    return a * ((1 - w) * g[i % len(g), j] + w * g[(i + 1) % len(g), j])


def profiles_from_flow(columns):
    """Читает в памяти три запаса из Cycle.columns() с двумя концами периода."""
    t = _finite(columns["time_s"], 1, "время гидравлической модели")
    if len(t) < 4 or t[0] != 0 or t[-1] <= 0 or np.any(np.diff(t) <= 0):
        raise ValueError("Нужен один полный цикл от нуля до T")
    if not np.allclose(t, np.linspace(0, t[-1], len(t)), atol=1e-12, rtol=0):
        raise ValueError("Требуется равномерная сетка")
    stocks = np.column_stack([_finite(columns[f"B_{k}_ml"], 1, k) for k in SOURCES])
    if len(stocks) != len(t) or np.any(stocks <= 0):
        raise ValueError("Нужны положительные запасы в мл на той же сетке")
    if np.max(np.abs(stocks[-1] - stocks[0])) > 1e-7:
        raise ValueError("Периодичность запасов не подтверждена")
    return float(t[-1]), stocks[:-1].copy()


@dataclass(frozen=True)
class Layout:
    """Известные условия. Строки оператора соответствуют каналам."""

    period_s: float
    mark_s: float
    n: int
    operator: np.ndarray
    profiles: np.ndarray | None = None

    def __post_init__(self):
        _clock(self.period_s, self.mark_s)
        if not isinstance(self.n, (int, np.integer)) or self.n < 3:
            raise ValueError("Нужны хотя бы три отсчёта")
        op = _finite(self.operator, 2, "оператор")
        if op.shape[1] != len(SOURCES):
            raise ValueError("Порядок столбцов — лёгкие, мягкие ткани, жир")
        object.__setattr__(self, "operator", op.copy())

    def design(self, timing):
        """Матрица (канал × время) × источник, среднее снято внутри канала."""
        t = np.arange(self.n) * (self.period_s / self.n)
        g = wave_inputs(t, period_s=self.period_s, mark_s=self.mark_s,
                        amplitudes=np.ones(len(SOURCES)), timing=timing, profiles=self.profiles)
        g = g - g.mean(axis=0)
        x = self.operator[:, None, :] * g[None, :, :]
        return _finite(x.reshape(-1, len(SOURCES)), 2, "матрица")


@dataclass(frozen=True)
class Beat:
    subject: str
    session: str
    number: int
    layout: Layout
    signal: np.ndarray  # канал × время

    def __post_init__(self):
        if not self.subject or not self.session or not isinstance(self.number, int):
            raise ValueError("Не заданы участник, сеанс или номер цикла")
        y = _finite(self.signal, 2, "сигнал")
        if y.shape != (len(self.layout.operator), self.layout.n):
            raise ValueError("Число каналов или отсчётов не совпадает с заданным")
        object.__setattr__(self, "signal", y.copy())

    def channels(self, indices):
        return replace(self, layout=replace(self.layout, operator=self.layout.operator[indices]),
                       signal=self.signal[indices])

    def pulse(self):
        return (self.signal - self.signal.mean(axis=1, keepdims=True)).ravel()


@dataclass(frozen=True)
class Split:
    visible: Beat
    hidden: Beat
    repeat: Beat
    external: Beat


def split(first, repeat, external, *, hidden):
    """Откладывает один канал, следующий цикл и другого участника до подбора."""
    if (first.subject, first.session, first.number + 1) != (
            repeat.subject, repeat.session, repeat.number):
        raise ValueError("Нужен следующий цикл того же участника в том же сеансе")
    if external.subject == first.subject:
        raise ValueError("Для внешней проверки нужен другой участник")
    n = len(first.layout.operator)
    if n < 2 or not isinstance(hidden, int) or not 0 <= hidden < n:
        raise ValueError("Нужны открытый и скрытый каналы")
    return Split(first.channels([i for i in range(n) if i != hidden]),
                 first.channels([hidden]), repeat, external)


def rms(x):
    a = _finite(x, 1, "невязка")
    return float(np.linalg.norm(a) / np.sqrt(a.size))


@dataclass(frozen=True)
class Candidate:
    timing: Timing
    amplitudes: np.ndarray
    error: float
    rank: int
    singular_min: float
    boundary: tuple[int, ...]

    def predict(self, layout):
        """Прогноз не принимает сигналы для проверки."""
        return (layout.design(self.timing) @ self.amplitudes).reshape(-1, layout.n)

    def error_on(self, beat):
        return rms(self.predict(beat.layout).ravel() - beat.pulse())


@dataclass(frozen=True)
class Fit:
    train: Beat
    lower: np.ndarray
    upper: np.ndarray
    candidates: tuple[Candidate, ...]

    @property
    def best(self):
        minimum = min(row.error for row in self.candidates)
        # При равенстве с точностью вычислений сохраняем порядок протокола.
        return next(row for row in self.candidates if row.error <= minimum + _ROUNDOFF)

    def accepted(self, tolerance):
        eps = float(_finite(tolerance, 0, "допуск"))
        if eps < 0:
            raise ValueError("Отрицательный допуск")
        return tuple(row for row in self.candidates if row.error <= eps + _ROUNDOFF)


def fit(visible, timings, *, lower=(0., 0., 0.), upper=(1., 1., 1.)):
    """Профиль ограниченного МНК по заранее заданным сочетаниям задержек и формы."""
    lo, hi = _finite(lower, 1, "нижние границы"), _finite(upper, 1, "верхние границы")
    if lo.shape != (len(SOURCES),) or hi.shape != lo.shape or np.any(lo < 0) or np.any(lo >= hi):
        raise ValueError("Нужны три интервала с 0 ≤ нижняя граница < верхней")
    y = visible.pulse()
    rows = []
    for timing in timings:
        x = visible.layout.design(timing)
        result = lsq_linear(x, y, bounds=(lo, hi), method="bvls", tol=1e-12)
        if not result.success or not np.isfinite(result.x).all():
            raise ArithmeticError("Не удалось решить ограниченную задачу")
        a = result.x
        boundary = np.flatnonzero(np.minimum(a - lo, hi - a) <= 1e-9)
        singular = np.linalg.svd(x / np.sqrt(len(y)), compute_uv=False)
        rank = np.count_nonzero(singular > singular[0] * np.finfo(float).eps * max(x.shape))
        rows.append(Candidate(timing, a, rms(x @ a - y), int(rank),
                              float(singular[-1]), tuple(map(int, boundary))))
    if not rows:
        raise ValueError("Нет вариантов задержек и показателя степени")
    return Fit(visible, lo.copy(), hi.copy(), tuple(rows))


@dataclass(frozen=True)
class Extrema:
    # Строки — сначала три амплитуды, затем отсчёты прогноза по каналам.
    low: np.ndarray
    high: np.ndarray
    at_low: np.ndarray
    at_high: np.ndarray


def _extrema(x, y, lo, hi, eps, directions):
    """Границы линейных функций на пересечении параллелепипеда и ||Xa−y|| ≤ eps.

    Матрица и y уже поделены на sqrt(N). На каждой грани ищем точки касания
    эллипсоида с опорными плоскостями. Если функция меняется вдоль ядра,
    экстремум возможен только на грани меньшей размерности.
    """
    k, p = directions.shape
    low, high = np.full(k, np.inf), np.full(k, -np.inf)
    at_low, at_high = np.empty((k, p)), np.empty((k, p))
    # Ортогональное сжатие сохраняет норму невязки и её постоянный остаток.
    r = np.linalg.qr(np.column_stack((x, y)), mode="r")
    m, b = r[:, :-1], r[:, -1]
    for face in product((-1, 0, 1), repeat=p):
        free = np.asarray(face) == 0
        center = np.choose(np.asarray(face) + 1, (lo, np.zeros(p), hi))
        shift = np.zeros((k, p))
        if free.any():
            u, s, vt = np.linalg.svd(m[:, free], full_matrices=False)
            keep = s > s[0] * np.finfo(float).eps * max(x.shape)
            axes = vt[keep].T / s[keep]
            center[free] = axes @ (u[:, keep].T @ (b - m @ center))
            d = directions[:, free] @ axes
            lengths = np.linalg.norm(d, axis=1, keepdims=True)
            unit = np.divide(d, lengths, out=np.zeros_like(d), where=lengths > 0)
            shift[:, free] = unit @ axes.T
        residual = np.linalg.norm(m @ center - b)
        if residual > eps + _ROUNDOFF:
            continue
        radius = np.sqrt(max(0., (eps - residual) * (eps + residual)))
        for sign in (-1, 1):
            points = center + sign * radius * shift
            valid = np.all((points >= lo - _ROUNDOFF) & (points <= hi + _ROUNDOFF), axis=1)
            points = np.clip(points, lo, hi)  # Только округление у самой границы.
            values = np.einsum("ij,ij->i", directions, points)
            smaller, larger = valid & (values < low), valid & (values > high)
            low[smaller], at_low[smaller] = values[smaller], points[smaller]
            high[larger], at_high[larger] = values[larger], points[larger]
    if not np.isfinite([low, high]).all():
        raise ArithmeticError("Не все границы найдены")
    # Подстановка в исходные уравнения, включая каждую точку прогноза.
    for a in (at_low, at_high):
        if np.max(np.linalg.norm(x @ a.T - y[:, None], axis=0)) > eps + 1e-10:
            raise ArithmeticError("Крайнее решение не прошло подстановку")
    return Extrema(low, high, at_low, at_high)


def ranges(result, layout, tolerance):
    """Возвращает пары (вариант времени, экстремумы). Пустой кортеж означает отказ."""
    accepted = result.accepted(tolerance)
    y = result.train.pulse()
    scale = np.sqrt(len(y))
    rows = []
    for row in accepted:
        x = result.train.layout.design(row.timing)
        directions = np.vstack((np.eye(x.shape[1]), layout.design(row.timing)))
        limits = _extrema(x / scale, y / scale, result.lower, result.upper,
                          tolerance, directions)
        rows.append((row.timing, limits))
    return tuple(rows)
