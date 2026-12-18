"""Проверка на синтетических ячейках VI. Запись файлов не требуется."""
import numpy as np

from .bridge import CHAMBERS, cycle, from_counts, p, transfer

CASE = "main_140_70"
ASSUMPTIONS = dict(assume_disjoint=True, assume_uniform_arm=True)


def fixture(pulse, points=4096):
    # runner7/test_runner7.py, fixture. Одинаковые блоки по 64 мл.
    cell_ml = 64.
    original = np.array([.25, .125, .125, .5, 0.])
    c = sum(pulse.B_ml[:, p.flow.EXPORT.index(k)] for k in CHAMBERS)
    n = int(c.max() // (cell_ml * original[3])) + 1
    region = dict(volume=np.full(n, cell_ml), original=np.tile(original, (n, 1)),
                  elem=np.arange(1, 4*n + 1).reshape(n, 4))
    lung, soft, fat, arm = p.W
    parts = np.array([arm/4]*4 + [soft, lung, cell_ml*n*original[2],
                                  cell_ml*n*original[3], fat])
    # Только тест постоянного остатка. В transfer наружная маска задаётся извне.
    ticks = np.rint((c - c[0]) * points / cell_ml).astype(int)

    def frames():
        for t, change in zip(pulse.time_s, ticks, strict=True):
            quotient, rest = divmod(change, n)
            step = quotient + (np.arange(n) < rest)
            counts = np.tile((original * points).astype(int), (n, 2, 1))
            counts[:, :, 3] += step[:, None]
            counts[:, :, 0] -= step[:, None]
            if counts.min() < 0:
                raise ValueError("маска вышла за область теста")
            yield dict(time_s=t, counts=counts.astype(np.uint16), bone=0, outside=0,
                       ml=parts[7] + change * cell_ml / points)

    return dict(parts_ml=parts, region=region, frames=frames(), zones=np.zeros(n, int),
                points=points, policy="soft")


def example():
    x = cycle(CASE)
    masks = from_counts(**fixture(x))
    out = transfer(x, masks, **ASSUMPTIONS)
    print("time_ms H_ml residual_ml W5_ml B5_ml f5 rho5_ohm_m copied_f_error_ml")
    for i in (0, int(np.argmin(out.volume_ml[:, 7]))):
        print(*(f"{v:.10f}" for v in (1000*x.time_s[i], out.volume_ml[i, 7],
              out.residual_heart_ml[i], out.volume_ml[i, 4], out.B9_ml[i, 4],
              out.f9[i, 4], out.rho9_ohm_m[i, 4], out.copied_f_error_ml[i, 1])))
    print("samples", len(x.time_s), "total_error_ml", out.info["total_error_ml"],
          "max_H_rounding_ml", p.peak(out.residual_heart_ml - out.residual_heart_ml[0]),
          "max_abs_copied_f_error_ml", p.peak(out.copied_f_error_ml),
          "rho5_range_fixed", np.ptp(x.rho_ohm_m[:, 1]),
          "rho5_range_moving", np.ptp(out.rho9_ohm_m[:, 4]))


if __name__ == "__main__":
    example()
