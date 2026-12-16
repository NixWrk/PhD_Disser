"""Сопоставление трёх опубликованных примеров. Оси времени не объединяются."""
import argparse
import csv
from html import escape
from pathlib import Path

HERE = Path(__file__).resolve().parent


def read(name):
    with (HERE / name).open(encoding="utf-8", newline="") as src:
        return list(csv.DictReader(src))


def draw():
    base = read("curves.csv")
    samples = [[r for r in base if r["source"] == key] for key in ("U09", "K13")] + [read("curve_ms.csv")]
    panels = [
        ("Ugander и соавт., 2009", "Здоровый участник  ·  рис. 3", "10.1186/1532-429X-11-42"),
        ("Kanski и соавт., 2013", "Пример у пациента  ·  рис. 3", "10.1186/1532-429X-15-86"),
        ("Wieslander и соавт., 2019", "Здоровый участник  ·  рис. 1", "10.1186/s12968-019-0577-9")]
    blue, red, green, ink, muted = "#125497", "#ad420a", "#006e64", "#172b40", "#465972"
    svg = ['<svg xmlns="http://www.w3.org/2000/svg" width="1260" height="800" viewBox="0 0 1260 800">',
           '<title>Потоки и изменение объёма крови в лёгких в течение одного сердечного цикла</title>',
           '<rect width="1260" height="800" fill="#ffffff"/>',
           '<g font-family="DejaVu Sans, Arial, sans-serif">']

    def label(x, y, msg, size=15, color=ink, align="start", bold=400):
        svg.append(f'<text x="{x}" y="{y}" text-anchor="{align}" font-size="{size}" '
                   f'font-weight="{bold}" fill="{color}">{escape(str(msg))}</text>')

    def line(x1, y1, x2, y2, color, width=1):
        svg.append(f'<path d="M{x1:.2f} {y1:.2f} L{x2:.2f} {y2:.2f}" stroke="{color}" stroke-width="{width}"/>')

    label(32, 40, "Потоки и изменение объёма крови в обоих лёгких", 25, ink, bold=700)
    label(32, 69, "Три отдельных примера из публикаций. Каждая кривая построена по 35 точкам рисунка.", 17, muted)
    for x, color, name in [(32, blue, "Приток по лёгочному стволу"), (370, red, "Суммарный отток по венам"),
                           (714, green, "Накопленное изменение объёма")]:
        line(x, 101, x+28, 101, color, 3)
        label(x+38, 106, name, 15, color)
    label(32, 199, "Расход, мл/с", 16, ink, bold=700)
    label(32, 455, "Изменение объёма, мл", 16, ink, bold=700)
    for col, (title, subtitle, doi) in enumerate(panels):
        rows = samples[col]
        x0, width = 82 + 409*col, 336
        label(x0+width/2, 145, title, 17, ink, "middle", 700)
        label(x0+width/2, 167, subtitle, 14, muted, "middle")
        for bottom, top, lo, hi, ticks, keys in [
            (387, 217, -100, 600, (-100, 0, 200, 400, 600),
             [("A_ml_s", blue), ("C_ml_s" if col == 2 else "B_ml_s", red)]),
            (644, 475, -10, 60, (-10, 0, 20, 40, 60), [("G_ml" if col == 2 else "D_ml", green)])]:
            ms = col == 2 and bottom == 644
            xx = [float(r["G_time_ms"] if ms else r["frame"]) for r in rows]

            def x(value):
                return x0 + width*(value-xx[0])/(xx[-1]-xx[0])

            def y(value):
                return bottom - (bottom-top)*(value-lo)/(hi-lo)

            for mark in ticks:
                line(x0, y(mark), x0+width, y(mark), "#8193a6" if mark == 0 else "#d7dfe7")
                label(x0-10, y(mark)+5, mark, 13, muted, "end")
            marks = (0, 300, 600, 900, 1200) if ms else (1, 5, 10, 15, 20, 25, 30, 35)
            for mark in marks:
                label(x(mark), bottom+18, mark, 12, muted, "middle")
            label(x0+width/2, bottom+37, "Время от первой точки G, мс" if ms else "Номер точки",
                  14, muted, "middle")
            for key, color in keys:
                xy = [(x(t), y(float(r[key]))) for t, r in zip(xx, rows)]
                data = " ".join(f"{a:.2f},{b:.2f}" for a,b in xy)
                svg.append(f'<polyline points="{data}" fill="none" stroke="{color}" stroke-width="2.2"/>')
                for a, b in xy:
                    svg.append(f'<circle cx="{a:.2f}" cy="{b:.2f}" r="2.35" fill="{color}"/>')
        label(x0+width/2, 714, doi + ("   CC BY 4.0" if col == 2 else "   CC BY 2.0"), 13, muted, "middle")
    line(32, 735, 1228, 735, "#d7dfe7")
    label(32, 761, "Шкала времени в мс дана только для нижнего правого графика. Совпадение начала этой шкалы с R не установлено.", 15)
    label(32, 785, "Перестроено по статьям с указанных DOI. Показаны изменения относительно условного нуля, без коррекции дрейфа.", 14, muted)
    return "\n".join(svg + ["</g></svg>"]) + "\n"


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--create", action="store_true")
    args = cli.parse_args()
    file = HERE / "curves.svg"
    text = draw()
    if args.create and not file.exists():
        with file.open("x", encoding="utf-8", newline="") as out:
            out.write(text)
    if file.read_text(encoding="utf-8") != text:
        raise ValueError("График изменён")
