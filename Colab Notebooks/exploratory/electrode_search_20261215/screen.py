"""Count labelled four-terminal arrangements, before any anatomy or FEM filter."""
from argparse import ArgumentParser
from collections import Counter
import csv
from io import StringIO
from itertools import combinations
from math import comb
from pathlib import Path

HERE = Path(__file__).resolve().parent


def canonical(a, b, c, d):
    if len({a, b, c, d}) != 4:
        raise ValueError("the two pairs must be disjoint")
    # Keep the canonical polarity, record sign separately when reading a real lead.
    return tuple(sorted((tuple(sorted((a, b))), tuple(sorted((c, d))))))


def layouts(n):
    for a, b, c, d in combinations(range(n), 4):
        yield (a, b), (c, d)
        yield (a, c), (b, d)
        yield (a, d), (b, c)


def group(lead):
    pts = lead[0] + lead[1]
    levels = {x // 12 for x in pts}
    arcs = {x % 12 for x in pts}
    if arcs <= {0, 1, 2, 3}:
        zone = "anterior_left"
    elif arcs <= {0, 11, 10, 9}:
        zone = "anterior_right"
    elif arcs <= {0, 1, 2, 3, 9, 10, 11}:
        zone = "anterior_cross"
    elif arcs <= {3, 4, 5, 6, 7, 8, 9}:
        zone = "posterior"
    else:
        zone = "mixed"
    return zone, len(levels)


def formula(n):
    return comb(n, 2) * comb(n - 2, 2) // 2


def counts():
    # A direct independent check for every ordered electrode quadruple on eight sites.
    from itertools import permutations
    small = Counter(canonical(*p) for p in permutations(range(8), 4))
    if set(small) != set(layouts(8)) or set(small.values()) != {8}:
        raise ValueError("polarity/reciprocity")
    seen, groups = set(), Counter()
    for lead in layouts(36):
        if lead != canonical(*lead[0], *lead[1]) or lead in seen:
            raise ValueError("duplicate or noncanonical lead")
        seen.add(lead)
        groups[group(lead)] += 1
    if len(seen) != formula(36) or len(seen) != 3 * comb(36, 4):
        raise ValueError("coverage")
    return groups


def run(write):
    groups = counts()
    buf = StringIO(newline="")
    writer = csv.writer(buf, lineterminator="\n")
    writer.writerow(["zone", "n_levels", "before_anatomical_filter"])
    for key in sorted(groups):
        writer.writerow([*key, groups[key]])
    path = HERE / "screen.csv"
    if write and not path.exists():
        with path.open("x", encoding="utf-8", newline="") as stream:
            stream.write(buf.getvalue())
    if path.read_text(encoding="utf-8") != buf.getvalue():
        raise ValueError("candidate counts changed")
    print(sum(groups.values()), "theoretical leads", len(groups), "groups")
    print("shortlist of 12 plus arms, before feasibility:", [comb(13, j) for j in (1, 2, 3)])


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--write", action="store_true")
    run(cli.parse_args().write)
