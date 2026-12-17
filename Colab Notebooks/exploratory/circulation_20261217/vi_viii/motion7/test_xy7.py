"""Проверка новых серий без формирования электрических запросов."""
import pytest
from api7 import PRIVATE, p, prepare7, states
from pair7 import prepare_xy7 as one_radius, read_xy, REJECTED
from xy7 import prepare_xy7, design
from extended7 import load_extended7
from confirm7 import compare


def test_scale():
    assert design(.5) == states("xy")
    assert len({s["key"] for s in design(.25)}) == 9
    for axis in ("x_mm", "y_mm"):
        assert {s[axis] for s in design(.25)} == {0., .25, -.25, .5, -.5}
    for bad in (0, -.5, .125, 1, None):
        with pytest.raises(ValueError, match="scale_mm"):
            design(bad)


@pytest.mark.parametrize("anchor", ["U1_R1", "U1_R2"])
@pytest.mark.parametrize("points", p.POINTS)
def test_independent_inputs(anchor, points):
    if not (PRIVATE / "expanded" / anchor / "expanded.json").exists():
        pytest.skip("Нужны дополнительные входы У1")
    rows = list(compare(anchor, points))
    assert len(rows) == 9 and sum(s["shared_sha"] for s in rows) == 5
    assert max(r["max_error_mm"] for r in rows) < .002
    for level in (1, 2):
        args = anchor, level, "all", points
        with pytest.raises(ValueError, match="incomplete_block"):
            prepare7(*args, "xy")
        with pytest.raises(ValueError, match="incomplete_block"):
            prepare_xy7(*args, scale_mm=.5)
        held = read_xy(*args)
        assert held["status"] == "hold" and set(held["reasons"]) == set(REJECTED[anchor])
        subset = one_radius(*args)
        assert len(subset["steps"]) == 5
        small = prepare_xy7(*args, scale_mm=.25)
        big = load_extended7(*args)
        assert len(big["steps"]) == len(small["steps"]) == 9
        assert small["region"]["sha"] != big["region"]["sha"]
        assert big["status"] == "hold" and big["reasons"] and "reasons" not in small
        assert max(abs(s["x_mm"]) for s in small["steps"]) == .5
        assert max(abs(s["x_mm"]) for s in big["steps"]) == 1.


def test_full_size_other_anchor():
    if not (PRIVATE / "U2_R1/xy.json").exists():
        pytest.skip("Нужен исходный пакет У2")
    packet = prepare_xy7("U2_R1", 2, "central", 4096, scale_mm=.5)
    assert packet["scale_mm"] == .5 and len(packet["steps"]) == 9
    assert max(abs(s["x_mm"]) for s in packet["steps"]) == 1.
