"""Проверки геометрии. Вычислений поля и полномочий на запуск здесь нет."""
from itertools import product

import pytest
from api7 import (p, HERE, PRIVATE, BLOCKS, states, grid6, prepare7, validate_counts, np)
from geometry7 import clear, hits, integral, probes, extra_cells, m, d


def test_pins():
    for line in (HERE / "pilot.sha256").read_text(encoding="ascii").splitlines():
        stamp, name = line.split()
        assert p.sha(HERE / name) == stamp


def test_design():
    assert [len(states(b)) for b in BLOCKS] == [15, 9, 13, 5]
    expected = set(product((0., -6., 6.), (0., -.25, .25, -.5, .5)))
    assert {(s["dh_ml"], s["z_mm"]) for s in states("z6")} == expected
    assert len({s["key"] for block in BLOCKS for s in states(block)}) == 39
    for block in BLOCKS:
        assert states(block)[0] == states("z6")[0]
        for spec in states(block):
            matrix, shift = probes(spec, 600.)
            assert np.linalg.det(matrix)*600 == pytest.approx(600+spec["dh_ml"], abs=1.e-10)
            np.testing.assert_array_equal(shift, [spec[f"{ax}_mm"] for ax in "xyz"])
            if block == "rot":
                np.testing.assert_allclose(matrix @ matrix.T, np.eye(3), atol=1.e-12)
            if block == "deform":
                assert np.log(matrix[2, 2]) == pytest.approx(spec["log_strain"])


def test_lps_signs_and_inverse():
    unit = np.eye(3)
    for axis, key in enumerate("xyz"):
        pos, neg = [next(s for s in states("rot") if s[f"r{key}_rad"] == h)
                    for h in (.01, -.01)]
        right, _ = probes(pos, 611.)
        left, _ = probes(neg, 611.)
        np.testing.assert_allclose(right @ left, unit, atol=1.e-15)
        assert right[(axis+2) % 3, (axis+1) % 3] == pytest.approx(np.sin(.01))
    for block in ("xy", "rot", "deform"):
        for spec in states(block)[1:]:
            field, = [k for k in spec if k != "key" and spec[k]]
            assert any(r[field] == -spec[field] for r in states(block))


@pytest.mark.parametrize("args", [
    ("U3_R1", 2, "all", 4096, "z6"), ("U1_R1", 1, "central", 1024, "z6"),
    ("U2_R2", 2, "all", 4096, "xy"), ("U1_R1", True, "all", 4096, "z6"),
    ("U1_R1", 2, "all", 512, "z6"), ("U1_R2", 2, "all", 4096, "../z6")])
def test_bad_request(args):
    with pytest.raises(ValueError):
        prepare7(*args)


def test_only_accepted_grids():
    for g in ("central", "lateral"):
        assert grid6("U2_R2", 2, g, 1024)["group"] == g
    assert grid6("U3_static", 1, "all", 4096)["children"] == "198"


def test_integer_partition_and_bone():
    counts = np.array([[[0, 0, 2048, 2048, 0]]*2], np.uint16)
    region = {"volume": np.array([1.5]), "original": counts[:, 0]/4096}
    assert validate_counts(counts, region, 4096) == .75
    with pytest.raises(ValueError, match="counts_layout"):
        validate_counts(counts.astype(float), region, 4096)
    with pytest.raises(ValueError, match="partition"):
        validate_counts(counts, region, 1024)
    bad = counts.copy()
    bad[0, 1, [0, 3]] = [1, 2047]
    with pytest.raises(ValueError, match="policy_heart"):
        validate_counts(bad, region, 4096)
    bad[0, :, :] = [1, 0, 2047, 2048, 0]
    with pytest.raises(ValueError, match="bone_VI"):
        validate_counts(bad, region, 4096)
    with pytest.raises(ValueError, match="changed_bone"):
        validate_counts(counts//4, region, 1024, np.array([511]))


def test_integral_clipped_boxes():
    rng = np.random.default_rng(42)
    a = rng.integers(0, 2, (11, 6, 9))
    lo, hi = np.sort(rng.integers(-7, 16, (2, 160, 3)), axis=0)
    cells = np.argwhere(a)
    expected = [np.sum(np.all((cells >= u) & (cells <= v), axis=1))
                for u, v in zip(lo, hi, strict=True)]
    np.testing.assert_array_equal(hits(integral(a), lo, hi), expected)


@pytest.mark.parametrize("label,reason", [(m.BONE, "possible_bone"), (m.OUT, "possible_outside")])
def test_voxel_overlap_rotated(label, reason):
    labels = np.zeros((12, 12, 12), dtype=np.uint8)
    mask = integral(np.ones((1, 1, 1), dtype=np.uint8))
    t = np.eye(4)
    t[:3, :3], _ = probes(states("rot")[1], 600.)
    origin = np.zeros((1, 3))
    with pytest.raises(ValueError, match="outside_CT"):
        clear(mask, t, labels, origin)
    t[:3, 3] = 4
    labels[6, 4, 4] = label
    assert clear(mask, t, labels, origin) == 0
    labels[4, 4, 4] = label
    with pytest.raises(ValueError, match=reason):
        clear(mask, t, labels, origin)


def test_extra_coverage():
    tetra = np.vstack([np.zeros((1, 3)), np.eye(3)])
    mesh = dict(nodes_mm=np.vstack([tetra, tetra+2, tetra+8]),
                elems=np.arange(1, 13).reshape(3, 4), parent=np.array([1, 2, 3]))
    box = (-np.ones(3), np.full(3, 4.), np.eye(3), np.full(3, 4.))
    for region in [dict(parent=np.array([1])), dict(child=np.array([1]))]:
        np.testing.assert_array_equal(extra_cells(mesh, region, box), [tetra+2])


@pytest.mark.skipif(not (PRIVATE / "occupancy7.dll").exists(), reason="Нужна локальная сборка")
def test_independent_sampler():
    from geometry7 import library
    lib, _ = library()
    weights = d.sobol()
    xyz = d.array([[[0, 0, 0], [3, 0, 0], [0, 3, 0], [0, 0, 3]]])
    ijk = np.floor(weights @ xyz[0] + .5).astype(int).T
    original = np.indices((4, 4, 4)).sum(0).astype(np.uint8) % 6
    near = original.copy()
    near[near == 3] = 4
    shape = d.array(original.shape, np.int32)
    lookup = np.zeros((1, 4096), np.uint8)
    atlas = np.zeros((1, 2, 2, 6), np.int32)
    d.invoke(lib.atlas, xyz, weights, original, near, shape, lookup, atlas)
    mask = d.array(np.indices((4, 4, 4))[0] <= 1, np.uint8)
    out = np.zeros((1, 2, 11))
    d.invoke(lib.sample, xyz, weights, mask, shape, lookup, xyz, out)
    for j, q in enumerate(p.POINTS):
        selection = tuple(ijk[:, :q])
        valid = mask[selection] == 1
        for pol, field in enumerate((original, near)):
            tissue = field[selection]
            np.testing.assert_array_equal(atlas[0, :j+1, pol].sum(0), np.bincount(tissue, minlength=6))
            tags = np.bincount(tissue[valid], minlength=6)
            values = out[0, :j+1].sum(0)
            np.testing.assert_array_equal(values[3*pol:3*pol+3], [tags[0]+tags[3], tags[1], tags[4]])
            np.testing.assert_array_equal(values[6:8], [tags[2], tags[5]])


@pytest.mark.parametrize("anchor", ["U1_R1", "U1_R2"])
def test_real_pilot(anchor):
    if not (PRIVATE / anchor / "z6.json").exists():
        pytest.skip("Нужен пакет У1")
    packet = prepare7(anchor, 2, "all", 4096, "z6")
    assert len(packet["steps"]) == 15
    assert packet["steps"][0]["actual_ml"] == 0
    assert max(abs(v["actual_ml"]-v["dh_ml"]) for v in packet["steps"]) < .018


def test_rejected_receipt(monkeypatch):
    if not (PRIVATE / "U1_R1/z6.json").exists():
        pytest.skip("Нужен пакет У1")
    note = p.read(PRIVATE / "U1_R1/z6.json")
    monkeypatch.setattr(p, "read", lambda _: note)
    note["payload"]["steps"].pop()
    with pytest.raises(ValueError, match="manifest_sha"):
        prepare7("U1_R1", 2, "all", 4096, "z6")
    note["sha"] = p.digest(note["payload"])
    with pytest.raises(ValueError, match="incomplete_block"):
        prepare7("U1_R1", 2, "all", 4096, "z6")
