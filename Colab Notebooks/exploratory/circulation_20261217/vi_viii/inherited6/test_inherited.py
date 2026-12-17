"""Проверки отрицательных исходов и чтения уже принятых входов. Без вызова MATLAB."""
from copy import deepcopy
from pathlib import Path
import pytest
from inherited6.source6 import original_registry, p, target, VI
from inherited6.inherit import np, embedding, volumes, stiffness, loadmat
from inherited6.replay import request6, receipt


def simplex():
    old = np.vstack((np.zeros((1, 3)), np.eye(3)))
    new = np.vstack((old, (old[0]+old[1])/2))
    return old, np.array([[0, 1, 2, 3]]), new, np.array([[0, 4, 2, 3], [4, 1, 2, 3]]), np.array([0, 0])


def test_linear_pullback():
    x0, e0, x, e, parent = simplex()
    P, qc = embedding(x0, e0, x, e, parent)
    assert qc["support_counts"] == [0, 0, 1, 0, 0]
    np.testing.assert_array_equal(P.toarray()[-1], [.5, .5, 0., 0.])
    np.testing.assert_allclose(volumes(x0, e0), np.bincount(parent, volumes(x, e)))
    coarse = stiffness(x0, e0, np.array([.5]))
    inherited = stiffness(x, e, np.array([.5, .5]))
    fresh = stiffness(x, e, np.array([.25, .75]))
    np.testing.assert_allclose((P.T @ inherited @ P).toarray(), coarse.toarray(), atol=1e-14)
    # При том же суммарном объёме локальное распределение может менять матрицу.
    assert abs((fresh-inherited).data).max() > 0
    np.testing.assert_allclose((P.T @ fresh @ P).toarray(), coarse.toarray(), atol=1e-14)


def test_parent_and_reversed():
    x0, e0, x, e, parents = simplex()
    with pytest.raises(ValueError, match="coverage"):
        embedding(x0, e0, x, e, parents+1)
    with pytest.raises(ValueError, match="orphan_node"):
        embedding(x0, e0, x, e0, parents[:1])
    with pytest.raises(ValueError, match="oriented"):
        volumes(x, e[:, [0, 2, 1, 3]])
    x[-1, 0] = 1.01
    with pytest.raises(ValueError, match="outside_parent"):
        embedding(x0, e0, x, e, parents)


def test_conflicting_support():
    x0, e0, x, e, _ = simplex()
    x0 = np.vstack((x0, [0., 0., -1.]))
    # Общий узел середины ребра 0–1 приписан также элементу без вершины 1.
    x = np.vstack((x0, x[-1]))
    e0 = np.vstack((e0, [0, 2, 3, 4]))
    e = np.array([[0, 5, 2, 3], [5, 1, 2, 3], [0, 5, 4, 3]])
    with pytest.raises(ValueError, match="inconsistent_parent"):
        embedding(x0, e0, x, e, np.array([0, 0, 1]))


def test_wrong_owner_vertex():
    x0, e0, x, e, parents = simplex()
    x[1, 2] += 1.e-6
    with pytest.raises(ValueError, match="parent_vertices"):
        embedding(x0, e0, x, e, parents)


def sample(name):
    if not (VI / "electric/private/runs").exists():
        pytest.skip("Нужны локальные данные VI")
    folder, proof = original_registry()
    return p.pinned(folder / name / "request.json", proof["packets"][name]["input"])


@pytest.mark.parametrize("name", [
    "U1_M_T4_R100_R1_L2_nearest_Q4096",
    "U1_M_T4_R100_R1_L1_nearest_Q4096",
    "U1_M_T4_R100_R1_L2_nearest_Q1024",
    "U1_M_A_T4_R200_R2_L2_soft_Q4096",
])
def test_real_replay(name):
    original = sample(name)
    level = original["level"]
    snapshot = deepcopy(original)
    if not (target(level)/"parts.mat").exists():
        pytest.skip("Нет наследованных долей")
    result = request6(original)
    assert original == snapshot
    assert {k for k in result if result[k] != snapshot[k]} == {"id", "files"}
    assert {k for k in result["files"] if result["files"][k] != snapshot["files"][k]} == {"parts"}
    assert result["id"] == p.digest({k: v for k, v in result.items() if k != "id"})
    meta = receipt(level)
    mat = result["files"]["parts"]
    assert Path(mat["path"]) == target(level)/"parts.mat" and mat["sha"] == meta["parts_sha"]
    heart = loadmat(mat["path"], variable_names=["k8"])["k8"].tocsc()
    before = loadmat(original["files"]["parts"]["path"], variable_names=["k8"])["k8"].tocsc()
    assert heart.shape == (result["nodes"],)*2 and not (heart != before).nnz
    with pytest.raises(ValueError, match="unverified_VI"):
        request6(result)


@pytest.mark.parametrize("key, value", [
    ("study", "VII"), ("confirmed", False), ("frequency", 50000), ("subject", "U2")])
def test_scope(key, value):
    with pytest.raises(ValueError, match="scope"):
        request6(dict(sample("U1_M_T4_R100_R1_L1_nearest_Q4096"), **{key: value}))


def test_changed_input_rehash():
    r = sample("U1_M_T4_R100_R1_L2_nearest_Q4096")
    r["files"]["pads"]["sha"] = "0"*64
    with pytest.raises(ValueError, match="request_id"):
        request6(r)
    r.pop("id")
    r["id"] = p.digest(r)
    with pytest.raises(ValueError, match="unverified_VI"):
        request6(r)
