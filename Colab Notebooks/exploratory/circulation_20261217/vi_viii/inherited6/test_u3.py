"""ЭС3.4. Проверки без решения поля."""
from copy import deepcopy
import pytest
from inherited6.u3 import request6, original7, receipt, ROOT, grid
from inherited6.u3_check import SHA, transitions
from inherited6.source6 import original_registry, p
from inherited6.inherit import np, loadmat


def test_transfer():
    a = np.array([[-.25, 0, 0, 0, .25], [.5, 0, -.5, 0, 0]])
    code, volume = transitions(a, np.array([2., 4.]))
    assert code.tolist() == [4, 10] and volume.tolist() == [.5, 2.]
    a[0] = [-.25, 0, .125, 0, .125]
    with pytest.raises(ValueError, match="ambiguous"):
        transitions(a, np.ones(2))


local = pytest.mark.skipif(not (ROOT / "receipt.json").exists(), reason="Нужны локальные MAT У3")


@local
@pytest.mark.parametrize("policy", p.POLICIES)
@pytest.mark.parametrize("points", p.POINTS)
def test_direct(policy, points):
    original = original7(policy, points)
    snapshot = deepcopy(original)
    result = request6(original)
    assert original == snapshot and result["id"] != original["id"]
    assert result["id"] == p.digest({k: v for k, v in result.items() if k != "id"})
    assert [k for k in result["files"] if result["files"][k] != original["files"][k]] == ["parts"]
    assert all(result[k] == original[k] for k in result if k not in ("id", "files"))
    assert result["files"]["parts"]["sha"] == receipt()["sha"]
    with pytest.raises(ValueError, match="verified_007"):
        request6(result)


@local
def test_rejections():
    home, registry = original_registry()
    for key in ("U3_P_2026-10-22_unmarked_007_static_L2_nearest_Q4096_passive",
                "U3_P_2026-10-22_unmarked_007_static_L1_nearest_Q4096"):
        bad = p.pinned(home / key / "request.json", registry["packets"][key]["input"])
        with pytest.raises(ValueError, match="U3_007_direct"):
            request6(bad)
    changed = original7()
    changed["ports"][0][0] = -1
    changed.pop("id")
    changed["id"] = p.digest(changed)
    with pytest.raises(ValueError, match="verified_007"):
        request6(changed)


@local
def test_heart():
    assert p.sha(ROOT / "receipt.json") == SHA
    report = receipt()
    assert report["report"]["heart_cells"] == 27695
    assert report["report"]["changed_per_tissue"] == [590457, 0, 243, 0, 590214]
    old = loadmat(grid(2)[1]["parts"], variable_names=["k8"])["k8"].tocsc()
    new = loadmat(ROOT / "parts.mat", variable_names=["k8"])["k8"].tocsc()
    assert not (old != new).nnz
    assert max(r["galerkin"] for r in report["errors"]) < 1.e-10
