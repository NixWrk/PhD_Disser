"""Check the frozen grid run independently of the current identity lookup."""
from grids import (OUT, LEVELS, Path, sources, queue, read, require, sha,
                   folder, verify, series, encode, write)
import grids


def validate_original():
    proof = read(OUT / "source_verification.json")
    original_plan = dict(tasks=[dict(id=folder(s, l).name, subject=s, level=l,
                                    after=[] if l == 1 else [folder(s, 1).name])
                                for s, l in LEVELS],
                         code=proof["code"], contacts=series.ARCHIVE, zones=series.ZONES)
    version = queue.validate_plan(original_plan)
    original = OUT / "queue_mesh" / version
    require(read(original / "plan.json") == original_plan, "original plan")
    for s, before in proof["subjects"].items():
        job, p, leads, contacts_sha = sources(s)
        prep = Path(job["mesh"]).with_name("preparation.local.json")
        current = dict(job=queue.digest(encode(job)), prep=sha(prep), contacts=contacts_sha,
                       mesh=job["mesh_sha"], guides={k:queue.digest(v.tobytes()) for k,v in leads.items()})
        require(before == current, "different local source " + s)
        for file in [p["configuration"]["inputs"]["ct"], *p["configuration"]["inputs"]["masks"].values()]:
            require(sha(file) == p["sources"][file], "CT or mask")
    require(set(proof["subjects"]) == {s for s, _ in LEVELS}, "source scope")
    products = {}
    for s, level in LEVELS:
        d = folder(s, level)
        raw = read(original / d.name / "accepted.json")
        require(raw["id"] == d.name and raw["version"] == version
                and raw["sha256"] == queue.digest(encode(raw["payload"])), "original acceptance")
        info = raw["payload"]
        require(info["code_sha"] == proof["code"] and
                info["prep_sha"] == sources(s)[0]["frac_sha"], "producer or original fractions")
        verify(s, level, info)
        products[d.name] = dict(mesh=info["sha"], ready=sha(d / "ready.json"))
        print(d.name, "matches original mesh, header, inputs and queue", flush=True)
    check = dict(producer=proof["code"], verifier=sha(grids.__file__), queue=version, products=products)
    write(OUT / ("verified_" + check["verifier"] + ".json"), encode(check))
    return check


if __name__ == "__main__":
    validate_original()
