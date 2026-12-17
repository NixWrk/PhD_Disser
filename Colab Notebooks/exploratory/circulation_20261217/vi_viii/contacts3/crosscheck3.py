"""Сверка с готовыми материалами VI. Только чтение, без обращения к расчёту поля."""
from source3 import OUT, HERE, ROLES, read, sha, save, require, close, np, loadmat, csv_out
from hashlib import sha256
from pathlib import Path
import json

VI=HERE.parent


def digest(obj):
    s=json.dumps(obj,sort_keys=True,ensure_ascii=False,allow_nan=False,separators=(",",":"))+"\n"
    return sha256(s.encode()).hexdigest()


def heart(report):
    home=VI/"size/private/U3_static"
    idx=read(home/"index.json")
    folder=home/idx["key"]
    require(sha(folder/"geometry.json")==idx["sha"],"Версия геометрии VI")
    d=read(folder/"geometry.json")
    item=d["info"]
    src=item["static"]
    require(item["anchor"]=="U3_static" and item["phase"]["pct"] is None and src["version"]=="v4"
            and report["mesh_sha"]==src["mesh"] and src["ct"]==report["sha256"]["ct"] and
            src["masks"]=={k:report["sha256"][k] for k in ("body","heart","lung","bone","fat")} and
            d["voxels"]==report["masks"]["mask_voxels"]["heart"] and d["touched_faces"]==0,"Опора VI")
    require(d["region_sha"]==sha(folder/"region.mat"),"Состав области")
    reg=loadmat(folder/"region.mat")
    vol=reg["volume"].ravel()
    require(len(vol)==d["support_count"] and np.all(vol>0),"Тетраэдры")
    rows=[]
    for s in d["steps"]:
        dv=s["step_ml"]
        target=report["heart_ml"]+dv
        close(s["target_ml"],target)
        close(sum(s["exact_ml"]),target,1e-6)
        close(s["scale"]**3*report["heart_ml"],target)
        require(not s["reasons"] and max(s["exact_ml"][2],s["exact_ml"][5])<1e-9,"Кость или выход")
        for z in s["integrations"]:
            points=z["points"]
            require(z["bone"]==z["outside"]==0 and sha(folder/z["file"])==z["sha"],"Доли тканей")
            counts=loadmat(folder/z["file"])["counts"]
            require(counts.shape==(len(vol),2,5) and np.all(counts.sum(2)==points),"Баланс")
            actual=np.einsum("i,ijk->jk",vol,counts/points)
            close(actual,z["tissues_ml"])
            close(actual[:,3],[z["ml"]]*2)
            if dv==0:
                close(actual[0,3],report["fractions"][str(points)]["volume_ml"][3],1e-6)
                if points==4096:
                    for m in (0,1):
                        np.testing.assert_array_equal(counts[:,m,:],reg["original"]*points)
            rows.append(dict(person="U3",step_ml=dv,points=points,target_ml=round(target,8),
                mesh_ml=round(actual[0,3],8),error_ml=round(actual[0,3]-target,8),
                overlap_bone_ml=s["exact_ml"][2],outside_ml=s["exact_ml"][5]))
    require({(s["step_ml"],s["points"]) for s in rows}==
            {(v,p) for v in (0,-3,3,-6,6,-12,12,-24,24) for p in (1024,4096)} and len(rows)==18,"Ряд VI")
    baselines={s["points"]:s["mesh_ml"] for s in rows if s["step_ml"]==0}
    for s in rows:
        step=s["mesh_ml"]-baselines[s["points"]]
        require(np.sign(step)==np.sign(s["step_ml"]),"Знак изменения объёма")
        s.update(mesh_step_ml=round(step,8),step_error_ml=round(step-s["step_ml"],8))
    csv_out(HERE/"anchor.csv",rows)
    return dict(index=idx,region=d["region_sha"],count=d["support_count"],received=len(rows))


def transfer(report,level):
    path=VI/"private/nested"/f"U3_all_L{level}"
    proof=path/"pads/report.json"
    if not proof.is_file():
        return dict(status="not_available")
    r=read(proof)
    grid=read(path/"ready.json")
    patches=read(OUT/"patches.json")["U3"]
    require(grid["spec"]["root"]==report["mesh_sha"] and grid["spec"]["person"]=="U3" and
            grid["spec"]["level"]==level and r["sha"]==grid["sha"]==sha(path/"mesh.mat") and
            r["contacts"]==digest(patches) and set(patches)==set(r["checked"]),"Граница или перечень")
    n=0
    findings={}
    for name,q in r["sets"].items():
        if "error" in q:
            findings[name]=q["error"]
            continue
        require(q["subject"]=="U3" and q["level"]==level and q["device"]=="Scorpion"
                and q["frequency"]==100000 and q["mesh_sha"]==r["sha"] and sha(Path(q["path"]))==q["sha"],
                "Набор и сетка")
        mat=loadmat(q["path"],variable_names=["terminal","area_mm2"])
        terms, areas=[],[]
        for j,k in enumerate(q["leads"]):
            terms.extend(4*j+1+ROLES.index(p["pole"]) for p in patches[k])
            areas.extend(p["area"] for p in patches[k])
        f=mat["terminal"].ravel()
        require(len(f)>=len(terms),"Потерянные контакты")
        np.testing.assert_array_equal(f[:len(terms)],terms)
        close(mat["area_mm2"].ravel()[:len(areas)],areas,1e-4)
        matrix=np.array(q["ports"])
        signs=np.kron(np.eye(len(q["leads"]),dtype=int),[[1,0],[0,1],[0,-1],[-1,0]])
        np.testing.assert_array_equal(matrix[:len(signs)],signs)
        require(not np.any(matrix[len(signs):]),"Пассивный вывод")
        if name.endswith("_007"):
            findings[name]=dict(active=len(terms),additional=len(f)-len(terms),
                                old_passive_assumption=4)
        elif name.endswith("_004"):
            findings[name]="switching_windows_only"
        n+=1
    return dict(status="checked",grid=r["sha"],report_sha=sha(proof),n=n,findings=findings,
                checked_leads=len(r["checked"]),max_area_error=max(v["area_error"] for v in r["checked"].values()),
                max_offset_error=max(v["transfer_error"] for v in r["checked"].values()))


if __name__=="__main__":
    report=read(OUT/"inputs.json")
    check=dict(heart=heart(report), L1=transfer(report,1), L2=transfer(report,2))
    save("crosscheck.json",check)
    print(check)
