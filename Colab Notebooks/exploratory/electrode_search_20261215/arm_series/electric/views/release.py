"""Сверка местных материалов. Запуск очереди и электрических расчётов отсутствует."""
import unittest
from inputs_iii import (HERE, OUT, SUBJECTS, FIXED, GEOMETRY, SERIES_II, PADS, ad, series,
                        read, pinned, require, encode, sha, write, room)
from sheets_iii import audit_inputs
from refined import original_plan


def payloads(audit,plan):
    geometry,mat = {},{}
    for s in SUBJECTS:
        for level in (1,2):
            tag = f"{s}_L{level}"
            expected = plan[tag+"_fresh"]["files"]["mesh"]
            for shape in FIXED:
                key = tag+"_"+shape
                proof = audit["proof"][key]
                marker = pinned(GEOMETRY/tag/(shape+".json"),proof["marker"])
                require(marker["ok"] is True and marker["level"]==level and
                        marker["subject"]==s and marker["shape"]==shape and
                        marker["series_ii"]==SERIES_II and marker["root_manifest"]==ad.MANIFEST and
                        marker["mesh_sha"]==proof["mesh"]==expected and
                        marker["sha"]==proof["npz"]==sha(GEOMETRY/tag/(shape+".npz")) and
                        marker["nodes_sha"]==proof["nodes"]==sha(GEOMETRY/tag/(shape+".mat")),
                        "input mismatch "+key)
                report = pinned(GEOMETRY/"checks"/tag/(shape+".json"),proof["reference"])
                require((report["subject"],report["level"],report["shape"])==(s,level,shape)
                        and report["contact_shift_mm"]==0 and report["min_volume_ml"]>0,
                        "geometry control "+key)
                geometry[key],mat[key] = marker["sha"],marker["nodes_sha"]
    require(len(geometry)==24 and set(mat)==set(geometry),"payload completeness")
    return geometry,mat


def approved_sheets():
    archive = pinned(series.DATA/"manifest_CT.json",series.ARCHIVE)
    names = [s+"_"+v+".png" for s in SUBJECTS for v in ("TEPS","right")]+["U2_posterior_CT.png"]
    approved = {name:sha(series.DATA/name) for name in names}
    require(all(v==archive["products"][k] for k,v in approved.items()),"old sheets")
    return approved


def crosscheck():
    """Compare local counts, radii-independent attributes and volumes with the exported geometry."""
    root = GEOMETRY.parent
    fields = ("subject","level")
    def index(path,keys):
        rows = ad.table(path)
        out = {tuple(r[k] for k in keys):r for r in rows}
        require(len(out)==len(rows),"duplicate row")
        return out
    levels = index(root/"levels.csv",fields)
    forms = index(root/"forms.csv",fields+("shape",))
    pads = index(root/"contacts.csv",fields+("lead","role"))
    require((len(levels),len(forms),len(pads))==(4,24,72),"geometry tables")
    for r in ad.table(HERE/"materials.csv"):
        key = (r["subject"],r["level"])
        q = levels[key]
        v = forms.pop(key+(r["shape"],))
        require(q["ids"]==v["ids"]==r["cells"] and q["contacts"]==v["contacts"]
                and q["extension"]==v["distal"] and v["joint"]==q["joint_in_ids"]
                and v["other"]==q["zone0_in_ids"] and
                int(q["fresh_nonsoft_in_ids"])==int(q["inherit_nonsoft_in_ids"])==0 and
                float(v["contact_shift_mm"])==0 and float(v["min_volume_ml"])>0,
                "geometry regions")
        for field in ("distal_ml","bone_ml","fat_ml","bone_inherit_ml","fat_inherit_ml"):
            ad.near(float(v[field]),float(r[field]),field,1e-7)
    require(not forms,"unchecked form")
    counts = {k:set() for k in pads}
    for r in ad.table(HERE/"contacts.csv"):
        if r["level"]!="0":
            key = tuple(r[k] for k in (*fields,"lead","role"))
            q = pads[key]
            require(q["nodes"]==r["nodes"] and q["flag"]==r["flag"] and
                    q["disputed_U2"]==r["disputed_U2"] and q["moved_nodes"]==r["moved"]=="0"
                    and float(q["shift_mm"])==0 and int(q["forms"])==len(FIXED),
                    "geometry electrodes")
            counts[key].add(r["shape"])
    require(all(v==set(FIXED) for v in counts.values()),"missing pole")
    return {f:sha(root/f) for f in ("levels.csv","forms.csv","contacts.csv")}


def coverage():
    a = ad.table(HERE/"surfaces.csv")
    b = ad.table(HERE/"contacts.csv")
    c = ad.table(HERE/"materials.csv")
    require((len(a),len(b),len(c))==(36,648,24),"table counts")
    result = {}
    for s in SUBJECTS:
        rows = [r for r in a if r["subject"]==s]
        contacts = [r for r in b if r["subject"]==s]
        result[s] = dict(
            surfaces=len(rows), contacts=len(contacts),
            pairs=sum(int(r["pairs"]) for r in rows),
            intersections=sum(int(r["intersections"]) for r in rows),
            minimum_tested_mm=min(float(r["min_nonincident_mm"]) for r in rows),
            closest_moving_arm_L0_mm=min(float(r["min_arm_L0_mm"]) for r in rows if r["min_arm_L0_mm"]),
            nonarm_lower_mm=min(float(r["nonarm_lower_mm"]) for r in rows if r["nonarm_lower_mm"]),
            p1_error_mm=max(float(r["p1_face_error_mm"]) for r in rows if r["p1_face_error_mm"]),
            moved=sum(int(r["moved"]) for r in contacts),
            area_error_mm2=max(float(r["area_error_mm2"]) for r in contacts),
            projection_error_mm=max(float(r["projection_error_mm"]) for r in contacts),
            centre_error_mm=max(float(r["centre_error_mm"]) for r in contacts),
            tissue_error_ml=max(float(r["tissue_error_ml"]) for r in c if r["subject"]==s))
    return result


def collect():
    audit = audit_inputs()
    plan = original_plan()
    geometry,mat = payloads(audit,plan)
    spacing = read(OUT/"spacing.json")
    require(spacing["table"]==sha(HERE/"distances.csv") and
            spacing["program"]==sha(HERE/"spacing.py"),"spacing version")
    sheets,details,reports,approved = {},{},{},approved_sheets()
    for s in SUBJECTS:
        for suffix in ("","_joint","_tissues"):
            name = s+suffix
            reports[name] = sha(OUT/(name+".json"))
            item = read(OUT/(name+".json"))
            image = sha(OUT/(name+".png"))
            if not suffix:
                require(image==item["sheets"] and item["approved"]==sha(PADS/f"{s}_L1_L2.png")
                        ==plan[s+"_L2_fresh"]["sheet"],"original image")
                approved[s+"_L1_L2.png"] = item["approved"]
                sheets[s] = image
            else:
                require(image==item["sheet"],"changed detail")
                details[name] = image
            if suffix=="_joint":
                require(item["npz"]==geometry[s+"_L2_junction"],"joint origin")
            else:
                frames = item["panels" if not suffix else "sections"]
                require(len(frames)==12 and all(row["shape"]==FIXED[j//2] and
                        row["npz"]==geometry[s+"_L2_"+row["shape"]] for j,row in enumerate(frames)),
                        "image source")
    return dict(sheets=sheets,geometry=geometry,geometry_mat=mat,details=details,approved=approved,
                audit_sha=sha(OUT/"audit.json"),spacing_sha=sha(OUT/"spacing.json"),reports=reports,
                evidence=coverage(),spacing=spacing["subjects"],series_ii=SERIES_II,
                geometry_tables=crosscheck(),
                tables={**audit["tables"],"distances.csv":spacing["table"]},
                programs={path.name:sha(path) for path in sorted(HERE.glob("*.py"))},
                status=ad.STATUS,electric_solutions=0)


class Tests(unittest.TextTestResult):
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        self.names = []

    def addSuccess(self,test):
        self.names.append(test.id())
        super().addSuccess(test)


def release():
    room()
    import test_views
    data = collect()
    suite = unittest.defaultTestLoader.loadTestsFromModule(test_views)
    expected = suite.countTestCases()
    result = unittest.TextTestRunner(resultclass=Tests,verbosity=1).run(suite)
    require(expected>0 and result.wasSuccessful() and len(result.names)==expected and
            not result.skipped and not result.expectedFailures,"tests failed or incomplete")
    require(collect()==data,"inputs changed while testing")
    data.update(tests=dict(passed=expected,cases=sorted(result.names),skipped=0),ok=True)
    target = OUT/"ready.json"
    write(target,encode(data))
    require(read(target)==data,"ready marker")
    print("ready",sha(target),"geometry",len(data["geometry"]),"sheets",data["sheets"])


if __name__=="__main__":
    release()
