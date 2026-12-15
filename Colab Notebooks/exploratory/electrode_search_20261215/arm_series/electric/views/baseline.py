"""Full original boundary, all changed L0 facets and geometric electrode clearance."""
import argparse
from inputs_iii import (OUT,HERE,SUBJECTS,ad,np,FIXED,require,sha,digest,encode,
                        read,write,anatomy,electrodes,load_archive,room)
import surface as surf


def run(s,archive):
    m = anatomy(s,archive)
    records,header = electrodes(s,0)
    require(m.files["mesh"]["sha"]==header["mesh_sha"],"mesh L0")
    top = surf.topology(m.x,m.boundary)
    print(s,"topology",top,flush=True)
    for shape in FIXED:
        room(1)
        x,changes = m.combine(shape)
        moved = (x!=m.x).any(1)
        active = moved[m.boundary].any(1)
        key = dict(subject=s,level=0,shape=shape,mesh=header["mesh_sha"],
                   geometry=ad.MANIFEST,algorithm=sha(HERE/"surface.py"),
                   program=sha(HERE/"baseline.py"),inputs=sha(HERE/"inputs_iii.py"),
                   surface=digest(x[np.unique(m.boundary)].tobytes()))
        path = OUT/"L0"/(s+"_"+shape+"_"+digest(encode(key))[:12]+".json")
        if path.exists():
            result = read(path)
            require(result["key"]==key and result["ok"] and result["topology"]==top,"stale L0")
        else:
            print(s,shape,"checking",int(active.sum()) or len(active),"faces",flush=True)
            test = surf.surface_test(x,m.boundary,active if active.any() else None)
            oldgap = ad.clear_of_disks(m.x,x,m.boundary[active],m.disks)
            arm = {}
            for tag,(q,nodes,faces,g) in records.items():
                require(not moved[nodes].any(),"support moved")
                if faces is not None and active.any():
                    arm[tag] = surf.patch_gap(x[m.boundary[active]],x[faces])
            source, = [v for v in ad.table(ad.HERE/"tables/volumes.csv")
                       if v["subject"]==s and v["shape"]==shape and v["material"]=="both"]
            require(int(source["moved_faces"])==active.sum(),"L0 changed surface")
            if oldgap is not None:
                ad.near(oldgap,float(source["disk_clearance_mm"]),"L0 disk clearance")
            result = dict(key=key,topology=top,surface=test,moved_faces=int(active.sum()),
                          contacts=len(records),arm_gap_mm=arm,non_arm_lower_mm=oldgap,ok=True)
            path.parent.mkdir(parents=True,exist_ok=True)
            write(path,encode(result))
        print(s,shape,result["surface"],result["arm_gap_mm"],flush=True)
        yield path,result


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--subject",choices=SUBJECTS)
    args=parser.parse_args()
    room()
    archive=load_archive()
    for subject in ([args.subject] if args.subject else SUBJECTS):
        list(run(subject,archive))
