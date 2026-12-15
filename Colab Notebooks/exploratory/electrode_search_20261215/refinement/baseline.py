"""De-identified factor comparisons for all 21 channels that have both directions on L0."""
from check_first import HERE,base,first,audit,reconstruct,write,require
from contrasts import design


def summary(answers):
    fields,changes=reconstruct(base.tasks("factors"),answers)
    rows=[]
    for (s,leads,ch,m),f in fields.items():
        key=(s,leads,ch)
        if m!="base" or (*key,"arm_up") not in changes:continue
        row=dict(subject=s,leads=leads,channel=ch,Z_ohm=f["Z_ohm"],contour=f["contour"])
        for mode in [*base.MODES,"central"]:
            if mode=="base":continue
            val=changes[*key,mode]["value_mohm"]
            row[("interaction" if mode=="both" else mode)+"_mohm"]=val
        rows.append(row)
    require(len(rows)==21,"missing finite differences")
    return rows


if __name__=="__main__":
    receipt,answers=audit()
    rows=summary(answers)
    write(HERE/"L0.csv",first.table(rows))
    table=[dict(id=q["id"],level=q["level"],variant=q["variant"],reference=q["source"],
                flag=q["flag"],after=" ".join(q["after"])) for q in design()]
    write(HERE/"tasks.csv",first.table(table))
    print(receipt)
    for r in rows:
        print(r["subject"],r["leads"],r["channel"],*(f"{v:.7g}" for k,v in r.items() if k.endswith("_mohm")))
