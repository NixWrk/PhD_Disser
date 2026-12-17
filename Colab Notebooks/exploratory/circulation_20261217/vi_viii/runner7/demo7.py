"""Арифметика КР5.1 по сохранённой таблице V и независимый тест с известным ответом."""
from .plan7 import table, save
from .contrast7 import contrast7, GRID


def prior():
    slopes = {(r["lead"],r["term"]): float(r["slope"]) for r in table("../sensitivity.csv")
              if (r["setup"],r["rr"],r["grid"],r["policy"]) == ("U1_T4_R100","1","2","nearest")
              and r["term"] in ("V","z")}
    return [dict(source="V_linear_only", lead=lead, dh_ml=h, z_mm=z,
                 estimate_mohm=round(h*slopes[lead,"V"]+z*slopes[lead,"z"], 11))
            for h,z in GRID for lead in ("T4","R100")]


def polynomial():
    rows = []
    for i,(h,z) in enumerate(GRID):
        f = h/4 + z + h*h/72 + 2*z*z - h*z/2
        for lead, value in (("a", f), ("b", -h/8+z/2)):
            rows.append(dict(anchor="synthetic", set_id="demo", batch_id="demo",
                        request_id="demo", status="synthetic", level=2, points=4096,
                        policy="demo", group="demo", role="main", block="z6",
                        key=str(i), dh_ml=h, z_mm=z, actual_ml=h, lead=lead, dz_mohm=value))
    return rows


def example():
    channels, gaps = contrast7(polynomial())
    return [dict(source="synthetic", dh_ml=r["dh_ml"], z_mm=r["z_mm"],
                 **{k:r[k] for k in ("direct_mohm","linear_mohm","additive_mohm",
                 "interaction_mohm","error_mohm")}, **{k:g[k] for k in
                 ("direct_max_mohm","direct_overlap","linear_overlap","changed_overlap",
                  "changed_additive")})
            for r,g in zip(channels[::2], gaps, strict=True)]


if __name__ == "__main__":
    save("linear_V.csv", prior())
    save("demo.csv", example())
