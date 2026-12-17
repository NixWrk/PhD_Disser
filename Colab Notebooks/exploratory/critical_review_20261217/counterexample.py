"""Direct opposite-size tests vs analytic intersection of linear inequalities."""
from itertools import combinations
from source import HERE, pd, np, check, save
from projection_check import Facets


def exact_bounds(y,x,eps,limit=60.):
    low,high=-limit,limit
    for v,a in zip(y,x,strict=True):
        if a==0:
            if abs(v)>eps:
                return None
            continue
        lo,hi=sorted(((v-eps)/a,(v+eps)/a))
        low,high=max(low,lo),min(high,hi)
        if low>high:
            return None
    return (low,high)


def main():
    src=pd.read_csv(HERE/"two_sided.csv")
    rows=[]
    for (setup,rr,policy,step),value in src.groupby(["setup","rr","policy","step"]):
        g=value.set_index("lead")
        leads=setup[3:].split("_")
        check(set(g.index)==set(leads),"trial leads")
        for n in range(1,len(leads)+1):
            for subset in combinations(leads,n):
                block=g.loc[list(subset)]
                actual=block.direct.to_numpy()
                slope=block.tangent.to_numpy()/step
                gap=abs(block.direct-block.opposite).max()
                realised=block.actual_step.iloc[0]
                interval=exact_bounds(actual,slope,1.)
                test=Facets(slope[:,None],[[-60.,60.]]).project(actual,1.)
                if interval is None:
                    check(test is None,"empty interval")
                    lo=hi=None
                else:
                    np.testing.assert_allclose(interval,test,atol=1.e-8,rtol=0)
                    lo,hi=interval
                rows.append(dict(setup=setup,rr=rr,policy=policy,step=step,actual_step=realised,
                    keep="+".join(subset),max_gap=gap,half_gap=gap/2,
                    other_at_one=gap<=1.,overlap_at_one=gap<=2.,linear_low=lo,linear_high=hi,
                    linear_hit=interval is not None and lo<=step<=hi,
                    linear_actual_hit=interval is not None and lo<=realised<=hi,
                    linear_sign_wrong=interval is not None and max(lo*step,hi*step)<0,
                    residual_at_target=max(abs(actual-slope*step))))
    check(len(rows)==40,"test count")
    save("counterexample.csv",rows)
    x=pd.DataFrame(rows)
    print(x[((x.step==6)&(x.rr==2))|(x.keep==x.setup.str[3:].str.replace("_","+",regex=False))]
          [["rr","step","keep","max_gap","linear_low","linear_high","linear_hit"]].round(5).to_string(index=False))


if __name__=="__main__":
    main()
