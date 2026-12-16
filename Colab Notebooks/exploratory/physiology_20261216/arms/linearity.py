"""One-sided local predictions. The endpoints already exist in III."""
from audit import np, check, SHAPES, GRIDS, identity
from effects import assess, dist

# source, target, region indices on the SOURCE side (0..10 in J)
REMOVALS = (("core","soft",(9,)), ("layer10","soft",(10,)),
            ("both","core",(10,)), ("both","layer10",(9,)), ("both","soft",(9,10)))


def log_mix(rho):
    return -np.log(.9 + .1*rho[0]/rho[8])


def errors(actual,pred):
    check(actual.shape==pred.shape and np.isfinite([actual,pred]).all(),"steps")
    gap = pred-actual
    pct = np.full(actual.shape,np.nan)
    np.divide(100*abs(gap),abs(actual),where=actual!=0,out=pct)
    return gap,pct


def trials(raw,key,rho):
    group = raw[key]
    for state,a in group.items():
        # Both Jacobians are read from the matching accepted payload.
        yield ("base","heart_down",state,1000*(a[1,0]-a[0,0]),-a[0,8],
               1000*a[0,8]*np.expm1(-.001))
        yield ("heart_down","heart_return",state,1000*(a[0,0]-a[1,0]),a[1,8],
               1000*a[1,8]*np.expm1(.001))
    for shape in SHAPES:
        for index,mode in enumerate(("base","heart_down")):
            def at(material):
                return group[shape+"_"+material][index]
            a,b = at("soft"),at("mixed10")
            h = log_mix(rho)
            check(np.all(a[10:]==0) and np.all(b[10]==0), "mix support")
            linear = 1000*h*dist(a[1:])
            # At the other endpoint scaling both constituents scales the effective rho.
            back = -1000*h*dist(b[1:])
            step = 1000*(b[0]-a[0])
            yield mode,"soft_to_mixed10",shape,step,linear,1000*np.expm1(h)*dist(a[1:])
            yield mode,"mixed10_to_soft",shape,-step,back,1000*np.expm1(-h)*dist(b[1:])
            yield mode,"mix_two_endpoints",shape,step,(linear-back)/2,None
            # Same spatial support, finite replacement of one or both assigned
            # materials by soft tissue. These extreme paths are algebraic checks only.
            for old,new,columns in REMOVALS:
                x,y = at(old),at(new)
                pred = sum(x[j+1]*np.log(rho[0]/rho[j]) for j in columns)
                check(all(np.all(y[j+1]==0) for j in columns),"removal target")
                relative = sum(x[j+1]*(rho[0]/rho[j]-1) for j in columns)
                yield mode,old+"_to_"+new,shape,1000*(y[0]-x[0]),1000*pred,1000*relative


def summaries(raw,channels,rho):
    groups = {}
    for key in channels:
        for mode,test,state,actual,pred,by_rho in trials(raw,key,rho):
            err,pct = errors(actual,pred)
            groups.setdefault((key,mode,test),[]).append((state,actual,pred,err,pct,by_rho))
    table = []
    for (key,mode,test),items in groups.items():
        check(len(items)==(30 if test.startswith("heart_") else 6),"sample size")
        states = [i[0] for i in items]
        actual,pred,err,pct = (np.stack(col) for col in list(zip(*items))[1:5])
        check(np.isfinite(pct).all(),"zero denominator in III")
        i0 = states.index("reference_soft" if test.startswith("heart_") else "reference")
        iw = abs(err[:,-1]).argmax()
        rho_ref,rho_max = "",""
        if test!="mix_two_endpoints":
            alt = np.stack([x[5] for x in items])
            rho_ref,rho_max = alt[i0,-1],errors(actual,alt)[1].max()
        row = dict(**identity(key),mode=mode,test=test,n_F2=len(states),
                   exact_ref=actual[i0,-1],linear_ref=pred[i0,-1],error_ref=err[i0,-1],
                   pct_ref=pct[i0,-1],worst_F2=states[iw],max_abs_error_F2=abs(err[iw,-1]),
                   min_pct_F2=pct[:,-1].min(),max_pct_F2=pct[:,-1].max(),
                   n_all=actual.size,max_abs_error_all=abs(err).max(),max_pct_all=pct.max(),
                   linear_rho_ref=rho_ref,max_pct_rho_all=rho_max,
                   sign_mismatch=int((np.sign(actual)!=np.sign(pred)).sum()),
                   exact_pass=sum(assess(a)["pass_L2"] for a in actual),
                   error_pass=sum(assess(a)["pass_L2"] for a in err))
        table.append(row)
    return table
