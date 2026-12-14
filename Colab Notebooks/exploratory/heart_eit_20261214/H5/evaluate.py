"""Compute only aggregate tables. Fit on A01/A02 or B02 before transfer."""
from prepare import *

def error(v,y):
    return float(100*norm(v-y)/norm(y))

def cosine(x,y):
    return float(x@y/(norm(x)*norm(y)))

def relshape(v,y):
    return error(v*float(v@y/(v@v)),y)

def adjacent_mapping(direction,shift):
    # 0-based electrodes. Reflection reverses both dipoles, signs cancel.
    g,j=np.divmod(np.arange(208),13)
    h=(g+2+j)%16
    a,b=[(direction*i+shift+(0 if direction==1 else -2))%16 for i in [g,h]]
    order=13*a+(b-a)%16-2
    assert np.array_equal(np.sort(order),np.arange(208))
    return order

def case_key(z=0,r=0,t=0,c=.01,tag='trial'):
    return round(z,6),int(r),int(t),float(c),tag

def records(subject,quality):
    plan=read_mat(W/f'plan{subject.replace("B2","B")}.mat')
    rows={}
    for i,par in enumerate(plan['par']):
        d=read_mat(W/f'{subject}_{i+1:02d}.mat')
        assert np.array_equal(par,d['par']) and plan['tag'][i]==d['tag']
        key=case_key(*par,d['tag'])
        assert key not in rows
        quality.append(dict(subject=subject,id=i+1,dz_mm=key[0],arc_mm=key[1],tilt_deg=key[2],
                            contact_ohm_m2=key[3],layout=key[4],valid=d['valid'],
                            max_components=max(d['ncomp']),min_mm2=min(d['area']),max_mm2=max(d['area']),
                            mean_mm2=np.mean(d['area']),max_centroid_mm=max(d['dispmm']),
                            circumference_mm=1000*plan['L'][i]))
        if i==0:
            sigma=d['sigma']
        assert np.array_equal(sigma,d['sigma'])
        if d['valid']:
            assert np.min(d['area'])>0 and max(d['ncomp'])==1
            rows[key]=d['pred'].reshape(208,-1)
    return rows

GROUPS={'height':[0,-10,10,-20,20],'arc':[0,-15,15],'tilt':[0,-5,5],
        'contact':[.01,.005,.02]}

def scenario(group,value,base):
    if group=='height': return case_key(base+value)
    if group=='arc': return case_key(base,r=value)
    if group=='tilt': return case_key(base,t=value)
    if group=='contact': return case_key(base,c=value)
    raise ValueError(group)

def choose(rows,train,group):
    candidates=[v for v in GROUPS[group] if scenario(group,v,0) in rows]
    return min(candidates,key=lambda v:error(rows[scenario(group,v,0)],train))

def stats(x,base,frames,mask):
    y=frames.mean(1)
    intervals=[frames[:,i:i+40].mean(1) for i in range(0,frames.shape[1]-39,20)]
    diffs=[error(base,f)-error(x,f) for f in intervals]
    delete=[error(base[m],y[m])-error(x[m],y[m]) for m in mask]
    return dict(residual_pct=error(x,y),shape_pct=relshape(x,y),ref_pct=error(base,y),
                change_pp=error(base,y)-error(x,y),energy_drop_pct=100*(1-(norm(x-y)/norm(base-y))**2),
                min_time_pp=min(diffs),max_time_pp=max(diffs),min_leave_pp=min(delete),max_leave_pp=max(delete),
                perturb_pct=error(x,base),weighted_rms_pct=100*np.sqrt(np.mean(((y-x)/x)**2)))

def evaluate(subjects=('A','A2','B','B2')):
    dat=read_mat(W/'signals.mat')
    mask=((dat['I']==0)&(dat['M']==0)).T
    assert np.all(mask.sum(1)==156)
    quality=[]; table=[]; choice=[]; direction=[]; contrast=[]; legacy=[]; trim=[]
    for subject in subjects:
        allpred=records(subject,quality)
        groups=[['A01','A04','A06'],['A02','A05','A08']] if subject[0]=='A' else [['B02','B04']]
        for col,group in enumerate(groups):
            train=group[0]; target=dat[train].mean(1)
            rows={key:pred[:,col] for key,pred in allpred.items()}
            for v in rows.values():
                assert norm(v-v[dat['partner']])/norm(v)<1e-8
            picked={g:choose(rows,target,g) for g in GROUPS}
            for record,z in zip(group,([0,10,-10] if subject[0]=='A' else [0,0])):
                frames=dat[record]; y=frames.mean(1)
                ref=rows[case_key(z)]
                info=dict(model=subject,fit=train,record=record,nominal_mm=z)
                for g,grid in GROUPS.items():
                    for v in grid:
                        k=scenario(g,v,z)
                        if k not in rows: continue
                        entry=dict(**info,factor=g,setting=v,selected=int(v==picked[g]),
                                   **stats(rows[k],ref,frames,mask))
                        table.append(entry)
                        if v==picked[g]: choice.append(entry)
                        if record=='A08' and v==picked[g]:
                            trim.append(dict(**info,factor=g,setting=v,
                                             **stats(rows[k],ref,frames[:,:81],mask)))
                perm=dict(nominal=np.arange(208),plus1=adjacent_mapping(1,1),
                          minus1=adjacent_mapping(1,-1),mirror=adjacent_mapping(-1,0))
                direction.append(dict(**info,**{k:error(ref[ix],y) for k,ix in perm.items()},
                                      current5=error(ref*5/7.234,y)))
                if record!=train:
                    obs=y-target
                    pred=ref-rows[case_key()]
                    limits=stats(ref,rows[case_key()],frames,mask)
                    contrast.append(dict(**info,obs_pct=error(y,target),pred_pct=100*norm(pred)/norm(target),
                                         cosine=cosine(obs,pred) if norm(pred) else '',
                                         difference_residual_pct=error(pred,obs),
                                         freeze_pct=error(rows[case_key()],y),protocol_pct=error(ref,y),
                                         opposite_pct=error(rows[case_key(-z)],y) if z else '',
                                         **{k:limits[k] for k in ('change_pp','min_time_pp','max_time_pp','min_leave_pp','max_leave_pp')}))
                specials={}
                if subject[0]=='A' and z!=0:
                    specials['photo']=case_key(7.710215530608 if z>0 else -10.156977652802)
                    if z<0:
                        for rec in ['06','08']:
                            specials['old'+rec]=case_key(-10.156977652802,tag='old'+rec)
                if subject[0]!='A':
                    specials.update(old0=case_key(0,34),old_lower=case_key(-20,17))
                for label,key in specials.items():
                    if key in rows:
                        legacy.append(dict(**info,alternative=label,**stats(rows[key],ref,frames,mask)))
    for title,items in [('quality',quality),('all',table),('transfer',choice),('orientation',direction),
                        ('contrast',contrast),('archive',legacy),('trim',trim)]:
        write(title+'.csv',items)
    assert len(choice)==4*sum(6 if m[0]=='A' else 2 for m in subjects), 'Missing selected candidate for transfer'

def contacts():
    d=read_mat(W/'signals.mat')
    mask=((d['I']==0)&(d['M']==0)).T
    table=[]
    for model,targets in [('A2',[('A01','A02'),('A06','A08'),('A04','A05')]),('B',[('B02','B04')])]:
        for i,pair in enumerate(targets,1):
            extra=read_mat(W/f'extra{model}_{i:02d}.mat')
            ref=read_mat(W/f'{model}_{i:02d}.mat')
            delta=extra['delta'].reshape(16,-1)
            assert np.max(np.abs(delta))<=np.log(2)+1e-10
            assert np.max(extra['fd'])<1e-4
            for idx,record in enumerate(pair):
                j=idx if model=='A2' else 0
                y=d[record]
                for variant in (['mixed','small','even'] if model=='A2' else ['mixed','small']):
                    x=extra[variant].reshape(208,-1)[:,j]
                    assert norm(x-x[d['partner']])/norm(x)<1e-8
                    cols=dict(model=model,record=record,variant=variant,at_limits='',area_min='',area_max='',
                              nonlinear_gap_pct='')
                    if variant=='mixed':
                        cols['at_limits']=int(np.sum(np.isclose(np.abs(delta[:,j]),np.log(2))))
                        if i==1:
                            cols['nonlinear_gap_pct']=error(extra['predicted'].reshape(208,-1)[:,j],x)
                    if variant=='small':
                        cols['area_min']=min(extra['area'])
                        cols['area_max']=max(extra['area'])
                    table.append(dict(**cols,**stats(x,ref['pred'].reshape(208,-1)[:,j],y,mask)))
    write('contacts.csv',table)

if __name__=='__main__':
    evaluate()
    contacts()
