"""Final mesh controls, unit checks and an equal-current cross-drive bound."""
from report import (HERE, S, csv, sys, np, load_case, matrix, response_rows,
                    values, require, write)


def table(name):
    with (HERE/name).open(encoding='utf-8-sig') as src:
        return list(csv.DictReader(src))


def mesh_controls():
    for s,ks in S.items():
        for k in ks:
            prev=load_case(s,k,1)
            inherited=load_case(s,k,2,'inherit')
            fresh=load_case(s,k,2)
            low=load_case(s,k,2,'low')
            for i,ch in enumerate(('arm','tepc')):
                def z(q):
                    return q['T'][1+2*i][2*i]
                row=dict(subject=s,tepc=k,channel=ch)
                for desc,a,b,factor in [('space',prev,inherited,.005),
                                        ('ct',inherited,fresh,.005),
                                        ('combined',prev,fresh,.005),
                                        ('integration',low,fresh,.001)]:
                    delta=z(b)-z(a)
                    dJ=(matrix(b)-matrix(a))[i]
                    tol=.02+factor*abs(z(b))
                    row.update({desc+'_ohm':delta,desc+'_tol':tol,
                                desc+'_pass':int(abs(delta)<=tol),
                                desc+'_dJ_heart':dJ[7],desc+'_dJ_ext':dJ[:3].sum(),
                                desc+'_dJ_lung':dJ[5]})
                require(abs(row['space_ohm']+row['ct_ohm']-row['combined_ohm'])<1.e-10,'closure')
                yield row


def checks():
    cases={r['case']:r for r in table('compensation.csv')}
    for c in ('arm_mohm','tepc_mohm'):
        require(abs(float(cases['cancel1'][c])/float(cases['cancel05'][c])-4)<.005,'nonlinear order')
    entries=table('prediction_diagnostic.csv')
    require([int(r['record'])-10 for r in entries]==S['U2'],'six distinct trials')
    for r in entries:
        a=load_case('U2',int(r['record'])-10,2)
        rms=float(r['arm_rms'])*.001
        np.testing.assert_allclose(float(r['pulse_as_dlnlung'])*values(a)['lung'][0],rms,rtol=1.e-9)
        for i,col in enumerate(('arm','chest')):
            direct=a['T'][1+2*i][2*i]
            cross=a['T'][1+2*i][2-2*i]
            obs=float(r[col+'_observed'])
            np.testing.assert_allclose(float(r[col+'_model']),direct,rtol=1.e-9)
            lo=abs(abs(direct)-abs(cross))
            hi=abs(direct)+abs(cross)
            yield dict(record=r['record'],channel=col,observed_ohm=obs,direct_ohm=direct,
                       cross_ohm=cross,equal_drive_min=lo,equal_drive_max=hi,
                       observed_in_interval=int(lo<=obs<=hi),distance_ohm=max(lo-obs,obs-hi,0.))


if __name__=='__main__':
    check='--check' in sys.argv
    write('integrations.csv',[r for s in S for m in ['inherit','low']
                              for r in response_rows(s,2,m)],check)
    write('final_controls.csv',list(mesh_controls()),check)
    write('cross_drive.csv',list(checks()),check)
