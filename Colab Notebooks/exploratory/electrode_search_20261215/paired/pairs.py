"""Launch specified finite electrode comparisons. No reranking or fitting while solving."""
import sys
from pathlib import Path
from run import WORK,HERE,read,sha,freeze,require,matlab,KERNEL
from pads import prepare


def main(mode,cases):
    require(mode in ['active','mix','floating','chest','inherit','low'],'mode')
    p=read(WORK/'zones.local.json')
    require(p['kernel']==sha(KERNEL),'changed kernel')
    for source in ['solve_pairs.m','arm_faces.m']:
        p[source.replace('.','_')]=sha(HERE/source)
    p['mode']=mode
    p['cases']=[]
    for spec in cases:
        subject,n=spec.split(':')
        level=int(n)
        d=WORK/f'{subject}_L{level}'
        if not (d/'pads.json').is_file():prepare(subject,level)
        a=read(d/'pads.json')
        require(a['job'] in p['jobs'] and a['job']['placement']==a['placement'],'inputs')
        a.update(operators='',op_sha='',out=str(d))
        if level:
            from operators import build
            variant=mode if mode in ('inherit','low') else 'fresh'
            dest=build(d,a,variant)
            a.update(operators=str(dest),op_sha=sha(dest))
        p['cases'].append(a)
    out=WORK/('cases_'+mode+'_'+'_'.join(cases).replace(':','')+'.json')
    freeze(out,p)
    matlab('solve_pairs',out)


if __name__=='__main__':
    main(sys.argv[1],sys.argv[2:])
