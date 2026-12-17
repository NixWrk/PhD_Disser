"""ЭС3.6. Одинаковое число потоков OpenMP и MATLAB. Проверки матриц сохранены."""
import supp6 as s
import os,sys,time,subprocess
from pilot6 import (check,sha,digest,now,once,atomic,read,PR,validate,PILOTS,EXE,ROOT,
                    kernel,quote,environment)


def threads():
    os.environ.pop("OMP_THREAD_LIMIT",None)
    os.environ["OMP_NUM_THREADS"]="4"
    os.environ["MKL_NUM_THREADS"]="4"


def diagnose():
    import scipy.io
    import numpy as np
    spec=read(s.BASE/"back100/0/request.json")["files"]["pads"]
    check(sha(spec["path"])==spec["sha"],"pads")
    pd=scipy.io.loadmat(spec["path"])
    w=PR/"eigen"/str(time.time_ns())
    w.mkdir(exist_ok=True,parents=True)
    ref=[]
    for i in range(1,9):
        mat=pd[f"mass{i}"]
        ref.append(np.linalg.eigvalsh((mat+mat.T)*.5)[0])
    results={}
    for mode in ("original","aligned"):
        d=w/mode
        d.mkdir()
        if mode=="aligned":threads()
        env=environment(d)
        output=d/"values.csv"
        code=f"""maxNumCompThreads(4);pd=load({quote(spec['path'])});
A=zeros(8,3);for i=1:8
B=double(pd.(sprintf('mass%d',i)));
z=eig(full((B+B')/2));A(i,:)=[min(z),min(B,[],'all'),sum(~isfinite(z))];
end;writematrix(A,{quote(output)});"""
        with (d/"console.log").open("ab") as log:
            proc=subprocess.run([str(EXE),"-wait","-batch",code.replace("\n"," ")],cwd=ROOT,
                 stdout=log,stderr=subprocess.STDOUT,env=env,timeout=300,creationflags=subprocess.CREATE_NO_WINDOW)
        check(proc.returncode==0,"diagnostic")
        data=np.loadtxt(output,delimiter=",")
        print(mode,data[:,0],flush=True)
        results[mode]=data.tolist()
        if mode=="aligned":
            check(data.shape==(8,3) and np.min(data[:,:2])>=-1.e-14 and np.all(data[:,2]==0),"eigenvalue")
            check(max(abs(np.array(ref)-data[:,0]))<1.e-14,"eigensolver")
    once(w/"check.json",dict(results=results,ref=ref,pads=spec["sha"]))


if __name__=="__main__":
    modes=sys.argv[1:]
    if modes[0]=="diagnose":
        diagnose()
        modes=modes[1:]
    threads()
    s.BASE=PR/"confirm"
    if modes:s.run(modes)
