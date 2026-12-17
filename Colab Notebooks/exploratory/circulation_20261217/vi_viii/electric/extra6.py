"""Независимые прямые проверки с конца списка, пока основная очередь впереди."""
from pilot6 import (PR,HERE,EXE,ROOT,PILOTS,locate,check,packet,validate,read,sha,now,atomic,
                    memory,environment,quote,kernel,psutil,subprocess,os,time,shutil)
import msvcrt


def worker():
    home,grant=locate()
    status=home/"helper.json"
    def mark(stage,**kw):
        atomic(status,dict(stage=stage,pid=os.getpid(),updated=now(),**kw))
    with (home/"helper.lock").open("a+b") as lock:
        msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
        try:
            for i in (6,8,7,5,4):
                k=PILOTS[i]
                d=home/k
                if (d/"response.json").exists():continue
                if (PR/"STOP").exists():break
                st=read(home/"pilot_status.json")
                # Между очередями не менее одного полного пакета, процесс основного
                # исполнителя ждёт отсутствия других MATLAB между заданиями.
                if st["stage"] not in ("waiting","solving","prepare","accepted") or PILOTS.index(st["batch"])>=i-1:break
                if memory()<18 or shutil.disk_usage(HERE).free<20*2**30:break
                mark("prepare",batch=k)
                r=packet(d,grant,k)
                st=read(home/"pilot_status.json")
                if PILOTS.index(st["batch"])>=i-1 or (PR/"STOP").exists():break
                check(not (d/"response.json").exists() and not (d/"response.json.pending").exists(),"busy")
                known=set()
                for path in [home/"pilot_status.json",*home.glob("pilot7/*/progress.json")]:
                    a=read(path)
                    try:
                        par=psutil.Process(a["child"])
                        if par.ppid()==a["pid"]:
                            known.update([par.pid]+[ch.pid for ch in par.children(recursive=True)])
                    except (psutil.Error,KeyError):pass
                if any(x.pid not in known for x in psutil.process_iter(["name"])
                       if (x.info["name"] or "").lower()=="matlab.exe"):break
                scratch=PR/"temp"/f"extra{i:02d}_{os.getpid()}"
                scratch.mkdir(parents=True,exist_ok=False)
                env=environment(scratch)
                tic=time.monotonic()
                line=f"addpath({quote(kernel.DRIVER.parent)});size6({quote(d/'request.json')});"
                with (d/"console.log").open("ab") as log:
                    p=subprocess.Popen([str(EXE),"-wait","-logfile",str(scratch/"matlab.log"),"-batch",line],
                         cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT,creationflags=subprocess.CREATE_NO_WINDOW)
                    low=memory()
                    while p.poll() is None:
                        low=min(memory(),low)
                        mark("solving",child=p.pid,batch=k,elapsed=round(time.monotonic()-tic,1),min_gib=low)
                        check(time.monotonic()-tic<7200,"timeout")
                        time.sleep(3)
                check(p.returncode==0,"MATLAB exit "+str(p.returncode))
                atomic(d/"time.json",dict(seconds=time.monotonic()-tic,finish=now(),min_memory=low))
                result=validate(d,r)
                print(now(),k,result["residual"],flush=True)
                # Окно для запуска следующего пакета ведущего процесса.
                if read(home/"pilot_status.json")["stage"]=="waiting" and not any(
                   read(f)["stage"]=="solving" for f in home.glob("pilot7/*/progress.json")):time.sleep(23)
            mark("finished")
        except Exception as exc:
            mark("failed",reason=str(exc))
            raise
if __name__=="__main__":worker()
