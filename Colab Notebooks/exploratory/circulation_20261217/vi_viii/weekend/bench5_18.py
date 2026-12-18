"""Сравнение параллелизма на одной фазовой серии У2. Запуск из weekend."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path.cwd()))
from drive import *
import drive
G=2**30
def free():
    return psutil.virtual_memory().available/G
def matlab():
    return [p.info['memory_info'] for p in psutil.process_iter(['name','memory_info']) if (p.info['name'] or '').lower()=='matlab.exe' and p.info['memory_info']]
def insufficient(mem,count):
    # Резервируем также память ещё не открытых MATLAB.
    used=sum(min(cap,p.rss/G) for p in matlab() if p.rss>0.1*G)
    return mem < 10+cap*(count+1)-min(used,cap*count)

def dispatch(folder, job, parents, root, workers):
    done = restore(folder, job, parents, root)
    units = job["units"]

    def mark(status, active=()):
        emit(
            folder / "status.json",
            dict(
                at=stamp(),
                stage=status,
                done=len(done),
                accepted=sum(done.values()),
                pending=len(units) - len(done),
                total=len(units),
                running=list(active),
            ),
        )

    real = {
        (x["set_id"], x["anchor"]): i
        for i, x in enumerate(units)
        if x["group"] == "real"
    }
    with cf.ThreadPoolExecutor(max_workers=workers) as pool:
        for stage in ("real", "approx"):
            for pilot in (True, False):
                batch = [
                    i
                    for i, t in enumerate(units)
                    if t["group"] == stage and t["control"] == pilot
                ]
                if not batch:
                    continue
                pending = [i for i in batch if i not in done]
                running = {}
                while pending or running:
                    if (folder / "STOP").exists():
                        mark("stopping", running.values())
                        return False
                    while pending and len(running) < workers:
                        # Запас памяти учитывает процессы, которые ещё только открывают MATLAB.
                        mem = psutil.virtual_memory().available / 2**30
                        if (
                            insufficient(mem,len(running))
                            or shutil.disk_usage(folder).free < 30 * 2**30
                        ):
                            break
                        idx = pending.pop(0)
                        t = units[idx]
                        if (
                            stage == "approx"
                            and not done[real[t["set_id"], t["anchor"]]]
                        ):
                            emit(
                                checkpoint(folder, idx),
                                dict(skip="real", finish=stamp()),
                                locked=True,
                            )
                            done[idx] = False
                            continue
                        running[
                            pool.submit(execute, folder, job, parents, root, idx)
                        ] = idx
                    mark(stage + ("_control" if pilot else ""), running.values())
                    if not running:
                        if pending:
                            time.sleep(20)
                        continue
                    ready, _ = cf.wait(
                        running, timeout=20, return_when=cf.FIRST_COMPLETED
                    )
                    for future in ready:
                        idx = running.pop(future)
                        flag = future.result()
                        if flag is None:
                            return False
                        done[idx] = flag
                if pilot and not all(done[i] for i in batch):
                    mark(stage + "_control_failed")
                    return False
    mark("checked")
    return True


def main():
    global cap
    cap=6.25
    folder=OUT/sys.argv[1]
    with lock():
        job,parents,root=validate(folder,sys.argv[2])
        preflight()
        require(not (folder/'finished.json').exists(),'finished')
        done=restore(folder,job,parents,root)
        require(all(done[i] for i in range(4)), 'controls')
        units=job['units']
        ids=[i for i,t in enumerate(units) if i not in done and t['group']=='real' and t['anchor']=='U2_R1' and len(read(root/t['ids'][0]/'real'/'request.json')['leads'])==1]
        scores={3:202.368291/3,4:224.253423/4}
        for count in range(5,9):
            print(stamp(),count,free(),cap,flush=True)
            if free()<10+count*cap or len(ids)<count:break
            require(shutil.disk_usage(folder).free>30*G,'disk')
            batch,ids=ids[:count],ids[count:]
            emit(folder/'status.json',dict(stage='benchmark',at=stamp(),running=batch,done=len(done),accepted=sum(done.values()),total=len(units),pending=len(units)-len(done)))
            start=time.monotonic()
            low=free()
            peak=0
            with cf.ThreadPoolExecutor(max_workers=count) as pool:
                tasks={pool.submit(execute,folder,job,parents,root,i):i for i in batch}
                while tasks:
                    ready,_=cf.wait(tasks,timeout=2,return_when=cf.FIRST_COMPLETED)
                    low=min(low,free())
                    peak=max([peak]+[x.peak_wset/G for x in matlab()])
                    for a in ready:
                        idx=tasks.pop(a)
                        flag=a.result()
                        if flag is None:return
                        done[idx]=flag
            sec=time.monotonic()-start
            print(stamp(),batch,sec,low,peak,[done[i] for i in batch],flush=True)
            if low<9:break
            scores[count]=sec/count
            cap=max(cap,peak+0.15)
        best=min(scores,key=scores.get) if scores else 3
        print('selected',best,scores,cap,flush=True)
        if dispatch(folder,job,parents,root,best):
            drive.archive(folder,job,root)
if __name__=='__main__':main()
