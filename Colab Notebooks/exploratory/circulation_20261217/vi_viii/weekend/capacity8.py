"""Восемь исполнителей. Резерв памяти назначается каждой сетке отдельно."""
from pathlib import Path
import sys,time,threading,os
import gpu18
from gpu18 import drive,pool
lock=threading.Condition()
active={}
waiting=[]
sizes={}
G=2**30
base_launch=gpu18.launch

def launch(args):
    if '--solve' not in args:
        return base_launch(args)
    gid=args[args.index('--group-id')+1]
    cost=sizes[gid]
    with lock:
        waiting.append(gid)
        while True:
            if (folder/'STOP').exists():
                waiting.remove(gid)
                raise RuntimeError('operator stop')
            free=pool.free()
            used=sum(p.rss/G for p in pool.matlab() if p.rss>0.1*G)
            room=min(free+min(used,sum(active.values())),44)-sum(active.values())-6
            ready=next((k for k in waiting if sizes[k]<=room),None)
            if ready==gid and free>12:
                waiting.remove(gid)
                active[gid]=cost
                print(drive.stamp(),gid,len(active),cost,round(free,2),flush=True)
                break
            lock.wait(timeout=2)
    try:
        return base_launch(args)
    finally:
        with lock:
            del active[gid]
            lock.notify_all()

def execute(folder,job,parents,root,idx):
    # Обе сетки входят в ту же приёмку. Первой выдаём менее требовательную к памяти.
    unit=job['units'][idx]
    unit['jobs'].sort(key=lambda gid:sizes[gid])
    return gpu18.compare(folder,job,parents,root,idx)

if __name__=='__main__':
    _,action,name,digest=sys.argv
    drive.require(action=='run' and name=='4de91dbb1ed3f7859a07','scope')
    folder=drive.OUT/name
    drive.versions=gpu18.programs
    drive.cli=launch
    for card in (2,1,2):gpu18.cards.put(card)
    with drive.lock():
        job,parents,root=drive.validate(folder,digest)
        drive.preflight()
        drive.require(not (folder/'finished.json').exists(),'complete')
        for block in drive.read(root/'plan.json')['groups']:
            k=block['batch_ids'][0]
            x=drive.read(root/k/block['group']/'request.json')
            size=x['nodes']
            sizes[block['id']]=(4.55 if size<=690000 else 5.35 if size<900000 else 6.65)
        done=drive.restore(folder,job,parents,root)
        drive.require(all(done.get(i) for i in range(4)),'controls')
        pool.execute=execute
        pool.insufficient=lambda mem,n:mem<12
        try:
            batch=[40,41,42,47,50,54,56,57]
            batch=[i for i in batch if i not in done]
            if batch:
                drive.require(all(job['units'][i]['group']=='real' and job['units'][i]['anchor']=='U1_R1' for i in batch),'pilot')
                drive.emit(folder/'status.json',dict(stage='real8',at=drive.stamp(),running=batch,done=len(done),accepted=sum(done.values()),total=360,pending=360-len(done)))
                t=time.monotonic()
                with pool.cf.ThreadPoolExecutor(max_workers=8) as p:
                    results=list(p.map(lambda i:execute(folder,job,parents,root,i),batch))
                print('eight',time.monotonic()-t,results,flush=True)
            if pool.dispatch(folder,job,parents,root,8):
                drive.archive(folder,job,root)
        except Exception as exc:
            drive.emit(folder/'error.json',dict(at=drive.stamp(),error=str(exc)))
            raise
