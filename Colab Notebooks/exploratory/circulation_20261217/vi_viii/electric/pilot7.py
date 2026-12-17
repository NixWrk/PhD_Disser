"""Проверка всех четырёх возмущений на принятой опоре У1."""
from group7 import p,code7,demo,check,read,os,psutil,memory,PR,time,atomic,now
from pathlib import Path
import auto6


def run():
    home,grant=p.locate()
    driver,source=code7(home,grant)
    folder=driver.parent
    def mark(status,**kw):
        atomic(folder/"progress.json",dict(stage=status,updated=now(),pid=os.getpid(),**kw))
    with auto6.lock(folder/"verify.lock"):
        while True:
            if (PR/"STOP").exists():mark("paused");return
            st=read(home/"pilot_status.json")
            check(st["stage"] not in ("failed","paused"),"VI failed")
            own=set()
            try:
                par=psutil.Process(st["child"])
                if par.ppid()==st["pid"]:
                    own.update([par.pid]+[ch.pid for ch in par.children(recursive=True)])
            except (psutil.Error,KeyError):pass
            act=auto6.live()
            if memory()>=(21 if act else 12) and set(act)<=own:break
            mark("waiting",free=memory())
            time.sleep(8)
        try:
            mark("running")
            result=demo(home,grant,driver,source)
            mark("passed",**result)
            print(result,flush=True)
        except Exception as x:
            mark("failed",reason=str(x))
            raise
if __name__=="__main__":run()
