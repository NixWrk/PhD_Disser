"""Явный запуск слепой проверки IX после завершения всех реальных фаз."""
import os
for key in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS"):
    os.environ[key]="1"
from pathlib import Path
import sys
import hashlib
import subprocess
from prepare89 import BASE, RUN, QUEUE, audit, read, require


def execute(name):
    units=audit()
    real=[x for x in units if x["stage"]=="real"]
    require(len(real)==180 and all(x["status"] in ("passed","failed") for x in real),
            "pending_real")
    require(sum(x["source"]=="retry" for x in real)==38,"retry_scope")
    require(name.isascii() and name.isalnum() and len(name)<=47,"name")
    path=BASE/"blind9"/"private"/name
    require(not path.exists(),"existing")
    command=[sys.executable,"-B","-X","utf8","-m","blind9.run"]
    subprocess.run([*command,"freeze",name,RUN,"--queue-sha",QUEUE,"--retry9"],
                   cwd=BASE,check=True)
    file=path/"lock.json"
    h=hashlib.sha256(file.read_bytes()).hexdigest()
    lock=read(file,h)
    proof=lock["inputs"]
    require(proof["queue"]==QUEUE and proof["run"]==RUN and proof["retry9"]
            and not proof["counts"].get("no_vii_model")
            and sum(proof["counts"].values())==len(real),"incomplete")
    print("lock",h,flush=True)
    subprocess.run([*command,"score",name,"--lock-sha",h],cwd=BASE,check=True)
    require(read(path/"scores"/"receipt.json")["lock"]==h,"score")


if __name__=="__main__":
    require(len(sys.argv)==2,"unique name")
    execute(sys.argv[1])
