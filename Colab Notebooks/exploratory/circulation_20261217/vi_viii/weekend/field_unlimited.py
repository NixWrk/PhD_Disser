"""Выделенный запуск без ограничения длительности решения. Остальные проверки идентичны."""
import inspect, hashlib, os, sys, shutil, uuid, time, psutil
import subprocess
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
BASE = "277b5afa2ac210fe90a9"
CPU = "5171eef84044f56b5495201a869e0228ad663232af2820d55db090c583e2b888"


def field():
    from field7 import runner
    original = runner.driver()

    def driver():
        runner.check(runner.h(original) == CPU, "unexpected CPU code")
        code = original.decode()
        edits = {
            "counter=0;": """card=str2double(getenv('CT_CARD'));
assert(ismember(card,[1,2]));
dev=gpuDevice(card);fprintf('GPU %s\\n',dev.Name);
assert(dev.AvailableMemory>24*double(size(R,1))^2+512*1024^2);
Rg=full(gpuArray(R)); Rtg=Rg'; Bg=gpuArray(B0);
counter=0;""",
            "[y,it]=iterate(R,Rt,D,B0);":
            "[yg,it]=iterate(Rg,Rtg,gpuArray(D),Bg);y=gather(yg);",
        }
        for old,new in edits.items():
            runner.check(code.count(old)==1,"gpu fragment")
            code=code.replace(old,new)
        return code.encode()
    runner.driver=driver
    runner.main(sys.argv[2:])



from field7 import runner
from field7.runner import authorize, check, sha, digest, grouped, write_once, p, a, k

def launch(home, plan, group_id, approval, requests, matlab_sha):
    """Единственное место запуска MATLAB. Только запросы из подписанной выдачи."""
    authorize(home, plan, approval, group_id)
    block, = [b for b in plan["groups"] if b["id"] == group_id]
    check(requests and all(block["batch_ids"].count(key) == 1 for key in requests), "empty_group")
    exe = shutil.which("matlab")
    code = home / "batch7.m"
    check(exe and sha(exe) == matlab_sha and sha(code) == plan["versions"]["driver_sha"]
          and code.read_bytes() == runner.driver(), "matlab_version")
    check(psutil.virtual_memory().available >= 10*2**30 and shutil.disk_usage(home).free > 20*2**30,
          "resources")
    work = home / "_jobs" / group_id / uuid.uuid4().hex[:12]
    check(work.resolve().is_relative_to(home), "work_scope")
    jobs, files = [], {}
    for key, req in requests.items():
        check(key in block["batch_ids"] and block["requests"][key] == digest(req)
              and grouped(req)[:20] == group_id, "unauthorized_job")
        f = work / str(len(files)) / "request.json"
        write_once(f, req)
        files[key] = f
        jobs.append(dict(file=str(f), sha=digest(req)))
    bundle = work / "bundle.json"
    spec = dict(jobs=jobs, code=sha(code), core=p.CORE_SHA, driver=sha(a.DRIVER), driver6=sha(k.DRIVER),
                root=str(p.ROOT), version="field7.1", plan=str(home / "plan.json"),
                authorized=True, approved_sha=approval)
    write_once(bundle, spec)
    env = dict(os.environ)
    for name in ("MATLAB_PREFDIR", "TEMP", "TMP"):
        d = work / name
        d.mkdir()
        env[name] = str(d)
    def quote(path):
        return "'" + str(path).replace("'", "''") + "'"
    line = f"addpath({quote(home)});batch7({quote(bundle)});"
    args = [exe, "-wait", "-singleCompThread", "-logfile", str(work / "matlab.log"), "-batch", line]
    with (work / "console.log").open("xb") as log:
        proc = subprocess.Popen(args, cwd=work, env=env, stdout=log, stderr=subprocess.STDOUT,
                                creationflags=subprocess.CREATE_NO_WINDOW)
        try:
            while proc.poll() is None:
                if psutil.pid_exists(proc.pid):
                    try:
                        owner = psutil.Process(proc.pid)
                        used = sum(x.memory_info().rss for x in [owner, *owner.children(recursive=True)])
                        check(used < 14*2**30 and psutil.virtual_memory().available > 3*2**30, "memory")
                    except psutil.NoSuchProcess:
                        pass
                time.sleep(2)
        except BaseException:
            if proc.poll() is None:
                try:
                    children = psutil.Process(proc.pid).children(recursive=True)
                except psutil.NoSuchProcess:
                    children = []
                for child in reversed(children):
                    try:
                        child.terminate()
                    except psutil.NoSuchProcess:
                        pass
                proc.terminate()
                proc.wait(timeout=30)
            raise
    check(proc.returncode == 0 and sha(bundle) == digest(spec) and sha(code) == spec["code"]
          and sha(home / "plan.json") == approval and all(sha(j["file"]) == j["sha"] for j in jobs),
          "matlab_or_bundle")
    return {key: file.parent / "response.json" for key, file in files.items()}

if __name__=="__main__":
    original=inspect.getsource(runner.launch).strip()
    check(hashlib.sha256(original.encode()).hexdigest()=="985abfa125d65de796f936588d818d1a8dd04f2a2372d0334de0388cdb28d717","launch source")
    expected=original.replace('    start = time.monotonic()\n','').replace('                check(time.monotonic()-start < 10800, "timeout")\n','').replace('== driver()', '== runner.driver()')
    check(inspect.getsource(launch).strip()==expected,"launch diff")
    runner.launch=launch
    field()
