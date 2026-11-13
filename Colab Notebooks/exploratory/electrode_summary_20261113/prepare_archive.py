"""Validate and inventory the explicitly requested electrode-study checkpoint.

No raw external data, caches, local logs or unrelated working-tree changes.
Run --stage only after inspecting the generated manifest.
"""
import sys,json,hashlib,re,subprocess
from pathlib import Path
from urllib.parse import unquote
from bs4 import BeautifulSoup
P=Path(__file__).resolve().parent;ROOT=P.parents[2]
EXT={'.py','.m','.csv','.json','.md','.html','.png','.svg','.zip'}
MATLAB=['trkg4_back_comparison.m','trkg4_back_controls.m','trkg4_back_uniform_flux.m','trkg4_bmstu_inverse_worker.m','trkg4_layer_phantom.m','trkg4_requested_tissue_checks.m','trkg4_scorpion_tissue_worker.m','trkg4_warm_tissue_worker.m']
files=[p for p in P.parent.rglob('*') if p.is_file() and p.suffix.lower() in EXT and '__pycache__' not in p.parts and '.local.' not in p.name and p.name not in ['archive_manifest.json','layout_check.png']]
files += [ROOT/'MATLAB_TRKG4_real_subjects/src'/s for s in MATLAB]
assert all(p.is_file() for p in files)
ignored=subprocess.run(['git','check-ignore','-z','--stdin'],input=b'\0'.join(p.relative_to(ROOT).as_posix().encode('utf-8') for p in files)+b'\0',cwd=ROOT,stdout=subprocess.PIPE,check=False)
assert ignored.returncode in (0,1)
excluded=set(ignored.stdout.decode('utf-8').strip('\0').split('\0'))-{''}
files=[p for p in files if p.relative_to(ROOT).as_posix() not in excluded]
readme=(P/'README.md').read_text(encoding='utf-8')
for target in re.findall(r'\]\(([^)]+)\)',readme):assert (P/unquote(target)).exists(),target
soup=BeautifulSoup((P/'Итоги_и_влияние_тканей_все_размеры.html').read_text(encoding='utf-8'),'html.parser')
assert len(soup.find_all('img'))==12 and all(i['src'].startswith('data:') for i in soup.find_all('img'))
for p in files:
    if p.suffix=='.py':compile(p.read_text(encoding='utf-8-sig'),str(p),'exec')
manifest=dict(scope='Electrode study checkpoint; primary data excluded',hash_basis='Working-tree bytes before Git line-ending normalization',excluded_by_existing_gitignore=sorted(excluded),files=[dict(path=p.relative_to(ROOT).as_posix(),bytes=p.stat().st_size,sha256=hashlib.sha256(p.read_bytes()).hexdigest()) for p in sorted(files)],README_links_valid=True,embedded_figures=12)
(P/'archive_manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2),encoding='utf-8')
print('Files:',len(files),'MB:',round(sum(p.stat().st_size for p in files)/1e6,2))
if '--stage' in sys.argv:
    already=subprocess.check_output(['git','diff','--cached','--name-only','-z'],cwd=ROOT)
    paths=[str(p.relative_to(ROOT)) for p in files]+[str((P/'archive_manifest.json').relative_to(ROOT))]
    permitted={Path(p).as_posix() for p in paths}
    staged=set(already.decode('utf-8').strip('\0').split('\0'))-{''}
    assert staged<=permitted,'Index contains changes outside this checkpoint'
    for i in range(0,len(paths),40):
        result=subprocess.run(['git','add','--',*paths[i:i+40]],cwd=ROOT,stdout=subprocess.PIPE,stderr=subprocess.PIPE)
        if result.returncode:raise RuntimeError(result.stderr.decode('utf-8',errors='replace'))
    print('Staged',len(paths),'scoped files; no commit created by this script.')
