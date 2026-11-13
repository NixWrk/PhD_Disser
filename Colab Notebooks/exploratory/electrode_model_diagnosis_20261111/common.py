"""Local paths and provenance helpers for the electrode-model diagnosis."""
import hashlib
import json
from pathlib import Path

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
PIPE=ROOT/'MATLAB_TRKG4_real_subjects'
WORK=PIPE/'output/exploratory/electrode_model_diagnosis_20261111'
BACK=PIPE/'output/exploratory/back_placements_20261111'
BACK_SUBDIR={'nik':'refined2p12_r8','georg':'refined2p12'}
MATERIALS=['soft_background','lung','bone','heart','fat']
SIZES=list(range(60,141,10))


def read(path):return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def sha(path):
    with Path(path).open('rb') as stream:return hashlib.file_digest(stream,'sha256').hexdigest()


def write(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    temporary=path.with_suffix(path.suffix+'.writing')
    temporary.write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')
    temporary.replace(path)
