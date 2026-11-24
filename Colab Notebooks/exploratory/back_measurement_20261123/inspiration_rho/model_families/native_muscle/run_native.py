"""Native static-CT tissue_types inference and provenance, no registration/FEM.

Run with the isolated native_muscle/runtime/Scripts/python.exe (Python 3.13,
TotalSegmentator==2.18.0, existing CUDA torch). Default is preflight only;
--run performs sequential inference; --check verifies completed artifacts.
--participant U1 or U2 limits execution. No packages/weights are downloaded.
The existing tools/ct_fem_totalsegmentator.py supplies the inference settings.
The current legitimate license is copied only into ignored runtime directories,
with send_usage_stats=False. Source configuration and masks remain unchanged.

Private receipt schema: native_muscle_static_ct_v1. Public CSV contains only
aliases, hashes and aggregate QC. Automatic labels await anatomical review;
Dice against prior automatic fat masks is a repeatability check, not accuracy.
"""
from pathlib import Path
import argparse
import csv
import hashlib
import importlib.metadata as metadata
import json
import os
import subprocess
import sys
import time

sys.dont_write_bytecode = True
import nibabel as nib
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[5]
PRIVATE = ROOT / 'MATLAB_TRKG4_real_subjects/output/exploratory/back_measurement_20261123/inspiration_rho/model_families'
WORK = PRIVATE / 'native_muscle'
PROTOCOL = PRIVATE / 'ct/protocol.local.json'
RUNNER = ROOT / 'tools/ct_fem_totalsegmentator.py'
FROZEN = {
    HERE.parent / 'ct/geometry.csv': '544de9960cb530f0dd03e572a1fa0c94632deae55bd69491953c887e7927d0c6',
    HERE.parent / 'ct/muscle_coverage.csv': '285c988fb77944882398724b72f138bdfd7da5daec069596af335d233d75c348',
}


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def write_new(path, value):
    with Path(path).open('x', encoding='utf-8') as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write('\n')


def frozen():
    for path, digest in FROZEN.items():
        # These two public CSV hashes were frozen with CRLF. Accept an LF
        # checkout without rewriting files. Every other sha(), including
        # NIfTI and private receipts, remains strictly byte-for-byte.
        data = path.read_bytes().replace(b'\r\n', b'\n').replace(b'\n', b'\r\n')
        if hashlib.sha256(data).hexdigest() != digest:
            raise ValueError('Frozen input changed: ' + path.name)


def checked_hash(path, expected):
    actual = sha(path)
    if actual != expected:
        raise ValueError('Input hash differs from its declared provenance')
    return actual


def binary(path, ct):
    image = nib.load(path)
    if image.shape != ct.shape or not np.array_equal(image.affine, ct.affine):
        raise ValueError('Native grid differs; no resampling is allowed')
    if image.header.get_xyzt_units()[0] not in ('mm', 'unknown'):
        raise ValueError('Unexpected mask spatial units')
    data = np.asanyarray(image.dataobj)
    if not np.isin(data, [0, 1]).all():
        raise ValueError('Non-binary mask')
    return data.astype(bool)


def comparison(new, reference):
    n = int(np.count_nonzero(new)); r = int(np.count_nonzero(reference))
    overlap = int(np.count_nonzero(new & reference))
    return dict(dice=2 * overlap / (n + r) if n + r else 1.,
                xor_voxels=n + r - 2 * overlap,
                new_only_voxels=n - overlap, reference_only_voxels=r - overlap)


def source_info(source):
    paths = source['paths']; hashes = source['hashes']
    verified = {}
    for role in ('ct', 'raw_fat', 'fat', 'segmentation_passport'):
        verified[str(Path(paths[role]).resolve())] = checked_hash(paths[role], hashes[role])
    passport = read(paths['segmentation_passport'])
    if not passport['complete'] or passport['ct_sha256'] != hashes['ct']:
        raise ValueError('Original segmentation is not linked to this static CT')
    ct = nib.load(paths['ct'])
    if len(ct.shape) != 3 or ct.header.get_xyzt_units()[0] != 'mm':
        raise ValueError('Expected a 3D static CT in millimetres')
    refs = {'raw_fat': Path(paths['raw_fat']), 'domain_fat': Path(paths['fat'])}
    for record in passport['products']['fat']['source_masks']:
        path = Path(paths['segmentation_passport']).parent / record['file']
        role = path.name.removesuffix('.nii.gz')
        if role not in ('subcutaneous_fat', 'torso_fat'):
            raise ValueError('Unexpected historical fat class')
        verified[str(path.resolve())] = checked_hash(path, record['sha256'])
        refs[role] = path
    if set(refs) != {'raw_fat', 'domain_fat', 'subcutaneous_fat', 'torso_fat'}:
        raise ValueError('Missing native fat reference')
    for path in refs.values():
        im = nib.load(path)
        if im.shape != ct.shape or not np.array_equal(im.affine, ct.affine):
            raise ValueError('Historical fat grid differs from the static CT')
    info = dict(path=str(Path(paths['ct']).resolve()), sha256=hashes['ct'],
                shape=list(ct.shape), affine=ct.affine.tolist(),
                spacing_mm=nib.affines.voxel_sizes(ct.affine).tolist(), units='mm')
    return ct, info, refs, verified


def runtime_preflight(weights, config, gpu):
    # Set environment BEFORE importing the backend. Do not print license contents.
    home = WORK / 'preflight_runtime'; home.mkdir(parents=True, exist_ok=True)
    local = read(config); local.update(send_usage_stats=False, prediction_counter=0)
    (home / 'config.json').write_text(json.dumps(local), encoding='utf-8')
    os.environ.update(CUDA_VISIBLE_DEVICES=str(gpu), TOTALSEG_HOME_DIR=str(home),
                      TOTALSEG_WEIGHTS_PATH=str(weights), PYTHONUTF8='1',
                      PYTHONDONTWRITEBYTECODE='1', MPLCONFIGDIR=str(WORK / 'mplconfig'))
    import torch
    from totalsegmentator.config import has_valid_license_offline
    from totalsegmentator.python_api import totalsegmentator  # noqa: F401
    if metadata.version('TotalSegmentator') != '2.18.0':
        raise ValueError('TotalSegmentator 2.18.0 is required')
    status = has_valid_license_offline()[0]
    if status != 'yes':
        raise RuntimeError('Existing license fails backend offline check: ' + status)
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError('Exactly one selected CUDA device is required')
    # An actual allocation and operation, not just device enumeration.
    x = torch.ones(8, device='cuda'); assert float(x.sum()) == 8
    torch.cuda.synchronize(); del x
    model_files = {}
    for folder in weights.glob('Dataset481_*'):
        for path in folder.rglob('*'):
            if path.is_file() and path.suffix in ('.pth', '.json', '.pkl'):
                model_files[str(path.resolve())] = sha(path)
    if not any(p.endswith('checkpoint_final.pth') for p in model_files):
        raise FileNotFoundError('Local Dataset481 checkpoint missing; download is disabled')
    return dict(backend='TotalSegmentator', backend_version='2.18.0',
                dependencies={p: metadata.version(p) for p in
                              ('nnunetv2', 'torch', 'numpy', 'scipy', 'nibabel', 'SimpleITK',
                               'dynamic-network-architectures', 'acvl-utils', 'batchgenerators')},
                cuda_runtime=torch.version.cuda, gpu_index=gpu,
                gpu_name=torch.cuda.get_device_name(0), license_offline_status=status,
                weights=model_files, settings=dict(task='tissue_types', device='gpu',
                nr_thr_resamp=1, nr_thr_saving=1, fast=False, no_derived_masks=True,
                send_usage_stats=False), source_configuration_sha256=sha(config))


def verify_receipt(receipt_path, source):
    r = read(receipt_path)
    if r['schema'] != 'native_muscle_static_ct_v1' or r['complete'] is not True:
        raise ValueError('Receipt is incomplete')
    ct, info, refs, _ = source_info(source)
    if r['source_CT'] != info:
        raise ValueError('Receipt belongs to a different static CT')
    if r['provenance']['protocol_sha256'] != sha(PROTOCOL):
        raise ValueError('Protocol changed')
    for record in r['masks'].values():
        checked_hash(record['path'], record['sha256'])
        data = binary(record['path'], ct)
        if int(data.sum()) != record['voxels']:
            raise ValueError('Mask count changed')
        del data
    for old in r['fat_comparisons']:
        path = refs[old['reference_role']]
        checked_hash(path, old['reference_sha256'])
        new = binary(r['masks'][old['new_role']]['path'], ct)
        ref = binary(path, ct)
        for key, value in comparison(new, ref).items():
            if value != old[key]:
                raise ValueError('Saved fat comparison differs')
        del new, ref
    sub = binary(r['masks']['subcutaneous_fat']['path'], ct)
    sub |= binary(r['masks']['torso_fat']['path'], ct)
    if not np.array_equal(sub, binary(r['masks']['fat_union']['path'], ct)):
        raise ValueError('Fat union identity failed')
    frozen()
    return r


def infer_one(source, args, runtime, invariant):
    alias = source['participant']; folder = WORK / alias
    folder.mkdir(parents=True, exist_ok=True)
    receipt_path = folder / 'receipt.local.json'
    if receipt_path.exists():
        print(alias, 'verifying existing completion', flush=True)
        return verify_receipt(receipt_path, source)
    ct, info, refs, original = source_info(source)
    # Retain any failed attempts. The underlying runner requires a fresh folder.
    index = 1
    while (folder / f'inference_{index:03d}').exists():
        index += 1
    out = folder / f'inference_{index:03d}'
    config_path = folder / f'inference_{index:03d}.json'
    write_new(config_path, dict(ct=info['path'], max_ct_voxels=100_000_000,
              segmentation=dict(gpu=args.gpu, weights_directory=str(args.weights),
                                config_file=str(args.config), version='2.18.0')))
    log_path = folder / f'inference_{index:03d}.log'
    print(alias, 'inference_started', flush=True); start = time.monotonic()
    with log_path.open('x', encoding='utf-8') as log:
        result = subprocess.run([sys.executable, '-B', str(RUNNER), '--config', str(config_path),
                                 '--out', str(out), '--tasks', 'tissue_types'],
                                stdout=log, stderr=subprocess.STDOUT,
                                creationflags=subprocess.CREATE_NO_WINDOW if os.name == 'nt' else 0)
    if result.returncode:
        raise RuntimeError(f'{alias} inference failed, exit={result.returncode}; private log: {log_path.name}')
    backend_receipt_path = out / 'segmentation.local.json'; backend = read(backend_receipt_path)
    if not backend['complete'] or backend['ct_sha256'] != info['sha256']:
        raise ValueError('Backend completion or CT hash mismatch')
    voxel_ml = float(abs(np.linalg.det(ct.affine[:3, :3]))) / 1000
    masks = {}
    for name in ('skeletal_muscle', 'subcutaneous_fat', 'torso_fat', 'fat_union'):
        path = out / 'fat.nii.gz' if name == 'fat_union' else out / 'raw_tissue_types' / (name + '.nii.gz')
        data = binary(path, ct); count = int(data.sum())
        if not count:
            raise ValueError('Empty native mask: ' + name)
        masks[name] = dict(path=str(path.resolve()), sha256=sha(path), voxels=count,
                           volume_ml=count * voxel_ml,
                           header_spatial_units=nib.load(path).header.get_xyzt_units()[0],
                           grid_equal_to_source_CT=True)
        del data
    comparisons = []
    for role, path in refs.items():
        new_role = role if role in ('subcutaneous_fat', 'torso_fat') else 'fat_union'
        new = binary(masks[new_role]['path'], ct); ref = binary(path, ct)
        comparisons.append(dict(reference_role=role, new_role=new_role,
            reference_path=str(path.resolve()), reference_sha256=sha(path),
            grid_equal=True, **comparison(new, ref)))
        del new, ref
    union = binary(masks['subcutaneous_fat']['path'], ct)
    union |= binary(masks['torso_fat']['path'], ct)
    if not np.array_equal(union, binary(masks['fat_union']['path'], ct)):
        raise ValueError('New fat union identity failed')
    muscle = binary(masks['skeletal_muscle']['path'], ct)
    overlap = int(np.count_nonzero(muscle & union)); del muscle, union
    for path, digest in {**original, **invariant, **runtime['weights']}.items():
        checked_hash(path, digest)
    frozen()
    provenance = dict(runtime, protocol_sha256=sha(PROTOCOL), runner_sha256=sha(RUNNER),
        wrapper_sha256=sha(__file__), segmentation_receipt_path=str(backend_receipt_path),
        segmentation_receipt_sha256=sha(backend_receipt_path),
        backend_sourcecode=backend['totalsegmentator_source'],
        original_inputs_sha256=original, frozen_csv_sha256={p.name: h for p, h in FROZEN.items()},
        log_sha256=sha(log_path), training=False, weights_downloaded=False, FEM_was_run=False,
        registration_or_resampling_between_CT_datasets=False,
        native_output_grid_verified=True, inherited_backend_runs=backend['runs'])
    receipt = dict(schema='native_muscle_static_ct_v1', complete=True, completed=True,
        participant=alias, source_CT=info, masks=masks, fat_comparisons=comparisons,
        provenance=provenance, muscle_fat_union_overlap_voxels=overlap,
        automatic_masks_pending_anatomical_review=True, independent_anatomical_validation=False,
        elapsed_seconds=time.monotonic()-start)
    write_new(receipt_path, receipt)
    print(alias, 'complete', 'muscle_voxels', masks['skeletal_muscle']['voxels'],
          'muscle_ml', masks['skeletal_muscle']['volume_ml'], 'receipt_sha256', sha(receipt_path), flush=True)
    return receipt


def aggregate(receipts):
    rows = []
    for r in receipts:
        row = dict(participant=r['participant'], status='complete_automatic_pending_anatomical_review',
                   source_CT_sha256=r['source_CT']['sha256'],
                   source_shape='x'.join(map(str, r['source_CT']['shape'])),
                   backend=r['provenance']['backend'], backend_version=r['provenance']['backend_version'],
                   **{f'{n}_{k}': m[k] for n, m in r['masks'].items() for k in ('sha256','voxels','volume_ml')},
                   muscle_fat_union_overlap_voxels=r['muscle_fat_union_overlap_voxels'])
        for c in r['fat_comparisons']:
            row.update({c['reference_role']+'_'+k:c[k] for k in
                        ('reference_sha256','grid_equal','dice','xor_voxels','new_only_voxels','reference_only_voxels')})
        row.update(receipt_sha256=sha(WORK/r['participant']/'receipt.local.json'),
                   protocol_sha256=r['provenance']['protocol_sha256'],
                   runner_sha256=r['provenance']['runner_sha256'],
                   wrapper_sha256=r['provenance']['wrapper_sha256'],
                   send_usage_stats=False, independent_anatomical_validation=False)
        rows.append(row)
    if len(rows) == 2:
        path = HERE / 'segmentation_qc.csv'
        with path.open('w', encoding='utf-8', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
        print('segmentation_qc.csv', len(rows), 'rows', sha(path), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--run', action='store_true'); mode.add_argument('--check', action='store_true')
    parser.add_argument('--participant', choices=['U1', 'U2'])
    parser.add_argument('--gpu', type=int, default=0)
    parser.add_argument('--weights', type=Path, default=Path.home()/'.totalsegmentator/nnunet/results')
    parser.add_argument('--config', type=Path, default=Path.home()/'.totalsegmentator/config.json')
    args = parser.parse_args(); args.weights = args.weights.resolve(); args.config = args.config.resolve()
    frozen()
    if subprocess.run(['git', 'check-ignore', '-q', str(WORK/'U1/receipt.local.json')], cwd=ROOT).returncode:
        raise ValueError('Private output is not ignored')
    WORK.mkdir(parents=True, exist_ok=True)
    protocol = read(PROTOCOL)
    sources = [s for s in protocol['sources'] if not args.participant or s['participant'] == args.participant]
    if args.check:
        for s in sources:
            verify_receipt(WORK/s['participant']/'receipt.local.json', s)
            print(s['participant'], 'completion_and_fat_QC_reproduced', flush=True)
        return
    invariant = {str(p): sha(p) for p in (PROTOCOL, RUNNER, Path(__file__), args.config)}
    runtime = runtime_preflight(args.weights, args.config, args.gpu)
    for s in sources:
        _, info, _, _ = source_info(s)
        print(s['participant'], 'native_source_verified', info['sha256'], info['shape'], flush=True)
    print('preflight_pass', runtime['backend_version'], runtime['gpu_name'],
          'license_offline_status', runtime['license_offline_status'], flush=True)
    if args.run:
        receipts = [infer_one(s, args, runtime, invariant) for s in sources]
        aggregate(receipts)
    for path, digest in invariant.items():
        checked_hash(path, digest)
    frozen()


if __name__ == '__main__':
    main()
