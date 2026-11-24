"""КТ-проверка по сохранённым агрегатам; запись только рядом с этим скриптом."""
from __future__ import annotations

import csv
import hashlib
import io
import json
import math
import sys
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[3]
REPORT = OUT.parent.parent
SINGLE = REPORT / 'execution_20261026/single_phase'
EXPECTED_DATASET_SHA256 = 'e10c7c8378a2ec572f5a0d8b6652655f94fe6b1c40f285e5d61ea8b4b4b2c6e6'
SUBJECTS = ('nix', 'georg')
REGIONS = ('whole_heart', 'LV', 'RV', 'LA', 'RA')
VOLUME_KEYS = tuple(f'{r}_volume_mL' for r in REGIONS)
SCENARIOS = (
    ('main', 0.10, 0.40),
    ('early', 0.08, 0.38),
    ('late', 0.12, 0.42),
    ('short', 0.10, 0.35),
    ('long', 0.10, 0.45),
)
# Явный список агрегатов и документов. Пути масок из JSON не открываются.
SOURCE_PATHS = {
    'dataset': SINGLE / 'ct_dataset/dataset.json',
    'qc_json': SINGLE / 'ct_dataset/qc.json',
    'qc_readme': SINGLE / 'ct_dataset/QC.md',
    'timing_results': SINGLE / 'ct_timing/results.json',
    'timing_readme': SINGLE / 'ct_timing/README.md',
    'timing_verification': SINGLE / 'timing_verification.json',
    'ct_evidence': REPORT / 'execution_20261026/ct/evidence.md',
    'gating_metadata': ROOT / 'Colab Notebooks/cardiac_4d_segmentation/heart_rr_analysis/cardiac_dicom_metadata_by_subject.csv',
}


def sha(data):
    return hashlib.sha256(data).hexdigest()


def save_json(name, value):
    target = OUT / name
    assert target.parent.resolve() == OUT and target.suffix == '.json'
    target.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf-8')


def save_csv(name, records):
    target = OUT / name
    assert target.parent.resolve() == OUT and target.suffix == '.csv'
    fields = list(dict.fromkeys(k for record in records for k in record))
    with target.open('w', encoding='utf-8-sig', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, lineterminator='\n')
        writer.writeheader()
        for record in records:
            row = {}
            for key in fields:
                value = record.get(key)
                if value is None:
                    value = 'null'
                elif isinstance(value, (list, dict, bool)):
                    value = json.dumps(value, ensure_ascii=False, separators=(',', ':'))
                row[key] = value
            writer.writerow(row)


def safe_ratio(a, b):
    return a / b if b != 0 else None


def residual(row):
    return row['whole_heart_volume_mL'] - sum(row[f'{r}_volume_mL'] for r in ('LV', 'RV', 'LA', 'RA'))


def metrics(a, b):
    result = {}
    for region in REGIONS:
        result[f'{region}_start_mL'] = a[f'{region}_volume_mL']
        result[f'{region}_end_mL'] = b[f'{region}_volume_mL']
    dh = a['whole_heart_volume_mL'] - b['whole_heart_volume_mL']
    dl = a['LV_volume_mL'] - b['LV_volume_mL']
    dr = a['RV_volume_mL'] - b['RV_volume_mL']
    atrial = (b['LA_volume_mL'] + b['RA_volume_mL']) - (a['LA_volume_mL'] + a['RA_volume_mL'])
    res0, res1 = residual(a), residual(b)
    result.update({
        'D_H_mL': dh, 'DL_mL': dl, 'DR_mL': dr, 'DL_plus_DR_mL': dl + dr,
        'A_mL': atrial, 'k_CT': safe_ratio(atrial, dl + dr), 'A0_mL': dh / 2,
        'residual_start_mL': res0, 'residual_end_mL': res1,
        'residual_change_end_minus_start_mL': res1 - res0,
        'sum4_start_mL': a['whole_heart_volume_mL'] - res0,
        'sum4_end_mL': b['whole_heart_volume_mL'] - res1,
        'balance_identity_error_mL': dh - (dl + dr - atrial - (res1 - res0)),
        'both_ventricles_decrease_between_endpoints': dl > 0 and dr > 0,
        'total_atrial_volume_increases_between_endpoints': atrial > 0,
    })
    for name, value in (('DL', dl), ('DR', dr)):
        error = dh / 2 - value
        result[f'A0_error_vs_{name}_mL'] = error
        result[f'A0_abs_error_vs_{name}_mL'] = abs(error)
        result[f'A0_error_vs_{name}_percent_of_abs_reference'] = safe_ratio(100 * error, abs(value))
    return result


def interpolate(rows, phase_percent):
    """Линейная интерполяция пяти объёмов внутри одного RR; без экстраполяции."""
    if not rows[0]['phase_percent'] <= phase_percent <= rows[-1]['phase_percent']:
        raise ValueError('Фаза находится вне покрытия данного RR')
    for row in rows:
        if phase_percent == row['phase_percent']:
            return dict(row), {'left_record_id': row['record_id'], 'right_record_id': row['record_id'],
                               'left_phase_percent': phase_percent, 'right_phase_percent': phase_percent,
                               'weight_right': 0.0, 'method': 'exact_sample'}
    for a, b in zip(rows, rows[1:]):
        if a['phase_percent'] < phase_percent < b['phase_percent']:
            w = (phase_percent - a['phase_percent']) / (b['phase_percent'] - a['phase_percent'])
            result = dict(a)
            result.update({key: a[key] + w * (b[key] - a[key]) for key in VOLUME_KEYS})
            result.update({'phase_percent': phase_percent, 'phase_fraction': phase_percent / 100,
                           'record_id': None, 'phase_id': None,
                           'time_after_own_R_ms': phase_percent / 100 * a['rr_interval_ms']})
            return result, {'left_record_id': a['record_id'], 'right_record_id': b['record_id'],
                            'left_phase_percent': a['phase_percent'], 'right_phase_percent': b['phase_percent'],
                            'weight_right': w, 'method': 'piecewise_linear_within_same_RR'}
    raise AssertionError('Не найдена пара соседних фаз')


def interval(rows, i, j, kind):
    a, b = rows[i], rows[j]
    return {
        'interval_id': f"{a['subject_id']}/RR{a['cycle_index']}/{a['phase_id']}->{b['phase_id']}",
        'kind': kind, 'subject_id': a['subject_id'], 'cycle_index': a['cycle_index'],
        'rr_number': a['cycle_index'] + 1, 'rr_interval_ms': a['rr_interval_ms'],
        'start_record_id': a['record_id'], 'end_record_id': b['record_id'],
        'start_phase_percent': a['phase_percent'], 'end_phase_percent': b['phase_percent'],
        'start_phase_fraction': a['phase_fraction'], 'end_phase_fraction': b['phase_fraction'],
        'start_time_after_own_R_ms': a['time_after_own_R_ms'],
        'end_time_after_own_R_ms': b['time_after_own_R_ms'],
        'duration_ms': b['time_after_own_R_ms'] - a['time_after_own_R_ms'],
        'n_adjacent_intervals': j - i, 'n_sampled_phases': j - i + 1,
        'all_adjacent_steps_joint_decrease': all(
            x['LV_volume_mL'] > y['LV_volume_mL'] and x['RV_volume_mL'] > y['RV_volume_mL']
            for x, y in zip(rows[i:j], rows[i + 1:j + 1])),
        'touches_coverage_start': i == 0, 'touches_coverage_end': j == len(rows) - 1,
        'source_record_ids': [r['record_id'] for r in rows[i:j + 1]],
        'source_flags': sorted({flag for r in rows[i:j + 1] for flag in r['flags']}),
        **metrics(a, b),
    }


def main():
    raw = {key: path.read_bytes() for key, path in SOURCE_PATHS.items()}
    sources = {key: {'path_from_repository_root': path.relative_to(ROOT).as_posix(),
                     'sha256': sha(raw[key]), 'bytes': len(raw[key])}
               for key, path in SOURCE_PATHS.items()}
    dataset = json.loads(raw['dataset'])
    qc = json.loads(raw['qc_json'])
    timing = json.loads(raw['timing_results'])
    historical_verification = json.loads(raw['timing_verification'])
    assert sources['dataset']['sha256'] == EXPECTED_DATASET_SHA256 == timing['input_sha256']
    assert sources['timing_results']['sha256'] == historical_verification['artifact_sha256']['ct_timing/results.json']
    assert len(dataset['rows']) == qc['phase_count'] == 39
    assert dataset['units']['volume'] == 'mL' and dataset['units']['time'] == 'ms'
    assert len({r['record_id'] for r in dataset['rows']}) == 39
    phases = []
    keys = ('record_id', 'subject_id', 'phase_id', 'cycle_index', 'nominal_phase_percent',
            'phase_percent', 'rr_interval_ms', 'time_from_first_r_ms', 'temporal_resolution_ms',
            *VOLUME_KEYS, 'scientific_status', 'flags')
    for index, src in enumerate(dataset['rows']):
        row = {key: src[key] for key in keys}
        assert all(math.isfinite(row[k]) for k in VOLUME_KEYS)
        assert row['nominal_phase_percent'] == row['phase_percent'] + 100 * row['cycle_index']
        row.update({
            'dataset_row_index_zero_based': index,
            'analysis_in_scope': row['subject_id'] in SUBJECTS,
            'rr_number': row['cycle_index'] + 1,
            'phase_fraction': row['phase_percent'] / 100,
            'time_after_own_R_ms': row['rr_interval_ms'] * row['phase_percent'] / 100,
            'sum4chambers_mL': sum(row[f'{r}_volume_mL'] for r in ('LV', 'RV', 'LA', 'RA')),
            'whole_minus_sum4chambers_mL': residual(row),
        })
        phases.append(row)
    grouped = defaultdict(list)
    for row in phases:
        if row['analysis_in_scope']:
            grouped[(row['subject_id'], row['cycle_index'])].append(row)
    groups = sorted(grouped, key=lambda x: (SUBJECTS.index(x[0]), x[1]))
    adjacent, runs, coverage, scenarios = [], [], [], []
    metric_keys = list(metrics(phases[0], phases[1]))
    qc_cycles = {(c['subject_id'], c['cycle_index']): c for c in qc['cycles']}
    for group in groups:
        rows = sorted(grouped[group], key=lambda r: r['phase_percent'])
        assert len({r['rr_interval_ms'] for r in rows}) == 1
        assert all(b['phase_percent'] > a['phase_percent'] for a, b in zip(rows, rows[1:]))
        origins = [r['time_from_first_r_ms'] - r['time_after_own_R_ms'] for r in rows]
        assert max(origins) - min(origins) < 1e-6
        assert [rows[0]['phase_percent'], rows[-1]['phase_percent']] == qc_cycles[group]['phase_coverage_percent']
        rr = rows[0]['rr_interval_ms']
        steps = [interval(rows, i, i + 1, 'adjacent') for i in range(len(rows) - 1)]
        adjacent.extend(steps)
        begin = None
        for i, step in enumerate(steps):
            if step['all_adjacent_steps_joint_decrease']:
                if begin is None:
                    begin = i
            elif begin is not None:
                runs.append(interval(rows, begin, i, 'maximal_joint_decrease'))
                begin = None
        if begin is not None:
            runs.append(interval(rows, begin, len(rows) - 1, 'maximal_joint_decrease'))
        coverage.append({
            'subject_id': group[0], 'cycle_index': group[1], 'rr_number': group[1] + 1,
            'rr_interval_ms': rr, 'phase_count': len(rows),
            'start_phase_percent': rows[0]['phase_percent'], 'end_phase_percent': rows[-1]['phase_percent'],
            'reconstruction_step_min_ms': min(s['duration_ms'] for s in steps),
            'reconstruction_step_max_ms': max(s['duration_ms'] for s in steps),
            'temporal_resolution_ms': sorted({r['temporal_resolution_ms'] for r in rows}),
            'complete_ED_ES_confirmed': False,
        })
        for name, start, end in SCENARIOS:
            p0, p1 = 100 * start, 100 * end
            covered = rows[0]['phase_percent'] <= p0 < p1 <= rows[-1]['phase_percent']
            missing = []
            if p0 < rows[0]['phase_percent']:
                missing.append('start_before_first_sample')
            if p1 > rows[-1]['phase_percent']:
                missing.append('end_after_last_sample')
            item = {
                'scenario_id': name, 'is_proposed_main': name == 'main',
                'subject_id': group[0], 'cycle_index': group[1], 'rr_number': group[1] + 1,
                'rr_interval_ms': rr, 'start_phase_fraction': start, 'end_phase_fraction': end,
                'start_phase_percent': p0, 'end_phase_percent': p1,
                'requested_start_time_after_own_R_ms': start * rr,
                'requested_end_time_after_own_R_ms': end * rr,
                'requested_duration_ms': (end - start) * rr,
                'coverage_start_phase_percent': rows[0]['phase_percent'],
                'coverage_end_phase_percent': rows[-1]['phase_percent'],
                'whole_interval_within_one_RR': covered,
                'unavailability_reasons': missing,
                'reference': None,
            }
            if covered:
                a, ba = interpolate(rows, p0)
                b, bb = interpolate(rows, p1)
                support = [a] + [r for r in rows if p0 < r['phase_percent'] < p1] + [b]
                support_ids = list(dict.fromkeys([ba['left_record_id'], ba['right_record_id']]
                    + [r['record_id'] for r in rows if p0 < r['phase_percent'] < p1]
                    + [bb['left_record_id'], bb['right_record_id']]))
                item['reference'] = {
                    'start_interpolation': ba, 'end_interpolation': bb,
                    'support_record_ids': support_ids,
                    'source_flags': sorted({f for r in rows if r['record_id'] in support_ids for f in r['flags']}),
                    'joint_decrease_throughout_interpolated_interval': all(
                        x['LV_volume_mL'] > y['LV_volume_mL'] and x['RV_volume_mL'] > y['RV_volume_mL']
                        for x, y in zip(support, support[1:])),
                    **metrics(a, b),
                }
            scenarios.append(item)
    assert len(adjacent) == 27 - 4 == 23 and len(runs) == 4 and len(scenarios) == 20
    assert sum(s['reference'] is not None for s in scenarios) == 5
    check_pair = next(r for r in runs if r['subject_id'] == 'nix' and r['cycle_index'] == 0)
    expected_rounded = {'A0_mL': 25.56979, 'DL_mL': 39.72809, 'DR_mL': 74.70006}
    assert all(abs(check_pair[key] - value) < 0.000005 for key, value in expected_rounded.items())
    gating = list(csv.DictReader(io.StringIO(raw['gating_metadata'].decode('utf-8-sig'))))
    georg = next(row for row in gating if row['subject'] == 'georg')
    gating_keys = ('rr_intervals_ms', 'heart_rate_from_rpeaks_bpm', 'avg_heart_rate_for_image_bpm_and_image_count',
                   'ecg_report_available', 'digital_waveform_sequence_available', 'interpretation_status')
    result = {
        'schema': 'scorpion_sv_independent_ct_reference_v1',
        'scientific_status': 'exploratory_hypothesis_not_validated',
        'purpose_ru': 'Независимая КТ-проверка гипотезы об изменении объёма предсердий; электрическая модель не настраивается.',
        'source_dataset_phase_count': 39, 'analysis_phase_count': 27, 'analysis_subjects': list(SUBJECTS),
        'full_phase_table_scope': 'all_39_source_phases; Adam_retained_only_for_source_completeness',
        'units': {'volume': 'mL', 'time': 'ms', 'phase_fraction': 'fraction_of_own_RR', 'k_CT': 'dimensionless'},
        'definitions': {
            'D_H_mL': 'whole_start - whole_end', 'DL_mL': 'LV_start - LV_end', 'DR_mL': 'RV_start - RV_end',
            'A_mL': '(LA_end + RA_end) - (LA_start + RA_start)',
            'k_CT': 'A / (DL + DR); null exactly when denominator = 0', 'A0_mL': 'D_H / 2',
            'A0_error_vs_D_mL': 'A0 - D; D = DL or DR',
            'A0_error_vs_D_percent_of_abs_reference': '100 * (A0 - D) / abs(D); null when D = 0',
            'residual_mL': 'whole - LV - RV - LA - RA',
            'residual_change_end_minus_start_mL': 'residual_end - residual_start',
            'balance_identity': 'D_H = DL + DR - A - (residual_end - residual_start)',
            'maximal_joint_decrease': 'maximal consecutive adjacent series with DL > 0 and DR > 0 at every step; no joining across RR; no smoothing or significance threshold',
            'interpolation': 'V(p) = V(left) + (p-left)/(right-left) * (V(right)-V(left)); five volumes separately, within one RR',
            'missing_csv': 'literal null; JSON uses null; no empty or zero substitution',
        },
        'scenario_protocol': {
            'proposed_main_window_fraction': [0.10, 0.40],
            'variants_fraction': [[a, b] for _, a, b in SCENARIOS[1:]],
            'selection_basis': 'user_specified_systolic_window_duration_scenario_not_CT_optimisation',
            'valve_event_claim': False, 'CT_driven_timing_fit': False,
            'partial_CT_intervals_treated_as_full_SV': False, 'A1_correction_applied': False,
            'cross_RR_stitching': False, 'extrapolation': False,
            'note_ru': 'Совпадение фазовых долей между сессиями не устанавливает синхронность КТ и Scorpion.',
        },
        'georg_timing_source': {
            'source_id': 'gating_metadata', 'source_row_1based_including_header': 4,
            'verbatim_fields': {k: georg[k] for k in gating_keys},
            'interpretation_ru': 'Короткий и длинный триггерные интервалы 491 и 1159 мс; причина различия не установлена. Цифровая ЭКГ и графический ЭКГ-отчёт для Georg в данном источнике отсутствуют; диагноз по этой паре не назначается.',
        },
        'limitations_ru': [
            'Объёмы получены из сохранённых автоматических масок без экспертного принятия; анатомическая неопределённость неизвестна.',
            'Касание whole-heart границы изображения во всех фазах Nix допускает обрезку; величина ошибки не установлена.',
            'У Georg пять прежних КТ-томов отклонены при QC; использованы прежние агрегаты с сохранённой связью с хэшами масок и манифестом восстановления.',
            'Номинальное временное разрешение около 140 мс; меньший шаг реконструкций не делает кадры независимыми.',
            'Покрытие каждого RR неполное; границы максимальных серий описывают имеющиеся точки и не устанавливают ED/ES или клапанные события.',
            'Линейная интерполяция является расчётным допущением и не повышает временное разрешение.',
            'Остаток whole минус сумма четырёх камер не объявляется чистым миокардом; его изменение не обнуляется.',
            'Балансовое равенство следует из определений и служит арифметической проверкой, а не независимой физиологической валидацией.',
            'Первичные массивы не открывались; их хэши унаследованы, а не проверены заново. Исторический исходник производителя геометрии полностью не восстановлен по QC.',
        ],
        'sources': sources, 'coverage': coverage, 'phases': phases,
        'phase_source_locators': {r['record_id']: {
            'source_rows_inherited': r['source_rows'],
            'mask_metadata_inherited_not_rechecked': {region: {
                k: r['provenance'][region][k]
                for k in ('mask_root_alias', 'mask_relative_path', 'mask_sha256', 'touches_source_image_boundary')}
                for region in REGIONS}}
            for r in dataset['rows']},
        'adjacent_intervals': adjacent, 'maximal_joint_decrease_intervals': runs,
        'scenario_references': scenarios,
        'requested_nix_14_to_43_check': {'expected_rounded_mL': expected_rounded, 'actual': check_pair, 'passed': True},
    }
    save_csv('phase_table.csv', phases)
    save_csv('rr_coverage.csv', coverage)
    save_csv('adjacent_intervals.csv', adjacent)
    save_csv('maximal_joint_decrease.csv', runs)
    flat_scenarios = []
    for item in scenarios:
        flat = {key: value for key, value in item.items() if key != 'reference'}
        ref = item['reference']
        flat.update({key: ref[key] if ref else None for key in metric_keys})
        for key in ('start_interpolation', 'end_interpolation', 'support_record_ids', 'source_flags',
                    'joint_decrease_throughout_interpolated_interval'):
            flat[key] = ref[key] if ref else None
        flat_scenarios.append(flat)
    save_csv('scenario_references.csv', flat_scenarios)
    save_json('ct_reference.json', result)
    # Повторно читаются только те же разрешённые агрегаты и документы.
    assert all(sha(path.read_bytes()) == sources[key]['sha256'] for key, path in SOURCE_PATHS.items())
    output_names = ['phase_table.csv', 'rr_coverage.csv', 'adjacent_intervals.csv',
                    'maximal_joint_decrease.csv', 'scenario_references.csv', 'ct_reference.json']
    save_json('provenance.json', {
        'schema': 'ct_reference_provenance_v1', 'created_utc': datetime.now(timezone.utc).isoformat(),
        'python_version': sys.version, 'inputs': sources,
        'analysis_code': {'path': Path(__file__).name, 'sha256': sha(Path(__file__).read_bytes())},
        'outputs': {name: {'sha256': sha((OUT / name).read_bytes()), 'bytes': (OUT / name).stat().st_size}
                    for name in output_names},
        'write_scope': OUT.relative_to(ROOT).as_posix(),
        'primary_arrays_read': False, 'primary_array_hashes_rechecked': False, 'FEM_executed': False,
        'electric_model_fitted': False, 'source_bytes_unchanged_during_run': True,
    })
    print(json.dumps({'phases': len(phases), 'selected_phases': 27, 'adjacent': len(adjacent),
                      'maximal_runs': len(runs), 'scenarios': len(scenarios),
                      'covered_scenarios': sum(s['reference'] is not None for s in scenarios)}, ensure_ascii=False))


if __name__ == '__main__':
    main()
