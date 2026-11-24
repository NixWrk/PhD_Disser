"""Отдельная арифметическая проверка; исходный расчётный модуль не импортируется."""
import csv
import hashlib
import json
import re
from collections import defaultdict
from datetime import datetime, timezone
from decimal import Decimal, getcontext
from pathlib import Path

getcontext().prec = 40
OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[3]
TOL = Decimal('1e-9')
count = 0
max_error = Decimal(0)


def read_decimal(path):
    return json.loads(path.read_text(encoding='utf-8'), parse_float=Decimal)


def close(actual, expected):
    global count, max_error
    if expected is None:
        assert actual is None
    else:
        error = abs(Decimal(str(actual)) - expected)
        assert error <= TOL, (actual, expected, error)
        max_error = max(max_error, error)
    count += 1


def calculate(a, b):
    regions = ('whole_heart', 'LV', 'RV', 'LA', 'RA')
    losses = {r: a[r + '_volume_mL'] - b[r + '_volume_mL'] for r in regions}
    atria = -losses['LA'] - losses['RA']
    dh, dl, dr = (losses[r] for r in ('whole_heart', 'LV', 'RV'))
    sum0 = sum(a[r + '_volume_mL'] for r in regions[1:])
    sum1 = sum(b[r + '_volume_mL'] for r in regions[1:])
    res0 = a['whole_heart_volume_mL'] - sum0
    res1 = b['whole_heart_volume_mL'] - sum1
    values = dict(D_H_mL=dh, DL_mL=dl, DR_mL=dr, DL_plus_DR_mL=dl + dr, A_mL=atria,
                  k_CT=atria / (dl + dr) if dl + dr else None, A0_mL=dh / 2,
                  residual_start_mL=res0, residual_end_mL=res1,
                  residual_change_end_minus_start_mL=res1 - res0,
                  sum4_start_mL=sum0, sum4_end_mL=sum1, balance_identity_error_mL=Decimal(0))
    for r in regions:
        values[r + '_start_mL'] = a[r + '_volume_mL']
        values[r + '_end_mL'] = b[r + '_volume_mL']
    for label, reference in (('DL', dl), ('DR', dr)):
        error = dh / 2 - reference
        values['A0_error_vs_' + label + '_mL'] = error
        values['A0_abs_error_vs_' + label + '_mL'] = abs(error)
        values['A0_error_vs_' + label + '_percent_of_abs_reference'] = 100 * error / abs(reference) if reference else None
    return values


def sample(rows, phase):
    exact = next((r for r in rows if r['phase_percent'] == phase), None)
    if exact is not None:
        return exact, exact, exact, Decimal(0)
    left = max((r for r in rows if r['phase_percent'] < phase), key=lambda r: r['phase_percent'])
    right = min((r for r in rows if r['phase_percent'] > phase), key=lambda r: r['phase_percent'])
    weight = (phase - left['phase_percent']) / (right['phase_percent'] - left['phase_percent'])
    assert 0 < weight < 1 and left['cycle_index'] == right['cycle_index']
    row = {key: (1 - weight) * left[key] + weight * right[key]
           for key in ('whole_heart_volume_mL', 'LV_volume_mL', 'RV_volume_mL', 'LA_volume_mL', 'RA_volume_mL')}
    return row, left, right, weight


def main():
    result = read_decimal(OUT / 'ct_reference.json')
    manifest = json.loads((OUT / 'provenance.json').read_text(encoding='utf-8'))
    for source in manifest['inputs'].values():
        path = ROOT / source['path_from_repository_root']
        assert hashlib.sha256(path.read_bytes()).hexdigest() == source['sha256']
    for filename, info in manifest['outputs'].items():
        assert hashlib.sha256((OUT / filename).read_bytes()).hexdigest() == info['sha256']
    assert hashlib.sha256((OUT / 'analyze_ct_reference.py').read_bytes()).hexdigest() == manifest['analysis_code']['sha256']
    dataset = read_decimal(ROOT / manifest['inputs']['dataset']['path_from_repository_root'])
    originals = {r['record_id']: r for r in dataset['rows']}
    assert len(originals) == len(result['phases']) == 39
    groups = defaultdict(list)
    for phase in result['phases']:
        src = originals[phase['record_id']]
        for key in ('whole_heart_volume_mL', 'LV_volume_mL', 'RV_volume_mL', 'LA_volume_mL', 'RA_volume_mL'):
            close(phase[key], src[key])
        sum4 = sum(src[k + '_volume_mL'] for k in ('LV', 'RV', 'LA', 'RA'))
        close(phase['sum4chambers_mL'], sum4)
        close(phase['whole_minus_sum4chambers_mL'], src['whole_heart_volume_mL'] - sum4)
        close(phase['time_after_own_R_ms'], src['phase_percent'] * src['rr_interval_ms'] / 100)
        assert phase['analysis_in_scope'] == (src['subject_id'] in ('nix', 'georg'))
        if phase['analysis_in_scope']:
            groups[(src['subject_id'], src['cycle_index'])].append(src)
    expected_adjacent, expected_runs = set(), set()
    for group, rows in groups.items():
        rows.sort(key=lambda r: r['phase_percent'])
        for a, b in zip(rows, rows[1:]):
            expected_adjacent.add((a['record_id'], b['record_id']))
        # Перебор всех отрезков: оставляются только нерасширяемые серии.
        falls = [a['LV_volume_mL'] > b['LV_volume_mL'] and a['RV_volume_mL'] > b['RV_volume_mL']
                 for a, b in zip(rows, rows[1:])]
        for i in range(len(rows) - 1):
            for j in range(i + 1, len(rows)):
                if all(falls[i:j]) and (i == 0 or not falls[i - 1]) and (j == len(rows) - 1 or not falls[j]):
                    expected_runs.add((rows[i]['record_id'], rows[j]['record_id']))
    assert len(expected_adjacent) == 23 and len(expected_runs) == 4
    for name, expected in (('adjacent_intervals', expected_adjacent), ('maximal_joint_decrease_intervals', expected_runs)):
        actual = result[name]
        assert len(actual) == len(expected)
        assert {(r['start_record_id'], r['end_record_id']) for r in actual} == expected
        for row in actual:
            a, b = originals[row['start_record_id']], originals[row['end_record_id']]
            assert (a['subject_id'], a['cycle_index']) == (b['subject_id'], b['cycle_index'])
            for key, expected_value in calculate(a, b).items():
                close(row[key], expected_value)
    expected_windows = {('main', Decimal('.10'), Decimal('.40')), ('early', Decimal('.08'), Decimal('.38')),
                        ('late', Decimal('.12'), Decimal('.42')), ('short', Decimal('.10'), Decimal('.35')),
                        ('long', Decimal('.10'), Decimal('.45'))}
    assert len(result['scenario_references']) == 20
    assert {(s['scenario_id'], s['start_phase_fraction'], s['end_phase_fraction']) for s in result['scenario_references']} == expected_windows
    covered_count = 0
    for item in result['scenario_references']:
        rows = groups[(item['subject_id'], item['cycle_index'])]
        p0, p1 = item['start_phase_fraction'] * 100, item['end_phase_fraction'] * 100
        covered = rows[0]['phase_percent'] <= p0 < p1 <= rows[-1]['phase_percent']
        assert item['whole_interval_within_one_RR'] == covered
        if not covered:
            assert item['reference'] is None
            continue
        covered_count += 1
        assert item['subject_id'] == 'georg' and item['cycle_index'] == 1
        first, last = sample(rows, p0), sample(rows, p1)
        ref = item['reference']
        for key, expected_value in calculate(first[0], last[0]).items():
            close(ref[key], expected_value)
        for label, (_, left, right, weight) in (('start_interpolation', first), ('end_interpolation', last)):
            bracket = ref[label]
            assert bracket['left_record_id'] == left['record_id'] and bracket['right_record_id'] == right['record_id']
            close(bracket['weight_right'], weight)
        assert ref['joint_decrease_throughout_interpolated_interval'] is False
    assert covered_count == 5
    # Сверка всех значений CSV с JSON, включая явные null.
    plain = json.loads((OUT / 'ct_reference.json').read_text(encoding='utf-8'))
    csv_pairs = {'phase_table.csv': plain['phases'], 'rr_coverage.csv': plain['coverage'],
                 'adjacent_intervals.csv': plain['adjacent_intervals'],
                 'maximal_joint_decrease.csv': plain['maximal_joint_decrease_intervals']}
    scenarios = []
    for item in plain['scenario_references']:
        scenarios.append({**{k: v for k, v in item.items() if k != 'reference'}, **(item['reference'] or {})})
    csv_pairs['scenario_references.csv'] = scenarios
    for filename, expected_rows in csv_pairs.items():
        with (OUT / filename).open(encoding='utf-8-sig', newline='') as handle:
            actual_rows = list(csv.DictReader(handle))
        assert len(actual_rows) == len(expected_rows)
        for actual, expected in zip(actual_rows, expected_rows):
            for key, text in actual.items():
                value = expected.get(key)
                if value is None:
                    assert text == 'null'
                elif isinstance(value, (list, dict, bool)):
                    assert json.loads(text) == value
                elif isinstance(value, (float, int)):
                    close(Decimal(text), Decimal(str(value)))
                else:
                    assert text == value
    for key, expected in {'A0_mL': Decimal('25.56979'), 'DL_mL': Decimal('39.72809'), 'DR_mL': Decimal('74.70006')}.items():
        actual = result['requested_nix_14_to_43_check']['actual'][key]
        assert abs(actual - expected) < Decimal('0.000005')
    readme = (OUT / 'README.md').read_text(encoding='utf-8')
    for target in re.findall(r'\]\(([^)]+)\)', readme):
        if target != 'verification.json':
            assert (OUT / target.strip('<>')).resolve().is_file(), target
    support_names = ['README.md', 'analyze_ct_reference.py', 'verify_ct_reference.py', 'provenance.json']
    report = {
        'status': 'passed_numerical_checks_not_anatomical_or_physiological_validation',
        'checked_utc': datetime.now(timezone.utc).isoformat(),
        'independent_method': 'decimal_40_digits_from_source_JSON; analysis_module_not_imported',
        'tolerance': str(TOL), 'numeric_comparisons': count, 'max_absolute_numeric_difference': str(max_error),
        'phase_count': 39, 'analysis_phase_count': 27, 'RR_count': 4, 'adjacent_interval_count': 23,
        'maximal_joint_decrease_count': 4, 'scenario_count': 20, 'covered_scenario_count': 5,
        'null_scenario_count': 15, 'source_hashes_verified': 8,
        'checks_passed': ['source_and_output_hashes', 'all_phase_volumes_and_times',
                          'no_cross_RR_intervals', 'all_adjacent_pairs_present', 'maximal_runs_exhaustive_enumeration',
                          'all_interval_arithmetic', 'whole_window_coverage', 'interpolation_values_and_brackets',
                          'all_out_of_coverage_references_null', 'requested_Nix_rounded_values',
                          'all_CSV_values_equal_JSON', 'README_local_links'],
        'support_sha256': {name: hashlib.sha256((OUT / name).read_bytes()).hexdigest() for name in support_names},
        'data_output_sha256': {name: value['sha256'] for name, value in manifest['outputs'].items()},
        'write_scope': OUT.relative_to(ROOT).as_posix(),
    }
    (OUT / 'verification.json').write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print(json.dumps({k: report[k] for k in ('status', 'numeric_comparisons', 'max_absolute_numeric_difference')}, ensure_ascii=False))


if __name__ == '__main__':
    main()
