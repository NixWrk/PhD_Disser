"""Паспорт существующих геометрии и FEM; исходники читаются, решатель не вызывается."""
from pathlib import Path
import csv
import hashlib
import json
import math
from datetime import datetime, timezone
from collections import defaultdict

import numpy as np
from scipy.io import loadmat, whosmat

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[3]
BASE = ROOT / 'Experiments/scorpion_20261022/derived/exploratory/fem_smart_20261026'
WANTED = {'nik': ['SCV2-N-001', 'SCV2-N-005', 'SCV2-N-006'],
          'georg': ['SCV2-G-003', 'SCV2-G-007', 'SCV2-G-008', 'SCV2-G-009', 'SCV2-G-010']}
SESSION = {'nik': '2026-10-22', 'georg': '2026-10-05'}
MODEL = {'nik': 'nik_ct_pipeline_v5', 'georg': 'georg_ct_pipeline_v2'}
sources, parameters, artifacts, cases, contacts, shifts, models = {}, [], [], [], [], [], {}
checks = []


def digest(path):
    with Path(path).open('rb') as handle:
        return hashlib.file_digest(handle, 'sha256').hexdigest()


def relative(path):
    path = Path(path).resolve()
    return path.relative_to(ROOT).as_posix() if path.is_relative_to(ROOT) else str(path)


def register(path, kind='metadata', expected=None):
    path = Path(path).resolve()
    key = relative(path)
    if key not in sources:
        sources[key] = {'path_from_repository_root': key, 'sha256': digest(path),
                        'bytes': path.stat().st_size, 'kind': kind, 'sha256_recomputed': True}
    if expected is not None:
        assert sources[key]['sha256'] == expected, ('source_hash_mismatch', key)
    return key


def read(path):
    register(path)
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def write_json(name, value):
    path = OUT / name
    assert path.parent.resolve() == OUT
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf-8')


def write_csv(name, rows):
    keys = list(dict.fromkeys(k for row in rows for k in row))
    with (OUT / name).open('w', encoding='utf-8-sig', newline='') as handle:
        writer = csv.DictWriter(handle, keys, lineterminator='\n')
        writer.writeheader()
        for row in rows:
            writer.writerow({k: 'null' if row.get(k) is None else
                             json.dumps(row[k], ensure_ascii=False, separators=(',', ':'))
                             if isinstance(row[k], (dict, list, bool)) else row[k] for k in keys})


def unit(name):
    if 'ohm_m2' in name or 'ohm_m^2' in name: return 'ohm*m^2'
    if 'ohm_m' in name: return 'ohm*m'
    if 'mm3' in name: return 'mm^3'
    if 'mm2' in name: return 'mm^2'
    if '_ml' in name.lower(): return 'mL'
    if '_mm' in name: return 'mm'
    if 'ohm' in name: return 'ohm'
    if '_hz' in name: return 'Hz'
    if name.endswith('_A'): return 'A'
    if name.endswith('_deg'): return 'deg'
    if 'seconds' in name: return 's'
    return None


PURPOSES = {
    'configuration': 'Воспроизводимость сохранённой геометрии; настройки не считаются измеренной анатомией.',
    'CT': 'Происхождение индивидуальной КТ и тканевых областей.',
    'mesh': 'Описание сетки и численного контроля без заявления о глобальной сходимости.',
    'integration': 'Сравнение интегрирования тканевых долей на неизменной сетке.',
    'materials': 'Назначение пяти электрических областей и архивных фиксированных свойств.',
    'contact': 'Конечная контактная площадка, её положение и дискретизация.',
    'case': 'Связь экспериментальной записи, монтажа, групп тока и измерения.',
    'heart': 'Статическая опора целого сердца и сохранённые сферические варианты.',
    'placement': 'Сохранённый тест смещения контактов и причина его отказа.',
    'QC': 'Архивная численная проверка; не физиологическая валидация.',
    'profile': 'Различение анатомического профиля и скалярного параметра двуслойной модели.',
    'scope': 'Границы текущей FEM-постановки и разрешённых условных вычислений.',
}


def add(subject, category, parameter, value, source, locator, status='estimated', mode='fixed',
        definition=None, units=None, range_or_nodes=None, supporting=None, evidence='available'):
    key = register(source)
    assert status in ('measured', 'CT', 'estimated', 'literature', 'assumption', None)
    assert mode in ('fixed', 'fitted', 'tested', None)
    parameters.append({
        'study': 'Scorpion_v2_ownCT_FEM', 'subject': subject, 'session': SESSION.get(subject),
        'model': MODEL.get(subject), 'category': category, 'parameter': parameter,
        'definition': definition or f'Сохранённое поле {locator}; контекст: {category}.',
        'unit': units if units is not None else unit(parameter), 'value': value,
        'range_or_nodes': range_or_nodes, 'source': key, 'source_sha256': sources[key]['sha256'],
        'source_locator': locator, 'status': status, 'fixed_or_fitted_or_tested': mode,
        'purpose': PURPOSES[category], 'evidence_status': evidence,
        'supporting_sources': supporting or [],
    })


def flatten(subject, category, value, source, prefix='', pointer='', status='estimated', mode='fixed'):
    if isinstance(value, dict):
        for key, item in value.items():
            flatten(subject, category, item, source, f'{prefix}.{key}'.strip('.'), f'{pointer.rstrip("/")}/{key}', status, mode)
    elif isinstance(value, list) and value and isinstance(value[0], dict):
        for index, item in enumerate(value):
            flatten(subject, category, item, source, f'{prefix}[{index}]', f'{pointer.rstrip("/")}/{index}', status, mode)
    else:
        add(subject, category, prefix, value, source, pointer, status, mode)


def artifact(subject, model, path, expected_sha, source, locator, role):
    path = Path(path)
    # Только метаданные наличия. Содержимое матриц материалов и CEM здесь не читается.
    artifacts.append({'subject': subject, 'model': model, 'role': role,
                      'path': relative(path), 'exists': path.is_file(),
                      'bytes': path.stat().st_size if path.is_file() else None,
                      'sha256': expected_sha, 'sha256_status': 'inherited_from_manifest_not_recomputed',
                      'source': register(source), 'source_sha256': sources[relative(source)]['sha256'],
                      'source_locator': locator})


def main():
    scope = {
        'date': '2026-11-09', 'authority': 'explicit_current_task_instruction',
        'main_method': 'FEM_only', 'two_layer_model_role': 'comparison_only',
        'h_is_scalar_FEM_input': False, 'conditional_computations_authorized': True,
        'authorization_is_validation': False, 'old_calculation_modified': False,
        'new_FEM_solutions': False, 'rho_inverse_analysis': False,
        'raw_medical_arrays_read_or_copied': False,
        'MAT_read_scope': 'existing_mesh.mat: nodes_mm and boundary only, read-only',
        'unknown_values': 'null; no inferred measured contact positions or individual tissue properties',
        'new_F2_context_from_current_user': {
            'execution_status': 'running_reported_by_user_not_checked_here',
            'PID_reported_by_user': 12336,
            'wrapper': 'sphere parts and canonical trkg4_lateral_cem_response',
            'free_materials': ['soft_background', 'lung'],
            'fixed_materials': ['bone', 'fat', 'heart'],
            'scope': 'user_declared_new_scenario_not_an_existing_result_audited_here',
        },
    }
    write_json('scope.json', scope)
    scope_path = OUT / 'scope.json'
    for subject in WANTED:
        flatten(subject, 'scope', scope, scope_path, status='assumption')
        folder = BASE / subject
        file_names = {
            'configuration': 'configuration.local.json', 'model_sources': 'model_sources.local.json',
            'preparation': 'materials/preparation.local.json', 'inventory': 'materials/material_inventory.local.json',
            'mesh_qc': 'materials/mesh_quality.local.json', 'input': 'cem_contacts_input/cem_contacts_input.local.json',
            'source_contacts': 'cem_contacts_input/source_contacts.local.json',
            'cem_manifest': 'cem/cem_contacts_manifest.local.json', 'cem_qc': 'cem/cem_contacts_qc.local.json',
            'electrical_inputs': 'electrical_inputs.local.json', 'forward': 'electrical/forward.local.json',
            'FD': 'electrical/derivative_checks.local.json', 'reference': 'reference_materials.local.json',
            'heart_config': 'heart_pilot_config.local.json', 'heart_plan': 'heart_pilot/plan.local.json',
            'heart_summary': 'heart_pilot_summary.local.json', 'placement': 'placement_prepared/contact_plan.local.json',
        }
        paths = {key: folder / name for key, name in file_names.items()}
        data = {key: read(path) for key, path in paths.items()}
        cfg, prep, inv, mq = (data[k] for k in ('configuration', 'preparation', 'inventory', 'mesh_qc'))
        ci, cq, forward, hp = (data[k] for k in ('input', 'cem_qc', 'forward', 'heart_plan'))
        for k in cfg:
            flatten(subject, 'configuration', cfg[k], paths['configuration'], k, '/' + k, 'assumption')
        flatten(subject, 'configuration', prep['completed_geometry_settings'], paths['preparation'],
                'completed_geometry_settings', '/completed_geometry_settings', 'assumption')
        flatten(subject, 'CT', prep['ct_provenance'], paths['preparation'], 'ct_provenance', '/ct_provenance', 'CT')
        flatten(subject, 'CT', prep['mask_provenance'], paths['preparation'], 'mask_provenance', '/mask_provenance', 'CT')
        flatten(subject, 'CT', data['model_sources'], paths['model_sources'], status='CT')
        flatten(subject, 'mesh', mq, paths['mesh_qc'], mode='tested')
        flatten(subject, 'integration', inv, paths['inventory'], status='CT', mode='tested')
        flatten(subject, 'materials', data['reference'], paths['reference'], status='literature')
        flatten(subject, 'QC', data['FD'], paths['FD'], 'finite_difference', mode='tested')
        for key in ('integration_passed', 'mesh_convergence_proven', 'coverage_complete', 'limited_run',
                    'quantitative_result_accepted', 'tissue_parameters_fitted', 'clinical_validation'):
            add(subject, 'QC', 'baseline.' + key, forward[key], paths['forward'], '/' + key, mode='tested')
        flatten(subject, 'QC', forward['system_checks'], paths['forward'], 'baseline_system', '/system_checks', mode='tested')
        for key in ('frequency_hz', 'current_per_source_A', 'current_amplitude_convention',
                    'own_drive_is_working_source_rule', 'source_relative_phase', 'source_context'):
            value = data['electrical_inputs'].get(key, forward.get(key))
            source = paths['electrical_inputs'] if key in data['electrical_inputs'] else paths['forward']
            flatten(subject, 'case', value, source, key, '/' + key, 'assumption')
        runner_path = ROOT / 'MATLAB_TRKG4_real_subjects/src/run_scorpion_session_fem.m'
        kernel_path = ROOT / 'MATLAB_TRKG4_real_subjects/src/trkg4_lateral_cem_response.m'
        register(runner_path, 'canonical_code')
        register(kernel_path, 'canonical_code', forward['identity']['response_kernel_sha256'])
        for key, value in {
            'port_order': ['TT_drive', 'TT_measure', 'lateral_drive', 'lateral_measure'],
            'unit_port_current_A': 1.0,
            'ttrkg_readout_MATLAB_one_based': [2, 1],
            'lateral_readout_MATLAB_one_based': [4, 3],
            'readout_definition': 'T = P_transpose * U_electrode; own_drive transfer impedance in ohm',
        }.items():
            add(subject, 'case', key, value, runner_path, 'make_ports and forward entry', 'assumption',
                supporting=[{'source': relative(kernel_path), 'sha256': sources[relative(kernel_path)]['sha256']}])
        for name, declared in prep['products'].items():
            artifact(subject, MODEL[subject], folder / 'materials' / name, declared,
                     paths['preparation'], '/products/' + name, 'material_preparation_product')
        for i, product in enumerate(data['cem_manifest']['products']):
            artifact(subject, MODEL[subject], product['path'], product['sha256'], paths['cem_manifest'],
                     '/products/' + str(i), 'CEM_product')
        mesh_path = folder / 'materials/mesh.mat'
        register(mesh_path, 'read_only_MAT_mesh', mq['mesh_sha256'])
        mesh_arrays = loadmat(mesh_path, variable_names=['nodes_mm', 'boundary'])
        nodes, boundary = mesh_arrays['nodes_mm'], mesh_arrays['boundary'].astype(np.int64) - 1
        assert len(nodes) == mq['nodes'] and nodes.shape[1] == 3 and boundary.shape[1] == 3
        assert boundary.min() >= 0 and boundary.max() < len(nodes)
        mat_vars = [{'name': n, 'shape': list(shape), 'class': cl} for n, shape, cl in whosmat(mesh_path)]
        add(subject, 'mesh', 'MAT_variables', mat_vars, mesh_path, 'MAT-header', definition='Имена и размеры переменных существующего MAT; elems не загружается.')
        add(subject, 'mesh', 'node_bounds_LPS_mm', [nodes.min(axis=0).tolist(), nodes.max(axis=0).tolist()], mesh_path,
            'nodes_mm', definition='Покомпонентные границы узлов расчётной сетки, включая модельные руки.', units='mm')
        cm = data['cem_manifest']
        for array_name, array in [('nodes_mm', nodes), ('boundary', boundary + 1)]:
            dtype = '<f8' if array_name == 'nodes_mm' else '<i8'
            actual = hashlib.sha256(np.asarray(array, dtype=dtype).tobytes(order='C')).hexdigest()
            assert actual == cm['mesh_arrays'][array_name]['sha256']
        observations = data['electrical_inputs']['observations']
        case_records = defaultdict(list)
        for rid in WANTED[subject]:
            found = [o for o in observations if o['record_id'] == rid]
            identifiers = {o['case_id'] for o in found}
            assert len(identifiers) == 1 and '' not in identifiers
            case_id = next(iter(identifiers)); case_records[case_id].append(rid)
            role_channels = sorted({(o['role'], o['channel']) for o in found})
            tsc = next(s for s in ci['scenarios'] if s['id'] == case_id + '_ttrkg')
            lsc = next(s for s in ci['scenarios'] if s['id'] == case_id + '_lateral')
            cases.append({'study': 'Scorpion_v2_ownCT_FEM', 'subject': subject, 'session': SESSION[subject],
                          'model': MODEL[subject], 'record_id': rid, 'case_id': case_id,
                          'ttrkg_channel': next(c for role, c in role_channels if role == 'ttrkg'),
                          'lateral_channel': next(c for role, c in role_channels if role == 'lateral'),
                          'CEM_scenario_ids': [tsc['id'], lsc['id']],
                          'nominal_lateral_current_spacing_mm': int(case_id.split('_')[0][1:]),
                          'nominal_lateral_voltage_spacing_mm': int(case_id.split('_')[0][1:]) / 2,
                          'TT_grouping': case_id.split('_')[1], 'current_per_source_A': data['electrical_inputs']['current_per_source_A'],
                          'current_amplitude_convention': data['electrical_inputs']['current_amplitude_convention'],
                          'source_rule': 'own_drive', 'source_relative_phase': data['electrical_inputs']['source_relative_phase'],
                          'port_order': ['TT_drive', 'TT_measure', 'lateral_drive', 'lateral_measure'],
                          'unit_port_current_A': 1.0, 'ttrkg_readout_MATLAB_one_based': [2, 1],
                          'lateral_readout_MATLAB_one_based': [4, 3],
                          'baseline_forward_available_rules': sorted({a['rule'] for a in forward['answers'] if a['case_id'] == case_id}),
                          'heart_pilot_forward_already_available': case_id in hp['case_ids'],
                          'target_geometry_coordinates_are_measured': False,
                          'source': register(paths['electrical_inputs']), 'source_sha256': sources[relative(paths['electrical_inputs'])]['sha256'],
                          'CEM_input_source': register(paths['input']), 'CEM_input_sha256': sources[relative(paths['input'])]['sha256']})
        subject_contacts = []
        for si, scenario in enumerate(ci['scenarios']):
            basecase = scenario['id'].rsplit('_', 1)[0]
            for key in ('present_contact_ids', 'groups', 'drive_group_ids', 'measure_group_ids',
                        'floating_contact_ids', 'floating_external_current', 'absent_catalog_contacts_are_not_modelled'):
                flatten(subject, 'case', scenario[key], paths['input'], scenario['id'] + '.' + key,
                        f'/scenarios/{si}/{key}', 'assumption')
            if not scenario['id'].endswith('_ttrkg'):
                continue
            qc_index = next(i for i, q in enumerate(cq['scenarios']) if q['id'] == scenario['id'])
            patch_set = cq['scenarios'][qc_index]
            lat_set = next(q for q in cq['scenarios'] if q['id'] == basecase + '_lateral')
            group_of = {c: g['id'] for g in scenario['groups'] for c in g['contact_ids']}
            geom = {}
            for contact_index, contact in enumerate(patch_set['contacts']):
                counterpart = next(c for c in lat_set['contacts'] if c['id'] == contact['id'])
                assert contact['boundary_face_ids'] == counterpart['boundary_face_ids']
                ids = np.array(contact['boundary_face_ids'], dtype=int) - 1
                triangles = nodes[boundary[ids]]
                cross = np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
                areas = np.linalg.norm(cross, axis=1) / 2
                area = float(areas.sum())
                centroid = np.average(triangles.mean(axis=1), weights=areas, axis=0)
                mean_normal = cross.sum(axis=0); mean_normal /= np.linalg.norm(mean_normal)
                centre_face = nodes[boundary[contact['projection_boundary_face_id'] - 1]]
                face_normal = np.cross(centre_face[1] - centre_face[0], centre_face[2] - centre_face[0])
                face_normal /= np.linalg.norm(face_normal)
                normal_angles = np.degrees(np.arccos(np.clip((cross / (2 * areas[:, None])) @ mean_normal, -1, 1)))
                area_error = abs(area - contact['actual_area_mm2'])
                centroid_error = float(np.linalg.norm(centroid - contact['centroid_lps_mm']))
                assert area_error < 1e-8 and centroid_error < 1e-8
                assert np.array_equal(np.unique(boundary[ids]) + 1, np.array(contact['node_ids']))
                checks.append({'subject': subject, 'case_id': basecase, 'contact_id': contact['id'],
                               'area_error_mm2': area_error, 'centroid_error_mm': centroid_error, 'node_ids_match': True})
                prefix = basecase + '.' + contact['id']
                pointer = f'/scenarios/{qc_index}/contacts/{contact_index}'
                detail = {'subject': subject, 'session': SESSION[subject], 'model': MODEL[subject],
                          'case_id': basecase, 'target_record_ids': case_records[basecase],
                          **contact, 'group_id': group_of.get(contact['id']),
                          'floating': contact['id'] in scenario['floating_contact_ids'],
                          'nominal_disk_diameter_mm': math.sqrt(4 * contact['nominal_area_mm2'] / math.pi),
                          'area_equivalent_discrete_diameter_mm': math.sqrt(4 * area / math.pi),
                          'area_weighted_normal_LPS': mean_normal.tolist(),
                          'projection_face_normal_LPS': face_normal.tolist(),
                          'maximum_face_normal_deviation_deg': float(normal_angles.max()),
                          'normal_orientation_basis': 'boundary_order; outward_orientation_inherited_from_mesh_QC',
                          'coordinate_status': 'assumption', 'patch_shape_status': 'estimated_from_discrete_boundary',
                          'geometry_source': relative(paths['cem_qc']), 'geometry_source_sha256': sources[relative(paths['cem_qc'])]['sha256'],
                          'mesh_source': relative(mesh_path), 'mesh_sha256': mq['mesh_sha256']}
                contacts.append(detail); subject_contacts.append(detail); geom[contact['id']] = detail
                for key, value in detail.items():
                    if key in ('subject', 'session', 'model', 'case_id', 'geometry_source', 'geometry_source_sha256', 'mesh_source', 'mesh_sha256'):
                        continue
                    derived = key in ('area_weighted_normal_LPS', 'projection_face_normal_LPS', 'maximum_face_normal_deviation_deg',
                                      'area_equivalent_discrete_diameter_mm')
                    origin = mesh_path if derived else paths['cem_qc']
                    status = 'assumption' if key in ('raw_lps_mm', 'nominal_area_mm2', 'nominal_disk_diameter_mm', 'z_contact_ohm_m2', 'group_id', 'floating') else 'estimated'
                    definitions = {
                        'nominal_disk_diameter_mm': '2*sqrt(nominal_area_mm2/pi): номинальный диаметр модельного диска, не измерение электрода.',
                        'area_equivalent_discrete_diameter_mm': '2*sqrt(actual_area_mm2/pi): диаметр круга равной фактической площади; форма площадки остаётся дискретной.',
                        'area_weighted_normal_LPS': 'Нормированный вектор суммы ориентированных векторных площадей граничных треугольников.',
                        'projection_face_normal_LPS': 'Единичная нормаль грани проекции; знак следует порядку вершин существующей границы.',
                        'maximum_face_normal_deviation_deg': 'Максимальный угол между нормалью отдельной грани площадки и средней нормалью.',
                        'extent_mm': 'Максимальное расстояние узла площадки от центра проекции на FEM-поверхность.',
                        'centroid_offset_mm': 'Расстояние взвешенного по площади центроида от центра проекции на FEM-поверхность.',
                    }
                    if key in ('node_ids', 'boundary_face_ids'):
                        add(subject, 'contact', prefix + '.' + key, len(value), origin, pointer + '/' + key,
                            status, range_or_nodes={'index_base': 1, 'indices': value}, units='count',
                            definition='Число и полный список индексов дискретной контактной площадки; индексация MATLAB с 1.')
                    else:
                        add(subject, 'contact', prefix + '.' + key, value, origin,
                            'derived_from_nodes_mm_boundary_and_CEM_QC' if derived else pointer + '/' + key if key in contact
                            else 'derived_metadata_classification_or_case_join/' + key,
                            status, definition=definitions.get(key) or (None if key in contact else 'Вычисленная характеристика или классификация по указанному источнику и сценарию CEM.'),
                            units='1' if key in ('area_weighted_normal_LPS', 'projection_face_normal_LPS') else None,
                            supporting=[{'source': relative(paths['cem_qc']), 'sha256': sources[relative(paths['cem_qc'])]['sha256']},
                                        {'source': relative(paths['input']), 'sha256': sources[relative(paths['input'])]['sha256']}] if derived or key not in contact else None)
            side = {letter: geom[f'side{basecase.split("_")[0][1:]}_{letter}']['centroid_lps_mm'] for letter in 'AMNB'}
            array = np.array([side[k] for k in 'AMNB'])
            axis = array[-1] - array[0]; axis /= np.linalg.norm(axis)
            distances = np.linalg.norm(array[:, None] - array[None, :], axis=2)
            add(subject, 'case', basecase + '.lateral_A_to_B_axis_LPS', axis.tolist(), paths['cem_qc'],
                f'/scenarios/{qc_index}/contacts', definition='Единичный вектор хорды A→B по центроидам фактических площадок; не длина дуги по коже.', units='1')
            add(subject, 'case', basecase + '.lateral_pairwise_chord_distances_mm', distances.tolist(), paths['cem_qc'],
                f'/scenarios/{qc_index}/contacts', definition='Евклидовы расстояния между центроидами A,M,N,B; номинальные базы задавались вдоль поверхности.', units='mm')
        # Численная разность q4096-q1024 не объявляется сходимостью сетки.
        quad = []
        for case_id in sorted({a['case_id'] for a in forward['answers']}):
            for state in ('inhale', 'exhale'):
                pair = {a['rule']: a for a in forward['answers'] if a['case_id'] == case_id and a['state'] == state}
                if 1024 in pair and 4096 in pair:
                    delta = np.array(pair[4096]['transfer_matrix_ohm']) - np.array(pair[1024]['transfer_matrix_ohm'])
                    qrow = {'case_id': case_id, 'state': state, 'T4096_minus_T1024_ohm': delta.tolist(),
                            'TT_delta_ohm': float(delta[1, 0]), 'lateral_delta_ohm': float(delta[3, 2]),
                            'max_abs_delta_ohm': float(abs(delta).max()), 'global_mesh_convergence': False}
                    quad.append(qrow)
                    flatten(subject, 'integration', qrow, paths['forward'], f'{case_id}.{state}', '/answers', mode='tested')
        flatten(subject, 'heart', hp['geometry'], paths['heart_plan'], 'geometry', '/geometry', 'CT', 'tested')
        sphere = hp['geometry']['sphere']
        calculated_volume = 4 * math.pi * sphere['radius_mm'] ** 3 / 3 / 1000
        assert abs(calculated_volume - sphere['volume_ml']) < 1e-9
        flatten(subject, 'heart', {'case_ids': hp['case_ids'], 'shape_or_position_optimized': hp['shape_or_position_optimized'],
                                 'uncertainty_model': hp['uncertainty_model']}, paths['heart_plan'], 'pilot_scope', '/', 'assumption')
        heart_blocks = []
        for variant in hp['variants']:
            artifact(subject, variant['id'], variant['file'], variant['sha256'], paths['heart_plan'], '/variants', 'heart_material_fraction_variant')
            name = variant['id']
            assemble_path = folder / 'heart_pilot' / ('assemble_' + name) / 'report.local.json'
            solve_path = folder / 'heart_pilot' / ('solve_' + name) / 'report.local.json'
            entry = {'variant': name, 'assembly_available': assemble_path.is_file(), 'solve_available': solve_path.is_file()}
            if assemble_path.is_file():
                assembly = read(assemble_path)
                artifact(subject, name, assemble_path.parent / 'parts.mat', assembly['parts_sha256'], assemble_path, '/parts_sha256', 'heart_material_blocks')
                entry.update({'assembly': assembly, 'parts_path': relative(assemble_path.parent / 'parts.mat')})
                flatten(subject, 'QC', {k: assembly[k] for k in ('status', 'homogeneous_error', 'heterogeneous_error', 'FEM_was_run', 'quantitative_result_accepted')},
                        assemble_path, name + '.assembly', '/', mode='tested')
            if solve_path.is_file():
                solve = read(solve_path)
                entry['solve_source'] = relative(solve_path)
                # Только область покрытия, признаки и QC; результаты инверсии не читаются.
                for key in ('case_ids', 'system_checks', 'quantitative_result_accepted', 'global_mesh_convergence_proven', 'identity'):
                    if key in solve:
                        flatten(subject, 'QC', solve[key], solve_path, name + '.solve.' + key, '/' + key, mode='tested')
                answers = solve['answers'] if isinstance(solve['answers'], list) else [solve['answers']]
                entry['solved_case_ids'] = sorted({a['case_id'] for a in answers})
                assert entry['solved_case_ids'] == sorted(hp['case_ids'])
                entry['system_checks'] = [{k: a[k] for k in ('case_id', 'state', 'rule', 'system_checks')} for a in answers]
                flatten(subject, 'QC', entry['system_checks'], solve_path, name + '.solve.system_checks', '/answers', mode='tested')
            heart_blocks.append(entry)
        summary = data['heart_summary']
        flatten(subject, 'QC', summary['quadrature'], paths['heart_summary'], 'heart_quadrature', '/quadrature', mode='tested')
        for comparison_index, comparison in enumerate(summary['comparisons']):
            if 'baseline_reproduction_passed' in comparison:
                flatten(subject, 'QC', comparison, paths['heart_summary'], f'heart_baseline_reproduction[{comparison_index}]',
                        f'/comparisons/{comparison_index}', mode='tested')
        for i, placement in enumerate(data['placement']['scenarios']):
            detail = {'subject': subject, 'model': MODEL[subject], **placement,
                      'source': relative(paths['placement']), 'source_sha256': sources[relative(paths['placement'])]['sha256']}
            shifts.append(detail)
            flatten(subject, 'placement', placement, paths['placement'], placement['scenario_id'], f'/scenarios/{i}', 'assumption', 'tested')
            shifted_path = Path(placement['input_json']); register(shifted_path, expected=placement['input_sha256'])
            shifted_input = read(shifted_path)
            fail_path = Path(placement['cem_directory']) / 'cem_contacts_failed.local.json'
            if fail_path.is_file():
                flatten(subject, 'placement', read(fail_path), fail_path, placement['scenario_id'] + '.failure_report', '/', mode='tested')
            assert not placement['CEM_contacts_QC_passed'] and not placement['cem_sha256']
        nominal_areas = sorted({c['nominal_area_mm2'] for c in ci['contact_catalog']})
        configuration_areas = sorted({c['nominal_area_mm2'] for c in cfg['contacts']['physical_centres_lps_mm'].values()})
        assert nominal_areas == configuration_areas == [math.pi * 2.5 ** 2]
        assert {c['nominal_disk_diameter_mm'] for c in subject_contacts} == {5.0}
        assert {c['z_contact_ohm_m2'] for c in ci['contact_catalog']} == {0.01}
        actual_contact_checks = {
            'nominal_diameter_mm': 5.0, 'nominal_area_mm2': nominal_areas[0],
            'z_contact_ohm_m2': 0.01,
            'configuration_and_CEM_catalog_and_patch_nominal_area_agree': True,
            'actual_discrete_area_range_mm2': [min(c['actual_area_mm2'] for c in subject_contacts),
                                              max(c['actual_area_mm2'] for c in subject_contacts)],
            'area_equivalent_discrete_diameter_range_mm': [min(c['area_equivalent_discrete_diameter_mm'] for c in subject_contacts),
                                                          max(c['area_equivalent_discrete_diameter_mm'] for c in subject_contacts)],
            'maximum_relative_area_error': max(c['relative_area_error'] for c in subject_contacts),
            'maximum_centroid_offset_mm': max(c['centroid_offset_mm'] for c in subject_contacts),
            'maximum_patch_extent_mm': max(c['extent_mm'] for c in subject_contacts),
            'source': relative(paths['cem_qc']), 'source_sha256': sources[relative(paths['cem_qc'])]['sha256'],
            'all_preserved_baseline_cases_included': True,
        }
        models[subject] = {
            'model': MODEL[subject], 'session': SESSION[subject], 'source_directory': relative(folder),
            'source_status_raw': data['electrical_inputs']['source_context']['source_status'],
            'research_status_raw': cfg['research_status'],
            'baseline_forward_identity': forward['identity'],
            'current_smart_contact_parameter_checks': actual_contact_checks,
            'ct_provenance': prep['ct_provenance'], 'coordinate_contract': cfg['coordinates'],
            'mesh': mq, 'mesh_variables': mat_vars, 'mesh_sha256_verified_here': True,
            'material_inventory': inv, 'material_order': inv['order'],
            'baseline_integration_comparison': quad, 'finite_difference_QC': data['FD'],
            'global_mesh_convergence_proven': False,
            'CEM_input': {k: ci[k] for k in ('geometry_frame', 'length_unit', 'matrix_index_base', 'mesh_arrays',
                         'physical_presence_is_scenario_specific', 'grouped_z_method', 'scenarios')},
            'CEM_QC': {k: cq[k] for k in ('status', 'CEM_contacts_QC_passed', 'contact_impedance_units',
                       'contact_QC_is_not_FEM_convergence', 'shape_is_discrete_canonical_patch_not_exact_disk')},
            'contact_geometry_row_count': len(subject_contacts), 'sphere': hp['geometry']['sphere'],
            'heart_variants_and_blocks': heart_blocks, 'heart_pilot_solved_case_ids': hp['case_ids'],
            'heart_quadrature_QC': summary['quadrature'],
            'unknown_fields': ['measured_contact_coordinates_and_orientation', 'measured_contact_area',
                               'measured_z_contact', 'current_RMS_or_peak_convention', 'relative_source_phase',
                               'static_CT_cardiac_phase', 'individual_placement_uncertainty', 'global_FEM_mesh_convergence'],
        }
        del mesh_arrays, nodes, boundary
    gate_path = ROOT / 'MATLAB_TRKG4_real_subjects/output/georg_current_model.local.json'
    gate = read(gate_path)
    for key in ('status', 'selection_state', 'model_directory', 'fem_directory', 'model_scope',
                'mesh_convergence_passed', 'integration_comparison_passed', 'quantitative_inversion_allowed',
                'quantitative_result_accepted', 'global_mesh_convergence_proven', 'selection_guard_receipt'):
        flatten('georg', 'QC', gate[key], gate_path, 'legacy_gate.' + key, '/' + key, mode='tested')
    profiles = []
    for subject, target, code in (
        ('nik', 'Experiments/scorpion_20261022/derived/exploratory/ct_calculation_20261024_y_minus15/ct_profiles.local.json',
         'Colab Notebooks/scorpion_v2/session_ct_geometry.py'),
        ('georg', 'MATLAB_TRKG4_real_subjects/output/exploratory/georg_ct_model_20261011/lung_depth_profile.local.json',
         'Colab Notebooks/scorpion_v2/build_georg_geometry_revision_report.py')):
        code_path = ROOT / code; register(code_path)
        exists = (ROOT / target).is_file()
        profiles.append({'subject': subject, 'profile_path': target, 'available': exists,
                         'full_profile_values': read(ROOT / target) if exists else None,
                         'source_code': code, 'source_code_sha256': sources[code]['sha256'],
                         'direction': '+X LPS from right skin to first lung',
                         'is_FEM_scalar_h': False, 'current_montage_registration_verified': False})
        add(subject, 'profile', 'full_skin_to_lung_profile_available', exists, code_path, 'output_path_definition',
            status='estimated', definition='Наличие сохранённого собственного профиля по пути, указанному в коде; медицинские массивы не открываются.')
        add(subject, 'profile', 'registered_skin_to_lung_profile_mm', None, code_path, 'output_path_definition',
            status=None, mode=None, evidence='unavailable_or_not_registered_to_current_contacts',
            definition='Полный профиль для текущих контактов не установлен; значение другого участника не переносится.', units='mm')
    profile_doc = ROOT / 'Colab Notebooks/scorpion_v2/33.26_Толщина_до_120_мм_и_проверка_прогноза_Георгия_Scorpion_v2.md'
    register(profile_doc)
    add('georg', 'profile', 'historical_profile_described_range_mm', [41.5, 100.5], profile_doc,
        'Анатомический профиль и эффективная h', 'CT', 'tested',
        definition='Вторичное описание собственного профиля Georg: +X LPS, y=0 мм, центр z=−210 мм; иллюстративная сборка 140 мм. Файл полного профиля недоступен; это не профиль текущего монтажа.',
        units='mm', evidence='secondary_description_only_primary_profile_unavailable')
    add('georg', 'profile', 'historical_profile_described_median_mm', 71, profile_doc,
        'Анатомический профиль и эффективная h', 'CT', 'tested',
        definition='Медиана исторического иллюстративного профиля Georg по описанию; не эффективная h и не перенос на текущие контакты.', units='mm',
        evidence='secondary_description_only_primary_profile_unavailable')
    for row in cases:
        flatten(row['subject'], 'case', row, ROOT / row['source'], row['record_id'],
                'derived_record_CEM_and_forward_join', 'assumption')
    # Проверка неявных переносов испытуемых и полноты запрошенных записей.
    assert {r['record_id'] for r in cases} == {r for ids in WANTED.values() for r in ids}
    assert len(cases) == 8 and len(shifts) == 4
    assert len({(r['subject'], r['category'], r['parameter']) for r in parameters}) == len(parameters)
    for subject in WANTED:
        assert all(row['subject'] == subject for row in contacts if row['model'] == MODEL[subject])
    # Только две разрешённые сетки прочитаны и проверены как MAT; остальные бинарные хэши наследуются.
    for entry in artifacts:
        if entry['path'] in sources:
            assert entry['sha256'] == sources[entry['path']]['sha256']
            entry['sha256_status'] = 'recomputed_match'
    write_csv('parameters.csv', parameters)
    write_json('parameters.json', {'schema': 'FEM_parameter_rows_v1', 'rows': parameters})
    write_csv('case_map.csv', cases)
    write_json('case_map.json', cases)
    write_csv('contacts.csv', contacts)
    write_json('contacts.json', contacts)
    write_csv('artifacts.csv', artifacts)
    write_json('placement_variants.json', shifts)
    write_json('geometry_passport.json', {
        'schema': 'existing_ownCT_FEM_geometry_passport_v1', 'created_utc': datetime.now(timezone.utc).isoformat(),
        'scope': scope, 'models': models, 'case_mapping': cases, 'CT_profile_availability': profiles,
        'legacy_georg_gate': gate, 'legacy_gate_scope': 'historical_pointer_not_the_fem_smart_model_selector',
        'conditional_execution_authorized_by_current_task': True, 'validation_status_promoted': False,
        'contact_patch_checks': checks, 'artifacts': artifacts,
        'parameter_rows_file': 'parameters.json', 'contact_geometry_file': 'contacts.json',
        'placement_variants_file': 'placement_variants.json', 'source_manifest_file': 'source_manifest.json',
    })
    for key, info in sources.items():
        assert digest(ROOT / key) == info['sha256'], ('source_changed_during_passport', key)
    register(Path(__file__), 'passport_code')
    write_json('source_manifest.json', {'schema': 'geometry_passport_sources_v1', 'sources': list(sources.values()),
                                     'no_raw_medical_arrays_read': True, 'no_inverse_rho_analysis': True})
    outputs = ['scope.json', 'parameters.csv', 'parameters.json', 'case_map.csv', 'case_map.json',
               'contacts.csv', 'contacts.json', 'artifacts.csv', 'placement_variants.json',
               'geometry_passport.json', 'source_manifest.json']
    for document in ('README.md', 'GEOMETRY.md'):
        if (OUT / document).is_file():
            outputs.append(document)
    write_json('verification.json', {
        'status': 'passed_metadata_binding_and_contact_geometry_checks_not_FEM_validation',
        'parameter_rows': len(parameters), 'target_records': len(cases), 'contact_rows': len(contacts),
        'placement_variants': len(shifts), 'source_files_hashed': len(sources),
        'mesh_nodes_and_boundary_array_hashes_match_CEM_manifest': True,
        'contact_node_indices_match_mesh': True,
        'max_contact_area_difference_mm2': max(c['area_error_mm2'] for c in checks),
        'max_contact_centroid_difference_mm': max(c['centroid_error_mm'] for c in checks),
        'original_data_sources_unchanged': True, 'FEM_executed': False,
        'source_binary_matrix_hashes_other_than_mesh': 'inherited_not_recomputed',
        'output_sha256': {name: digest(OUT / name) for name in outputs},
        'code_sha256': digest(Path(__file__)),
    })
    print(json.dumps({'parameter_rows': len(parameters), 'contact_rows': len(contacts),
                      'sources': len(sources), 'records': len(cases), 'area_check_max_mm2': max(c['area_error_mm2'] for c in checks)}))


if __name__ == '__main__':
    main()
