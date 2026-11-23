"""Подготовить таблицы с физическими единицами и исходными величинами для Excel."""
import json
import math

import pandas as pd

import summarize_rho as s

PERSON = {"U1": "Ник", "U2": "Георгий"}
POSE = {"seated": "Сидя", "lying": "Лёжа"}
COMP = {"soft": "Мягкие ткани", "fat": "Жир", "wall": "Мягкие ткани + жир", "medium": "Вся среда"}
MODEL = {
    "halfspace60": "Плоская · однородное полупространство",
    "layer60_fixedlung": "Плоская · стенка по 60 мм, лёгкие заданы",
    "sequential60_then100140": "Плоская · стенка по 60, лёгкие по 100 и 140 мм",
    "joint_loo200": "Плоская · два слоя по 60, 100 и 140 мм",
    "joint_all": "Плоская · два слоя по всем размерам",
    "fem_soft_only": "3D · меняются только мягкие ткани",
    "fem_fat_only": "3D · меняется только жир",
    "fem_common_absolute": "3D · одинаковое ρ мягких тканей и жира",
    "fem_common_multiplier": "3D · постоянное отношение ρ жира к ρ мягких тканей",
    "fem_common_100": "3D · одинаковое ρ по 100 мм (сравнение)",
}
STATUS = {
    "no_reproducible_60mm_pulse": "60 мм · пульс не подтверждён",
    "insufficient_timing_cycles": "Недостаточно циклов по ЭКГ2",
    "insufficient_strict_pairs": "Менее пяти общих циклов",
    "conditional_phase_candidate": "Условная фазовая оценка",
}
F4, F6, F3, F1 = "0.0000", "0.000000", "0.000", "0.0"


def col(title, width, number=None, *, source=False):
    return dict(title=title, width=width, format=number, input=source)


def tab(name, title, description, source, columns, rows, formulas=None):
    return dict(name=name, title=title, description=description, source=source,
                columns=columns, rows=rows, formulas=formulas or [])


def clean(x):
    if isinstance(x, (tuple, list)):
        return [clean(v) for v in x]
    if isinstance(x, dict):
        return {k: clean(v) for k, v in x.items()}
    if hasattr(x, "item"):
        x = x.item()
    if isinstance(x, float) and not math.isfinite(x):
        return None
    return x


def group(u, p):
    return [PERSON[u], POSE[p]]


def ordered(frame):
    return frame.assign(pose_order=frame.posture.map({"seated": 0, "lying": 1})).sort_values(
        ["participant", "pose_order"], kind="stable")


GROUP_COLS = [col("Участник", 12), col("Положение", 12)]


def pulse_table(pulse):
    rows, formulas = [], []
    for i, r in enumerate(ordered(pulse).itertuples()):
        n = 5 + i
        status = STATUS[r.pulse_status]
        if not pd.notna(r.J_ohm):
            status = "Нет решения для базового ρ"
        elif r.fit_status == "conditional_at_numerical_bound":
            status += " · граница ρ лёгких"
        rows.append(group(r.participant, r.posture) + [MODEL[r.model], COMP[r.component], str(r.calibration_mm).replace(";", ", "),
            r.size_mm, r.rho_ohm_m, r.J_ohm, r.common_cycles, r.back_contrast_mohm, r.back_median_wave_ptp_mohm,
            None, None, status, r.delta_rho_signed_q25_ohm_m, r.delta_rho_signed_q75_ohm_m])
        if pd.notna(r.delta_rho_signed_ohm_m):
            formulas.extend([(i, 11, f"=G{n}*J{n}/(1000*H{n})"), (i, 12, f"=G{n}*K{n}/(1000*ABS(H{n}))")])
    return tab("Пульс по размерам", "Пульсовое изменение удельного сопротивления на правой задней сборке",
        "На каждой строке меняется один параметр. При фиксированном отношении свойств обе области меняются пропорционально. Знаковое Δρ и размах рассчитаны на одной группе циклов ЭКГ2.",
        "Исходные данные — flat_fields.csv, fem60_fields.csv, small_arrays/fused_holdouts.csv. Единицы J = ∂Z/∂lnρ — Ом. Пустое поле указывает на отсутствие оценки.",
        GROUP_COLS + [col("Расчёт", 47), col("Область", 23), col("Размеры для базового ρ, мм", 17), col("Сборка, мм", 12),
          col("Базовое ρ, Ом·м", 15, F4, source=True), col("J, Ом", 12, F4, source=True), col("Общих циклов", 12),
          col("Знаковый ΔZ, мОм", 16, F4, source=True), col("Размах Z, мОм", 15, F4, source=True),
          col("Знаковое Δρ, Ом·м", 17, F6), col("Размах ρ, Ом·м", 17, F6), col("Основание оценки", 58),
          col("Δρ · 25-й процентиль циклов, Ом·м", 23, F6),col("Δρ · 75-й процентиль циклов, Ом·м", 23, F6)], rows, formulas)


def overview(pulse):
    base, changes = [], []
    def val(block, model, comp, key):
        return block[(block.model == model) & (block.component == comp)][key].iloc[0]
    for (u, p), h in ordered(pulse).groupby(s.GROUP, sort=False):
        si = h[h.size_mm.eq(60)]
        items = [("halfspace60", "medium"), ("layer60_fixedlung", "wall"),
                 ("fem_soft_only", "soft"), ("fem_fat_only", "fat"), ("fem_common_absolute","wall"),
                 ("fem_common_multiplier","soft"), ("fem_common_multiplier","fat")]
        base.append(group(u,p) + [si.measured_Z_ohm.iloc[0]] + [val(si,m,c,"rho_ohm_m") for m,c in items])
        good_sizes = h.loc[h.pulse_status.eq("conditional_phase_candidate"), "size_mm"]
        size = int(good_sizes.min())
        dyn = h[h.size_mm.eq(size)]
        changes.append(group(u,p) + [size, int(dyn.common_cycles.iloc[0]), dyn.back_contrast_mohm.iloc[0],
            dyn.back_median_wave_ptp_mohm.iloc[0], val(dyn,"layer60_fixedlung","wall","delta_rho_signed_ohm_m"),
            val(dyn,"fem_common_absolute","wall","delta_rho_signed_ohm_m"),
            val(dyn,"fem_common_absolute","wall","delta_rho_ptp_ohm_m")])
    return [tab("База по 60 мм", "Базовые удельные сопротивления по измерению 60 мм",
        "Все ρ даны в Ом·м. В столбцах F и G меняли только одну область, в H обеим задавали одно значение, в I и J сохраняли фиксированное отношение их сопротивлений.",
        "Правое заднее отведение одновременно с ТТРКГ. Сеанс 19.11.2026, 100 кГц. Мягкие ткани в раздельных расчётах — мягкие ткани без отдельно выделенной жировой ткани.",
        GROUP_COLS + [col("Измерено Z₆₀, Ом", 17, F4),col("Полупространство, ρ", 19,F4),
           col("Стенка над лёгкими, ρ", 19,F4),col("3D · только мягкие ткани, ρ",20,F4),col("3D · только жир, ρ",18,F4),
           col("3D · общее ρ",16,F4),col("3D · ρ мягких при заданном отношении",22,F4),
           col("3D · ρ жира при заданном отношении",22,F4)],base),
        tab("Пульс в четырёх условиях","Сколько даёт воспроизводимая пульсовая волна",
        "Базовое ρ получено по 60 мм. Для знакового Δρ выбран ближайший больший размер с пятью и более общими циклами. Все пригодные размеры приведены на листе «Пульс по размерам».",
        "Столбцы G–I — условные оценки при изменении одной общей области. ΔZ = среднее 15–35 % R–R минус среднее 65–85 % R–R, затем медиана по циклам. Размах — максимум минус минимум медианной волны.",
        GROUP_COLS + [col("Источник пульса, мм",17), col("Общих циклов",13),col("Знаковый ΔZ, мОм",17,F3),
          col("Размах Z, мОм",16,F3),col("Плоская · Δρ стенки, Ом·м",19,F6),
          col("3D · общее Δρ, Ом·м",19,F6),col("3D · размах ρ, Ом·м",19,F6)],changes)]


def ct_tables(mix):
    ct = pd.read_csv(s.HERE / "ct_composition.csv")
    rows = []
    for r in ct.itertuples():
        rows.append([PERSON[r.participant], "Справа" if r.side == "right" else "Слева", r.half_width_mm,
                     {"full":"До границы лёгкого", "minus2mm":"До границы минус 2 мм", "fraction75":"75 % глубины"}[r.depth_mode],
                     "Да" if r.primary else "", r.wall_depth_median_mm, r.soft_plus_fat_ml, r.fat_ml, r.bone_ml,
                     r.fat_fraction_soft_plus_fat, r.columns_usable, r.columns_total])
    maps = tab("Состав по КТ", "Доля жира под заданным размещением сборки 60 мм",
        "Доля = V жира / (V мягких тканей + V жира). Кость подсчитана отдельно. Основной участок — по 10 мм к каждой стороне линии электродов, от поверхности тела до первой границы лёгкого вдоль переднезаднего направления.",
        "Источник — ct_composition.csv, индивидуальные КТ-маски. Геометрические доли относятся к одной КТ на человека. Для сидячего и лежачего измерений применена одна и та же КТ.",
        [col("Участник",12),col("Сторона",12),col("Полуширина, мм",16),col("Глубина участка",25),col("Основной участок",16),
         col("Глубина стенки, медиана, мм",20,F1),col("Мягкие ткани + жир, мл",18,F3),col("Жир, мл",13,F3),col("Кость, мл",13,F3),
         col("Доля жира",14,"0.00%"),col("Столбцов с границей лёгкого",22),col("Всего столбцов",15)],rows)
    rows, formulas = [], []
    for i, r in enumerate(ordered(mix).itertuples()):
        n = i + 5
        rows.append(group(r.participant,r.posture) + [MODEL[r.effective_model],
            "Параллельные слои" if r.law=="parallel" else "Последовательные слои", COMP[r.component],r.size_mm,
            r.fat_fraction,r.fixed_fat_to_soft_rho,r.rho_effective_ohm_m, r.delta_rho_eff_signed_ohm_m,
            r.delta_rho_eff_ptp_ohm_m,None,None,None,None])
        factor = f"(1-G{n}+G{n}/H{n})" if r.law=="parallel" else f"(1/(1-G{n}+G{n}*H{n}))"
        formulas.extend([(i,11,"="+factor+(f"*H{n}" if r.component=="fat" else "")),(i,12,f"=I{n}*L{n}")])
        if pd.notna(r.delta_rho_signed_ohm_m):
            formulas.extend([(i,13,f"=J{n}*L{n}"),(i,14,f"=K{n}*L{n}")])
    mixtures = tab("Смеси по КТ","Два закона смешения при одной доле жира по КТ",
        "Общее ρ подобрано по 60 мм. При постоянных f и q показаны свойства компонентов для двух идеализированных направлений тока. Применение закона к общей области 3D — последующий пересчёт, без нового решения неоднородной задачи.",
        "Исходные данные — flat_fields.csv, fem60_fields.csv, ct_composition.csv; q = ρ жира / ρ мягких тканей задан по справочным значениям расчёта на 100 кГц.",
        GROUP_COLS+[col("Источник общего ρ",47),col("Закон смешения",25),col("Компонент",18),col("Сборка для Δρ, мм",17),
        col("Доля жира f",14,"0.00%",source=True),col("Заданное q",13,F4,source=True),col("Общее ρ, Ом·м",15,F4),
        col("Общее Δρ, Ом·м",16,F6),col("Общий размах ρ, Ом·м",19,F6),col("ρ компонента / общее ρ",20,F4),
        col("ρ компонента, Ом·м",19,F4),col("Δρ компонента, Ом·м",19,F6),col("Размах ρ компонента, Ом·м",21,F6)],rows,formulas)
    return [maps, mixtures]

def flat_tables():
    f = ordered(pd.read_csv(s.HERE / "flat_fits.csv"))
    rows = []
    for r in f[f.model.isin(s.FLAT_MODELS)].itertuples():
        # The homogeneous halfspace has a single resistivity, explicitly keep lung cell empty.
        observed = "Общее ρ всей среды" if r.model=="halfspace60" else (
            "Верхняя граница поиска" if r.at_numerical_bound else
            "Задано ρ лёгких" if r.model=="layer60_fixedlung" else "Условная оценка")
        rows.append(group(r.participant,r.posture)+[MODEL[r.model],str(r.train_sizes_mm).replace(";",", "),
            r.rho_wall_ohm_m, None if r.model=="halfspace60" else r.rho_lung_ohm_m,
            r.baseline_training_RMSE_ohm,r.backcheck_60_error_ohm,
            r.test_200_error_ohm if r.test_200_is_excluded_from_baseline_fit else None,observed])
    flat = tab("Плоские модели","Подбор свойств грудной стенки и лёгких в плоской модели",
        "В двухслойных расчётах глубину от поверхности до лёгкого задаёт индивидуальная КТ для каждой сборки. Последовательный вариант сначала принимает ρ полупространства по 60 мм за ρ стенки, затем по 100 и 140 мм оценивает ρ лёгких.",
        "Источник — flat_fits.csv. Невязка равна расчёт минус измерение. Значение на границе интервала 0,1–100 Ом·м зависит от выбранного ограничения.",
        GROUP_COLS+[col("Расчёт",47),col("Размеры для подбора, мм",19),col("ρ среды или стенки, Ом·м",20,F4),
        col("ρ лёгких, Ом·м",16,F4),col("СКО невязки на подборе, Ом",20,F4),
        col("Невязка на 60 мм, Ом",18,F4),col("Невязка на отложенных 200 мм, Ом",23,F4),col("Интерпретация",30)],rows)
    j = ordered(pd.read_csv(s.HERE / "flat_joint_pulse.csv"))
    rows = []
    for r in j[(j.timing_basis=="ecg2_strict") & j.model.isin(["joint_loo200","joint_all"])].itertuples():
        if pd.isna(r.delta_rho_wall_ohm_m):
            label = "Недостаточно размеров с пульсом"
        elif r.baseline_at_numerical_bound:
            label = "Базовое ρ на границе поиска"
        else:
            label = "Общее фазовое изменение принято для нескольких записей"
        sizes = str(r.train_sizes_mm).replace(";",", ") if pd.notna(r.train_sizes_mm) else "—"
        rows.append(group(r.participant,r.posture)+[MODEL[r.model],sizes,r.n_pulse_training_sizes,r.rho_wall_ohm_m,r.rho_lung_ohm_m,
            r.delta_rho_wall_ohm_m,r.delta_rho_lung_ohm_m,r.pulse_condition,r.pulse_fit_RMSE_mohm,
            r.held_predicted_contrast_mohm,r.held_measured_contrast_mohm,r.held_error_mohm,label])
    joint = tab("Две пульсовые компоненты","Одновременная оценка Δρ стенки и Δρ лёгких по нескольким размерам",
        "Знаковые Δρ, Ом·м. Записи разных размеров сделаны последовательно. Расчёт предполагает одинаковое изменение по фазе и величине в этих записях. Узкий интервал пригоден для описания конкретной пробы.",
        "Источник — flat_joint_pulse.csv, единая ЭКГ2 и строгий отбор общих циклов. Прогноз на 200 мм оценивает перенос на отдельную запись, не истинность тканевых параметров.",
        GROUP_COLS+[col("Расчёт",47),col("Размеры с пульсом, мм",19),col("Число размеров",15),
        col("Базовое ρ стенки, Ом·м",18,F4),col("Базовое ρ лёгких, Ом·м",18,F4),
        col("Знаковое Δρ стенки, Ом·м",19,F6),col("Знаковое Δρ лёгких, Ом·м",19,F6),
        col("Число обусловленности",18,F1),col("СКО на подборе, мОм",19,F3),
        col("Прогноз ΔZ₂₀₀, мОм",18,F3),col("Измерено ΔZ₂₀₀, мОм",18,F3),col("Невязка ΔZ₂₀₀, мОм",18,F3),col("Ограничение",59)],rows)
    return [flat,joint]


def fem_fit_table():
    fits = ordered(pd.read_csv(s.HERE / "fem60_fits.csv"))
    rows = []
    for r in fits.itertuples():
        root = bool(r.root_converged)
        stat = "Корень подтверждён прямым расчётом" if root else "Корень не получен в проверенном интервале"
        if root and r.ill_conditioned:
            stat += " · малая чувствительность"
        rows.append(group(r.participant,r.posture) + [MODEL["fem_"+r.scenario],r.measured_Z60_ohm,
            r.rho_soft_ohm_m,r.rho_fat_ohm_m, r.checked_parameter_min, r.checked_parameter_max,
            "множитель" if r.scenario=="common_multiplier" else "Ом·м",
            r.checked_Z_min_ohm, r.checked_Z_max_ohm,stat,r.pair_mean_Z60_ohm,r.J_parameter_ohm,
            (r.pair_mean_Z60_ohm-r.measured_Z60_ohm)/r.J_parameter_ohm if root and r.J_parameter_ohm else None])
    return tab("3D по 60 мм","Четыре гипотезы о тканях в индивидуальной конечно-элементной модели",
        "Для одной меняющейся области в соседнем столбце указано заданное ρ другой области. В варианте с постоянным отношением по измерению определён общий множитель к двум справочным ρ.",
        "Источник — fem60_fits.csv. Контакты 5 мм, 100 кГц. Приведён диапазон фактически проверенных узлов поиска. Прочие ткани имеют общие исходные справочные свойства.",
        GROUP_COLS+[col("Расчёт",47),col("Измерено Z₆₀, Ом",18,F4),col("ρ мягких тканей, Ом·м",20,F4),
          col("ρ жира, Ом·м",16,F4),col("Минимум параметра в узлах",21,F4),
          col("Максимум параметра в узлах",21,F4),col("Единица параметра",17),
          col("Минимальное Z₆₀ в узлах, Ом",21,F4),col("Максимальное Z₆₀ в узлах, Ом",21,F4),col("Результат поиска",51),
          col("База по средним соседних пар, Ом",22,F4),col("J₆₀, Ом",15,F4),
          col("Сдвиг параметра по J при усреднении пар, %",26,"0.00%")],rows)


def paired_leads():
    obs = ordered(s.measurements())
    rows = []
    for r in obs.itertuples():
        rows.append(group(r.participant, r.posture) + [r.size_mm, r.start_s, r.stop_s, r.N, r.common_cycles,
            r.back_contrast_mohm, r.back_median_wave_ptp_mohm,
            r.arm_contrast_mohm, r.arm_median_wave_ptp_mohm, STATUS[r.pulse_status]])
    return tab("Спина и ТТРКГ", "Правая задняя сборка и одновременно зарегистрированная ТТРКГ",
        "Размер относится к сборке на спине. ТТРКГ имела постоянное размещение на руках. Межфазовая разность и полный размах каждой волны в мОм получены на одних и тех же строгих общих циклах ЭКГ2.",
        "Источник — flat_fields.csv. В окнах с числом общих циклов менее пяти колебания обоих каналов видны на графике по времени. Тканевое происхождение по одному совпадению формы определить нельзя.",
        GROUP_COLS+[col("Сборка на спине, мм",17),col("Начало окна, с",14),col("Конец окна, с",14),
        col("Циклов по ЭКГ2",14),col("Общих принятых",15),col("Спина · ΔZ, мОм",16,F3),
        col("Спина · размах, мОм",17,F3),col("ТТРКГ · ΔZ, мОм",17,F3),
        col("ТТРКГ · размах, мОм",18,F3),col("Основание оценки",34)],rows)


def check_table(pulse):
    h = pulse.drop_duplicates(s.KEY+["model"])
    rows, formulas = [], []
    for i,r in enumerate(ordered(h).itertuples()):
        used = str(r.calibration_mm).split(";")
        label = "В подборе" if str(r.size_mm) in used else "Вне подбора"
        if r.model == "sequential60_then100140" and r.size_mm == 60:
            label = "Повторный расчёт после подбора лёгких"
        n = i+5
        rows.append(group(r.participant,r.posture)+[MODEL[r.model],r.size_mm,r.measured_Z_ohm,r.predicted_Z_ohm,None,None,label])
        if pd.notna(r.predicted_Z_ohm):
            formulas.extend([(i,6,f"=F{n}-E{n}"),(i,7,f"=(F{n}-E{n})/E{n}")])
    return tab("Проверка импеданса","Перенос базовых параметров между электродными сборками",
        "Для моделей с подбором только по 60 мм сопротивление на 100, 140 и 200 мм служит независимой по размеру проверкой. На каждом размере анализируется собственное окно задержки.",
        "Исходные данные — flat_fields.csv, fem60_fields.csv, small_arrays/fused_holdouts.csv. При 200 мм 3D-решение использует расширенную сетку того же участника. Невязка = расчёт минус измерение.",
        GROUP_COLS+[col("Расчёт",47),col("Сборка, мм",13),col("Измерено Z, Ом",16,F4,source=True),
        col("Вычислено Z, Ом",17,F4,source=True),col("Невязка, Ом",15,F4),col("Невязка, %",14,"0.0%"),col("Роль измерения",39)],rows,formulas)



def bilateral_table():
    rows = []
    for r in ordered(pd.read_csv(s.HERE / "rho_bilateral.csv")).itertuples():
        label = "Две ткани при заданных базовых свойствах" if r.eligible else "Пригодный фазовый контраст отсутствует"
        if r.source_status == "missing_window":
            label = "Окно задержки не установлено"
        rows.append(group(r.participant, r.posture) + [r.size_mm,r.strict_common_cycles,r.right_contrast_mohm,
                    r.left_contrast_mohm,r.rho_soft_nominal_ohm_m,r.rho_fat_nominal_ohm_m,
                    r.delta_rho_soft_ohm_m,r.delta_rho_fat_ohm_m,r.condition,
                    r.soft_worst_shift_per_1mohm_ohm_m,r.fat_worst_shift_per_1mohm_ohm_m,label])
    return tab("Справа и слева", "Раздельные Δρ мягких тканей и жира по двум одновременно зарегистрированным задним отведениям",
        "Базовые свойства здесь заданы на 100 кГц. Решены два линейных уравнения для двух тканей при постоянстве остальных. Чувствительность к ошибке указана для произвольного отклонения каждого измеренного контраста в пределах ±1 мОм.",
        "Источники — cycle_manifest.csv и small_arrays/tissue_fields.csv. Столбцы G и H содержат справочные базовые значения. Для отсутствующих волн Δρ пусто.",
        GROUP_COLS+[col("Размер, мм",13),col("Общих циклов",14),col("Справа · ΔZ, мОм",16,F3),
        col("Слева · ΔZ, мОм",16,F3),col("Заданное ρ мягких тканей, Ом·м",22,F4),
        col("Заданное ρ жира, Ом·м",19,F4),col("Δρ мягких тканей, Ом·м",20,F6),col("Δρ жира, Ом·м",17,F6),
        col("Число обусловленности",18,F1),col("Сдвиг Δρ мягких тканей при ±1 мОм, Ом·м",26,F6),
        col("Сдвиг Δρ жира при ±1 мОм, Ом·м",24,F6),col("Основание оценки",48)],rows)



def extended_tables(pulse):
    folder = s.HERE / "extended_holds"
    a = pd.read_csv(folder/"extended_cycles.csv")
    key = ["participant","posture","pair","size_mm","variant","channel"]
    base = a[(a.timing_basis=="ecg2_fixed") & (a.variant!="original8")].copy()
    alt = a[a.timing_basis.eq("auto_selected")][key+["selected_ecg","n_channel_accepted"]]
    alt = alt.rename(columns={"selected_ecg":"auto_lead","n_channel_accepted":"auto_n"})
    h = base.merge(alt, on=key, validate="one_to_one")
    cross = pd.read_csv(folder/"cross_lead_140.csv").query("variant!='original8'").copy()
    cross["channel"]="BEI1"
    cross["timing_basis"]="two_lead_confirmation"
    cross = cross.rename(columns={"n_qrs":"n_qrs_candidates_in_window","n_rr":"n_complete_rr",
        "n_timing":"n_ecg_timing_pass","n_back":"n_channel_accepted","n_common":"n_old_paired",
        "signed_contrast_mohm":"pulse_contrast_mohm","ensemble_ptp_mohm":"pulse_median_wave_ptp_mohm"})
    h=pd.concat([h,cross],ignore_index=True)
    states={"respiratory_supported_candidate":"Вероятная задержка по кривой",
            "respiratory_ambiguous":"Дыхательное состояние неоднозначно",
            "unsupported_extension":"За пределами вероятной задержки",
            "diagnostic_only":"Только диагностический интервал"}
    variants={"primary":"По ходу дыхания","fixed10":"Ровно 10 с","fixed12":"Ровно 12 с","fixed15":"Ровно 15 с"}
    rows=[]
    for r in ordered(h).itertuples():
        rows.append(group(r.participant,r.posture)+["Спина + руки" if r.pair=="back_arm" else "Две стороны спины",
            "Справа" if r.channel=="BEI1" else "Слева",r.size_mm,variants[r.variant],r.start_s,r.stop_s,
            states[r.respiratory_status],"ЭКГ2" if r.timing_basis=="ecg2_fixed" else "Сверка двух ЭКГ",
            r.n_qrs_candidates_in_window,r.n_complete_rr,r.n_ecg_timing_pass,r.n_channel_accepted,r.n_old_paired,
            r.pulse_contrast_mohm,r.pulse_median_wave_ptp_mohm,
            str(r.auto_lead).replace("EMG","ЭКГ") if pd.notna(r.auto_lead) else None,r.auto_n])
    counts=tab("Циклы за 10–15 с","Проверка полных циклов и задней пульсовой волны",
        "Показаны задние каналы. Для каждой пробы отдельно посчитаны метки ЭКГ, полные R–R, принятые по ЭКГ и пригодные волны самого заднего отведения. Дополнительно дан исход автоматического выбора ЭКГ. Приборная метка дыхательной команды отсутствует.",
        "Источники — extended_holds/extended_windows.csv, extended_cycles.csv, cross_lead_140.csv. Фиксированные окна могут выходить за вероятные границы задержки. Условия качества дыхания и пульса оценивали независимо.",
        GROUP_COLS+[col("Схема записи",22),col("Заднее отведение",17),col("Размер, мм",12),
        col("Выбор окна",19),col("Начало, с",12,F1),col("Конец, с",12,F1),col("Дыхательное состояние",36),col("Привязка",22),
        col("Метки QRS",12),col("Полные R–R",12),col("Прошли ЭКГ",13),col("Прошли задний канал",17),
        col("Прошли оба канала",16),col("Знаковый ΔZ, мОм",16,F3),col("Размах Z, мОм",16,F3),
        col("Автовыбор ЭКГ",16),col("Задних циклов при автовыборе",21)],rows)
    sel=h[(h.pair=="back_arm") & (h.channel=="BEI1") & h.variant.eq("primary")].copy()
    ref=pulse[pulse.model.isin(["layer60_fixedlung","fem_common_absolute"])][s.KEY+["model","rho_ohm_m","J_ohm"]]
    joined=sel.merge(ref,on=s.KEY,validate="many_to_many")
    if len(joined)!=34 or joined.duplicated(s.KEY+["timing_basis","model"]).any():
        raise ValueError("Нет однозначного поля для полной задержки")
    good=joined.n_channel_accepted.ge(5) & joined.size_mm.ne(60)
    joined["delta_rho_signed_ohm_m"]=(joined.rho_ohm_m*joined.pulse_contrast_mohm/(1000*joined.J_ohm)).where(good)
    joined["delta_rho_ptp_ohm_m"]=(joined.rho_ohm_m*joined.pulse_median_wave_ptp_mohm/(1000*joined.J_ohm.abs())).where(good)
    keep=s.KEY+["timing_basis","start_s","stop_s","respiratory_status","n_ecg_timing_pass","n_channel_accepted",
          "pulse_contrast_mohm","pulse_median_wave_ptp_mohm","model","rho_ohm_m","J_ohm","delta_rho_signed_ohm_m","delta_rho_ptp_ohm_m"]
    joined[keep].to_csv(folder/"rho_long_windows.csv",index=False,float_format="%.12g",lineterminator="\n")
    rows, formulas=[], []
    for i,r in enumerate(ordered(joined).itertuples()):
        rows.append(group(r.participant,r.posture)+[r.size_mm,"ЭКГ2" if r.timing_basis=="ecg2_fixed" else "Сверка двух ЭКГ",
            r.start_s,r.stop_s,states[r.respiratory_status],r.n_channel_accepted,MODEL[r.model],r.rho_ohm_m,r.J_ohm,
            r.pulse_contrast_mohm,r.pulse_median_wave_ptp_mohm,None,None])
        if pd.notna(r.delta_rho_signed_ohm_m):
            n=i+5
            formulas.extend([(i,13,f"=J{n}*L{n}/(1000*K{n})"),(i,14,f"=J{n}*M{n}/(1000*ABS(K{n}))")])
    vals=tab("Δρ за 10–15 с","Условное Δρ по заднему сигналу в расширенных окнах",
        "Для сопоставимости сохранены базовое ρ по исходным 8 с на 60 мм и чувствительность J на соответствующем размере. Изменены только длительность анализа и отбор циклов отдельно по задней волне. Для неоднозначного дыхательного участка оценка диагностическая.",
        "Источники — extended_holds/rho_long_windows.csv, flat_fields.csv, fem60_fields.csv. При 60 мм количественные оценки пульса в этих данных отсутствуют.",
        GROUP_COLS+[col("Размер, мм",12),col("Привязка",23),col("Начало, с",12,F1),col("Конец, с",12,F1),
        col("Оценка дыхания",35),col("Задних циклов",14),col("Модель",47),col("Базовое ρ, Ом·м",16,F4),
        col("J, Ом",14,F4),col("Знаковый ΔZ, мОм",17,F3),col("Размах Z, мОм",17,F3),
        col("Знаковое Δρ, Ом·м",18,F6),col("Размах ρ, Ом·м",18,F6)],rows,formulas)
    return [counts,vals]


def main():
    pulse = pd.read_csv(s.HERE/"rho_by_size.csv")
    mix = pd.read_csv(s.HERE/"rho_ct_mixtures.csv")
    sheets = overview(pulse) + extended_tables(pulse) + [paired_leads(),pulse_table(pulse),fem_fit_table()] + flat_tables() + [bilateral_table(),check_table(pulse)] + ct_tables(mix)
    out = s.PRIVATE / "workbook_build/tables.json"
    out.parent.mkdir(exist_ok=True, parents=True)
    out.write_text(json.dumps(clean(sheets), ensure_ascii=False, allow_nan=False), encoding="utf-8")
    print(out.name, [len(tab["rows"]) for tab in sheets])


if __name__ == "__main__":
    main()


