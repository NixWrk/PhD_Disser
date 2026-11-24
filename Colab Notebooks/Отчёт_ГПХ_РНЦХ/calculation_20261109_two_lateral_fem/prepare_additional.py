"""Дополнительные объёмные узлы тем же проверенным алгоритмом, без новой сетки."""
import importlib.util,sys
from prepare_two_lateral import HERE,ROOT,OLD,OUT,sha,write
sub=sys.argv[1];factors=[float(v) for v in sys.argv[2:]]
source=OLD/'exploratory/extended_volume/extend_prepare.py'
spec=importlib.util.spec_from_file_location('reuse_extended_geometry',source)
m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
target=OUT/'additional_geometry';target.mkdir(exist_ok=True)
m.HERE=target
write(target/f'producer_binding_{sub}.json',dict(source=str(source),sha256=sha(source),
    output_override=str(target),factors=factors,reason='Проверка отсутствующего пересечения; КТ-фазовые цели не использованы'))
m.prepare(sub,factors)
