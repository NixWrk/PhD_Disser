"""Повторное применение сохранённой расчётной цепочки к новым двум записям."""
from pathlib import Path
import importlib.util,sys
from prepare_two_lateral import HERE,ROOT,OLD,OUT,read,write,sha

def main():
    # Read-only imports; no original script is executed as __main__.
    sys.path.insert(0,str(OLD))
    spec=importlib.util.spec_from_file_location('scorpion_saved_analysis',OLD/'analyze_fem.py')
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    target=OUT/'raw_tables';target.mkdir(exist_ok=True)
    module.HERE=target;module.OUT=OUT
    module.OLD=OLD.parent/'calculation_20261109_scorpion_sv'
    # Public figures are generated separately with anonymised Russian captions.
    module.plot=lambda *args:None
    module.main()
    write(OUT/'analysis_binding.json',dict(source=str(OLD/'analyze_fem.py'),source_sha256=sha(OLD/'analyze_fem.py'),
        local_override=dict(HERE=str(target),OUT=str(OUT),OLD=str(module.OLD)),
        numerical_equations_changed=False,plots_suppressed=True))
if __name__=='__main__':main()
