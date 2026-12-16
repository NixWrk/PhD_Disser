"""Apply the supplied sheet formatter to the local XLSX, including on Windows."""
import argparse
import os
from pathlib import Path
import runpy
import stat
import sys

HERE = Path(__file__).resolve().parent
FILE = HERE/"private/back_19_11.xlsx"
TABS = ("Сравнение","Отбор","Сетка","Чувствительность","Записи","Профили")


def apply(path):
    if os.name=="nt" and not hasattr(os,"fchmod"):
        # Windows temporary files in this directory inherit its ACL. The source and
        # temporary workbook must both be writable. No permission change is needed.
        def writable(handle,mode):
            if not (mode&stat.S_IWRITE and os.fstat(handle).st_mode&stat.S_IWRITE):
                raise PermissionError("Read-only workbook")
        os.fchmod = writable
    sys.path.insert(0,str(path))
    sys.dont_write_bytecode=True
    roles = [v for i,t in enumerate(TABS) for v in ("--print-output" if i<4 else "--print-input",t)]
    ranges = [v for t,last in zip(TABS,"OKJJRP",strict=True)
              for v in ("--title",t+"!B2:"+last+"2","--gutter",t+"!A")]
    # Apply print settings again after the workbook calculation defaults are saved.
    for name,args in [("set_default_font",["--middle",*roles]),("set_default_font",["--middle",*roles]),
                      ("check_style",["--middle",*roles,*ranges]),
                      ("check_formulas",["--direct-link","Сравнение!G7:G22"])]:
        script = path/(name+".py")
        sys.argv = [str(script),str(FILE),*args]
        try:
            runpy.run_path(str(script),run_name="__main__")
        except SystemExit as exc:
            if exc.code: raise


if __name__=="__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("tools",type=Path)
    apply(cli.parse_args().tools.resolve())
