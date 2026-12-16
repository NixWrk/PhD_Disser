"""Reproduce KR3 from the three local, closed runs. No write to their directories."""
from recover import ES,FILES,OUTPUT,SRC,save,recover
from pulse import pulse
from check_tables import check_first, check_second, check_third, third
from effects import effects,baselines,ambiguity
from conditions import history,channels,signs,conditions

def main():
    first,second,third_tab=recover()
    check_first(first)
    check_second(first,second)
    setups,scenarios,data=third(third_tab)
    check_third(data)
    effects(setups,scenarios,data)
    baselines(scenarios,data)
    ambiguity(setups,scenarios,data,first)
    signs(setups,scenarios,data)
    channels(scenarios,data)
    conditions(setups,scenarios,data)
    pulse(scenarios,data)
    history()
    def label(path):
        for root,key in zip(SRC,("I","II","III"),strict=True):
            prefix=root.relative_to(ES.parent).as_posix()+"/"
            if path.startswith(prefix):return key+"/"+path[len(prefix):]
        return path
    save("sources.csv",[dict(source=label(p),sha256_LF=h) for p,h in sorted(FILES.items())])
    print("Verified",len(OUTPUT),"tables",len(FILES),"additional source tables")

if __name__=="__main__":main()
