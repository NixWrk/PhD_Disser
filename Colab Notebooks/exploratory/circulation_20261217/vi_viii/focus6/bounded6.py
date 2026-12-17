"""ЭС3.5. У3. Дополнительное сгущение с исходным ограничением числа узлов."""
import nested6 as geom
import bind6
from refine6 import read,check

def build():
    geom.RADII[2]=(4.,1.8)
    geom.build("side60",2)
    result=read(geom.WORK/"side60/L2/ready.json")
    check(result["spec"]["radii"]==[4.,1.8],"selection")
    for level in (1,2):bind6.make("side60",level)

if __name__=="__main__":build()
