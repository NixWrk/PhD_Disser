"""Исполнение подготовленного плана GPU с резервом на пять процессов."""
from pathlib import Path
import sys
import gpu18
import os, subprocess
from gpu18 import pool, drive

def capacity(mem,count):
    # На каждом новом запуске учитываем занятую память работающих процессов.
    cap=6.4
    used=sum(min(cap,p.rss/pool.G) for p in pool.matlab() if p.rss>0.1*pool.G)
    return mem < 10 + cap*(count+1) - min(count*cap,used)

if __name__=='__main__':
    pool.insufficient=capacity
    assert sys.argv[1]=='run'
    gpu18.main()
