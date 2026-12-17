"""Входы У3 после независимой проверки границы жира."""
import types
from . import bind6,connected6,interface6


def _adapt(fn):
    b=types.SimpleNamespace(**dict(vars(bind6),grid_info=interface6.grid_info))
    return types.FunctionType(fn.__code__,dict(fn.__globals__,b=b),fn.__name__,fn.__defaults__)


pair=_adapt(connected6.pair)
connected=_adapt(connected6.connected)


def corrected(req):
    if req["leads"]==["B60","A22"]:return connected(req,pair(req["level"]))
    return interface6.corrected(req,"side60")
