"""Дополнительный процесс. Приоритет у допущенных состояний VII."""
import queue18 as q

if __name__=="__main__":
    pending=q.pending
    def ordered():
        yield from sorted(pending(),key=lambda x:x[1][-1]==0)
    q.pending=ordered
    q.main("3")
