import time
from contextlib import contextmanager
from fovea.models import Span
from fovea.store import TraceStore

class FoveaTracer:
    def __init__(self,store: TraceStore | None = None): 
        self.store = store or TraceStore()

    @contextmanager
    def span(self, trace_id: str , name: str , kind: str):
        s = Span(trace_id=trace_id,name=name,kind=kind)
        try:
            yield s
        except Exception as e:
            s.status = "error"
            s.error = str(e)
            raise
        finally:
            s.end_time = time.time()
            self.store.save_span(s)



if __name__ == "__main__":
    tracer = FoveaTracer(TraceStore(":memory:"))
    with tracer.span("tr_1", "tool.get_order", "tool") as s:
        time.sleep(0.05)
        s.outputs = {"amount_usd": 49.0}
    print(tracer.store.get_trace("tr_1"))