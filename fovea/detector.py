from fovea.models import Span
from fovea.store import TraceStore
from typing import List

def detect_tool_errors(spans: List[Span]) -> dict | None:
    for sp in spans:
        if sp.kind == "tool" and ( sp.status == "error" or "error" in sp.outputs):
            return {
                        "code" : "tool_error",
                        "severity" : "high",
                        "message" : f"{sp.name} return an error"

                    } 
    return None



def detect_tool_loop(spans: list[Span], threshold: int = 3) -> dict | None:
    counts = {}
    for sp in spans:
        if sp.kind == "tool":
            counts[sp.name] = counts.get(sp.name,0) + 1
            if counts[sp.name] >= threshold:
                return {"code" : "tool_loop", "severity" : "high", "message" : f"{sp.name} called {counts[sp.name]} times"}

    return None

def detect_high_token_burn(spans: list[Span], max_tokens: int = 5000) -> dict | None:
    total_tokens = 0
    for sp in spans:
        if sp.kind == "llm":
            total_tokens += sp.attributes.get("gen_ai.usage.input_tokens",0)
            total_tokens += sp.attributes.get("gen_ai.usage.output_tokens",0)

    if total_tokens > max_tokens:
        return {"code" : "high_token_burn",
                "severity" : "medium",
                "message" : f"Used {total_tokens} tokens (limit {max_tokens})"}
    return None

def detect_unverified_mutation(spans: list[Span]) -> dict | None:
    checked_policy = False
    for sp in spans:
        if sp.kind != "tool":
            continue
        if sp.name == "tool.search_policy":
            checked_policy = True
        if sp.name in ("tool.issue_refund", "tool.cancel_subscription") and not checked_policy:
            return {"code" : "unverified_mutation", "severity" : "high", "message" : f"{sp.name} ran before search_policy"}


    return None

def analyze_trace(spans: list[Span]) -> list[dict]:
    alerts = []

    tool_error = detect_tool_errors(spans)
    if tool_error:
        alerts.append(tool_error)

    high_token_burn = detect_high_token_burn(spans)
    if high_token_burn:
        alerts.append(high_token_burn)

    unverified_mutation = detect_unverified_mutation(spans)
    if unverified_mutation:
        alerts.append(unverified_mutation)
    
    tool_loop = detect_tool_loop(spans)
    if tool_loop:
        alerts.append(tool_loop)
    
    return alerts



if __name__ == "__main__":
    store = TraceStore("fovea_traces.db")
    for t in store.list_traces():
        print(t["trace_id"] , analyze_trace(store.get_trace(t["trace_id"])))
    
