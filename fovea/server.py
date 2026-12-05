"""FastAPI trace collector and Trace Waterfall web UI for Fovea.

Run locally with:
    uvicorn fovea.server:app --reload
Then open http://127.0.0.1:8000 in your browser.
"""

from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse

from fovea.models import Span
from fovea.store import TraceStore

app = FastAPI(title="Fovea Observability")
store = TraceStore("fovea_traces.db")


# GET /api/traces?limit=30 -> returns summary list of recent traces for the left sidebar
@app.get("/api/traces")
def list_traces(limit: int = 30):
    return store.list_traces(limit=limit)


# {trace_id} is a URL path parameter (for example: /api/traces/tr_1e9b5ea020da)
@app.get("/api/traces/{trace_id}")
def get_trace(trace_id: str):
    spans = store.get_trace(trace_id)
    if not spans:
        # HTTPException sends a proper HTTP 404 JSON error instead of crashing
        raise HTTPException(status_code=404, detail="Trace not found")

    result = []
    for sp in spans:
        # model_dump() turns the Pydantic Span into a plain Python dict.
        # @property fields like duration_ms are not in model_dump(), so we add it explicitly.
        data = sp.model_dump()
        data["duration_ms"] = sp.duration_ms
        result.append(data)
    return result


# POST /api/spans -> lets external agents send spans to Fovea over HTTP.
# FastAPI automatically validates the incoming JSON body against our Pydantic Span model.
@app.post("/api/spans")
def ingest_span(span: Span):
    store.save_span(span)
    return {"status": "saved", "span_id": span.span_id}


WATERFALL_HTML = """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <title>Fovea - Trace Waterfall</title>
  <style>
    * { box-sizing: border-box; }
    body {
      margin: 0;
      font-family: ui-sans-serif, system-ui, -apple-system, sans-serif;
      background: #0f1117;
      color: #e6edf3;
      display: flex;
      height: 100vh;
    }
    .sidebar {
      width: 300px;
      border-right: 1px solid #262c36;
      padding: 16px;
      overflow-y: auto;
    }
    .sidebar h2 { margin: 0 0 12px; font-size: 18px; }
    .trace-item {
      padding: 10px;
      border: 1px solid #262c36;
      border-radius: 6px;
      margin-bottom: 8px;
      cursor: pointer;
      background: #161b22;
    }
    .trace-item:hover, .trace-item.active { border-color: #58a6ff; }
    .trace-meta { font-size: 12px; color: #8b949e; margin-top: 4px; }
    .main { flex: 1; padding: 20px; overflow-y: auto; }
    .row {
      display: flex;
      align-items: center;
      padding: 8px 6px;
      border-bottom: 1px solid #1f242c;
      cursor: pointer;
    }
    .row:hover { background: #161b22; }
    .label {
      width: 260px;
      font-size: 13px;
      white-space: nowrap;
      overflow: hidden;
      text-overflow: ellipsis;
    }
    .badge {
      display: inline-block;
      font-size: 11px;
      padding: 2px 6px;
      border-radius: 4px;
      margin-right: 6px;
      text-transform: uppercase;
    }
    .kind-agent { background: #6e40c9; }
    .kind-llm { background: #1f6feb; }
    .kind-tool { background: #238636; }
    .kind-error { background: #da3633; }
    .track {
      flex: 1;
      height: 18px;
      background: #161b22;
      border-radius: 4px;
      position: relative;
      margin: 0 12px;
    }
    .bar {
      position: absolute;
      top: 2px;
      height: 14px;
      border-radius: 3px;
      min-width: 4px;
    }
    .dur { width: 90px; text-align: right; font-size: 12px; color: #8b949e; }
    .inspector {
      margin-top: 20px;
      background: #161b22;
      border: 1px solid #262c36;
      border-radius: 8px;
      padding: 16px;
    }
    pre {
      background: #0d1117;
      padding: 12px;
      border-radius: 6px;
      overflow-x: auto;
      font-size: 12px;
    }
  </style>
</head>
<body>
  <div class="sidebar">
    <h2>Fovea Traces</h2>
    <div id="trace-list">Loading...</div>
  </div>
  <div class="main">
    <h2 id="trace-title">Select a trace</h2>
    <div id="waterfall"></div>
    <div class="inspector" id="inspector" style="display:none;">
      <h3 id="span-title"></h3>
      <p id="span-meta" class="trace-meta"></p>
      <h4>Inputs</h4>
      <pre id="span-inputs"></pre>
      <h4>Outputs</h4>
      <pre id="span-outputs"></pre>
      <h4>Attributes (OpenTelemetry GenAI)</h4>
      <pre id="span-attrs"></pre>
    </div>
  </div>

  <script>
    async function loadTraces() {
      const res = await fetch('/api/traces');
      const traces = await res.json();
      const list = document.getElementById('trace-list');
      list.innerHTML = '';

      if (traces.length === 0) {
        list.innerHTML = '<p class="trace-meta">No traces yet. Run demo_agent first.</p>';
        return;
      }

      traces.forEach((t, idx) => {
        const div = document.createElement('div');
        div.className = 'trace-item';
        div.innerHTML = `
          <div><strong>${t.root_name}</strong></div>
          <div class="trace-meta">${t.trace_id} | ${t.span_count} spans | ${t.duration_ms} ms</div>
        `;
        div.onclick = () => {
          document.querySelectorAll('.trace-item').forEach(el => el.classList.remove('active'));
          div.classList.add('active');
          loadWaterfall(t.trace_id);
        };
        list.appendChild(div);
        if (idx === 0) div.click();
      });
    }

    async function loadWaterfall(traceId) {
      const res = await fetch('/api/traces/' + traceId);
      const spans = await res.json();
      document.getElementById('trace-title').textContent = 'Trace: ' + traceId;

      // Find the earliest start and latest end across all spans to set 0%..100% of the timeline
      const minStart = Math.min(...spans.map(s => s.start_time));
      const maxEnd = Math.max(...spans.map(s => s.end_time || s.start_time));
      const totalDuration = Math.max(maxEnd - minStart, 0.001);

      const container = document.getElementById('waterfall');
      container.innerHTML = '';

      spans.forEach(s => {
        // leftPct = where this span starts on the timeline; widthPct = how long it lasted
        const leftPct = ((s.start_time - minStart) / totalDuration) * 100;
        const spanEnd = s.end_time || s.start_time;
        const widthPct = Math.max(((spanEnd - s.start_time) / totalDuration) * 100, 0.8);
        const colorClass = s.status === 'error' ? 'kind-error' : ('kind-' + s.kind);

        const row = document.createElement('div');
        row.className = 'row';
        row.innerHTML = `
          <div class="label" style="padding-left:${s.parent_span_id ? 18 : 0}px">
            <span class="badge ${colorClass}">${s.kind}</span>${s.name}
          </div>
          <div class="track">
            <div class="bar ${colorClass}" style="left:${leftPct}%; width:${widthPct}%;"></div>
          </div>
          <div class="dur">${s.duration_ms} ms</div>
        `;
        row.onclick = () => showInspector(s);
        container.appendChild(row);
      });

      if (spans.length > 0) showInspector(spans[0]);
    }

    function showInspector(s) {
      document.getElementById('inspector').style.display = 'block';
      document.getElementById('span-title').textContent = `${s.name} (${s.kind} | ${s.status})`;
      document.getElementById('span-meta').textContent =
        `span_id: ${s.span_id} | parent: ${s.parent_span_id || 'root'} | duration: ${s.duration_ms} ms` +
        (s.error ? ` | ERROR: ${s.error}` : '');
      document.getElementById('span-inputs').textContent = JSON.stringify(s.inputs, null, 2);
      document.getElementById('span-outputs').textContent = JSON.stringify(s.outputs, null, 2);
      document.getElementById('span-attrs').textContent = JSON.stringify(s.attributes, null, 2);
    }

    loadTraces();
  </script>
</body>
</html>
"""


# response_class=HTMLResponse tells FastAPI to serve raw HTML instead of JSON
@app.get("/", response_class=HTMLResponse)
def home():
    return WATERFALL_HTML
