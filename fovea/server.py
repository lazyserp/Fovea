"""FastAPI trace collector, evals API, and Trace Waterfall UI."""

from __future__ import annotations

from typing import Literal

from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from pydantic import BaseModel

from fovea.detector import analyze_trace
from fovea.drift import detect_drift
from fovea.experiments import diff_experiments
from fovea.models import Span
from fovea.replay import promote_trace_to_case
from fovea.store import TraceStore

app = FastAPI(title="Fovea Observability & Evals")
store = TraceStore("fovea_traces.db")


class AnnotationRequest(BaseModel):
    label: Literal["pass", "fail"]
    failure_tag: str = ""
    note: str = ""


@app.get("/api/traces")
def list_traces(limit: int = 40):
    traces = store.list_traces(limit=limit)
    for t in traces:
        ann = store.get_annotation(t["trace_id"])
        t["label"] = ann["label"] if ann else None
    return traces


@app.get("/api/traces/{trace_id}")
def get_trace(trace_id: str):
    spans = store.get_trace(trace_id)
    if not spans:
        raise HTTPException(status_code=404, detail="Trace not found")

    result = []
    for sp in spans:
        data = sp.model_dump()
        data["duration_ms"] = sp.duration_ms
        result.append(data)
    return result


@app.post("/api/spans")
def ingest_span(span: Span):
    store.save_span(span)
    return {"status": "saved", "span_id": span.span_id}


@app.get("/api/traces/{trace_id}/analysis")
def get_trace_analysis(trace_id: str):
    spans = store.get_trace(trace_id)
    if not spans:
        raise HTTPException(status_code=404, detail="Trace not found")
    return {
        "trace_id": trace_id,
        "alerts": analyze_trace(spans),
        "annotation": store.get_annotation(trace_id),
    }


@app.post("/api/traces/{trace_id}/annotate")
def annotate_trace(trace_id: str, body: AnnotationRequest):
    if not store.get_trace(trace_id):
        raise HTTPException(status_code=404, detail="Trace not found")
    store.save_annotation(trace_id, body.label, body.failure_tag, body.note)
    return {"status": "saved", "annotation": store.get_annotation(trace_id)}


@app.post("/api/traces/{trace_id}/promote")
def promote_trace(trace_id: str):
    if not store.get_trace(trace_id):
        raise HTTPException(status_code=404, detail="Trace not found")
    return promote_trace_to_case(store, trace_id)


@app.get("/api/golden")
def list_golden():
    return store.list_golden_cases()


@app.get("/api/summary")
def get_summary():
    return store.get_failure_summary()


@app.get("/api/experiments")
def list_experiments(limit: int = 20):
    return store.list_experiments(limit=limit)


@app.get("/api/experiments/diff")
def get_experiment_diff(base: str, candidate: str):
    b = store.get_experiment(base)
    c = store.get_experiment(candidate)
    if not b or not c:
        raise HTTPException(status_code=404, detail="Experiment not found")
    return diff_experiments(b, c)


@app.get("/api/drift")
def get_drift(recent: int = 10, baseline: int = 20):
    return detect_drift(store, recent_window=recent, baseline_window=baseline)


WATERFALL_HTML = """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <title>Fovea - Agent Observability & Evals</title>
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
      width: 340px;
      border-right: 1px solid #262c36;
      padding: 16px;
      overflow-y: auto;
    }
    .sidebar h2 { margin: 0 0 12px; font-size: 18px; }
    .summary-box {
      background: #161b22;
      border: 1px solid #262c36;
      border-radius: 8px;
      padding: 12px;
      margin-bottom: 12px;
      font-size: 13px;
    }
    .summary-row { display: flex; justify-content: space-between; margin: 4px 0; }
    .tag-bar {
      display: flex;
      justify-content: space-between;
      font-size: 12px;
      padding: 4px 8px;
      margin-top: 4px;
      background: #21262d;
      border-radius: 4px;
    }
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
    .pill {
      display: inline-block;
      font-size: 11px;
      padding: 2px 6px;
      border-radius: 4px;
      font-weight: 600;
      text-transform: uppercase;
      float: right;
    }
    .pill-pass { background: #1f6f3d; color: #d2fedb; }
    .pill-fail { background: #8e2323; color: #ffdcd7; }
    .main { flex: 1; padding: 20px; overflow-y: auto; }
    .panel {
      background: #161b22;
      border: 1px solid #262c36;
      border-radius: 8px;
      padding: 14px;
      margin-bottom: 16px;
    }
    .alert-item {
      padding: 8px 10px;
      border-radius: 6px;
      margin-top: 6px;
      font-size: 13px;
      background: #2d1619;
      border: 1px solid #da3633;
    }
    .alert-ok { font-size: 13px; color: #3fb950; }
    .annotate-controls {
      display: flex;
      flex-wrap: wrap;
      gap: 8px;
      align-items: center;
      margin-top: 8px;
    }
    button {
      padding: 7px 14px;
      border: none;
      border-radius: 6px;
      cursor: pointer;
      font-weight: 600;
      font-size: 13px;
    }
    .btn-pass { background: #238636; color: #fff; }
    .btn-fail { background: #da3633; color: #fff; }
    .btn-promote { background: #1f6feb; color: #fff; }
    select, input[type="text"] {
      background: #0d1117;
      color: #e6edf3;
      border: 1px solid #30363d;
      border-radius: 6px;
      padding: 7px 10px;
      font-size: 13px;
    }
    input[type="text"] { flex: 1; min-width: 160px; }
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
    <h2>Fovea</h2>
    <div class="summary-box">
      <strong>Failure Taxonomy</strong>
      <div id="summary-body" class="trace-meta">Loading...</div>
    </div>
    <div class="summary-box">
      <strong>Experiments & Drift</strong>
      <div id="exp-body" class="trace-meta">Loading...</div>
    </div>
    <div id="trace-list">Loading...</div>
  </div>

  <div class="main">
    <h2 id="trace-title">Select a trace</h2>

    <div class="panel" id="alerts-panel" style="display:none;">
      <strong>Silent-Failure Detectors</strong>
      <div id="alerts-body"></div>
    </div>

    <div class="panel" id="annotate-panel" style="display:none;">
      <strong>Review &amp; Labeling</strong>
      <span class="trace-meta" style="margin-left:8px;">Hotkeys: [p] Pass | [f] Fail | [j]/[k] Next/Prev</span>
      <div class="annotate-controls">
        <button class="btn-pass" onclick="saveLabel('pass')">Pass (p)</button>
        <button class="btn-fail" onclick="saveLabel('fail')">Fail (f)</button>
        <select id="failure-tag">
          <option value="">-- failure tag --</option>
          <option value="policy_violation">policy_violation</option>
          <option value="prompt_injection">prompt_injection</option>
          <option value="wrong_tool_args">wrong_tool_args</option>
          <option value="hallucination">hallucination</option>
          <option value="tool_loop">tool_loop</option>
          <option value="other">other</option>
        </select>
        <input type="text" id="failure-note" placeholder="Add a note..." />
        <button class="btn-promote" onclick="promoteCurrent()">Promote to Replay Test</button>
      </div>
      <div id="annotation-status" class="trace-meta" style="margin-top:6px;"></div>
    </div>

    <div id="waterfall"></div>

    <div class="panel" id="inspector" style="display:none; margin-top:20px;">
      <h3 id="span-title" style="margin-top:0;"></h3>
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
    let allTraces = [];
    let currentIndex = -1;
    let currentTraceId = null;

    async function loadSummary() {
      const [sumRes, expRes, driftRes, goldRes] = await Promise.all([
        fetch('/api/summary'),
        fetch('/api/experiments'),
        fetch('/api/drift'),
        fetch('/api/golden'),
      ]);
      const s = await sumRes.json();
      const exps = await expRes.json();
      const drift = await driftRes.json();
      const golden = await goldRes.json();

      let html = `
        <div class="summary-row"><span>Labeled</span><strong>${s.total_labeled}</strong></div>
        <div class="summary-row"><span>Passed</span><strong style="color:#3fb950;">${s.passed}</strong></div>
        <div class="summary-row"><span>Failed</span><strong style="color:#f85149;">${s.failed}</strong></div>
        <div class="summary-row"><span>Golden Tests</span><strong>${golden.length}</strong></div>
      `;
      if (s.by_tag.length > 0) {
        html += '<div style="margin-top:8px;"><strong>Top Failure Tags</strong></div>';
        s.by_tag.forEach(item => {
          html += `<div class="tag-bar"><span>${item.tag}</span><strong>${item.count}</strong></div>`;
        });
      }
      document.getElementById('summary-body').innerHTML = html;

      let expHtml = `<div class="summary-row"><span>Drift Status</span><strong>${drift.status}</strong></div>`;
      if (exps.length === 0) {
        expHtml += '<div class="trace-meta">Run python -m demo_agent.benchmark</div>';
      } else {
        exps.slice(0, 4).forEach(e => {
          expHtml += `<div class="tag-bar"><span>${e.agent_version}</span><strong>${(e.pass_rate * 100).toFixed(0)}% (${e.avg_tokens.toFixed(0)} tok)</strong></div>`;
        });
      }
      document.getElementById('exp-body').innerHTML = expHtml;
    }

    async function loadTraces(keepTraceId = null) {
      const res = await fetch('/api/traces');
      allTraces = await res.json();
      const list = document.getElementById('trace-list');
      list.innerHTML = '';

      if (allTraces.length === 0) {
        list.innerHTML = '<p class="trace-meta">No traces yet. Run demo_agent first.</p>';
        return;
      }

      allTraces.forEach((t, idx) => {
        const div = document.createElement('div');
        div.className = 'trace-item';
        const badge = t.label ? `<span class="pill pill-${t.label}">${t.label}</span>` : '';
        div.innerHTML = `
          <div>${badge}<strong>${t.root_name}</strong></div>
          <div class="trace-meta">${t.trace_id} | ${t.span_count} spans | ${t.duration_ms} ms</div>
        `;
        div.onclick = () => selectTrace(idx);
        list.appendChild(div);
      });

      const targetIdx = keepTraceId
        ? Math.max(0, allTraces.findIndex(t => t.trace_id === keepTraceId))
        : 0;
      selectTrace(targetIdx);
    }

    async function selectTrace(idx) {
      if (idx < 0 || idx >= allTraces.length) return;
      currentIndex = idx;
      currentTraceId = allTraces[idx].trace_id;

      document.querySelectorAll('.trace-item').forEach((el, i) => {
        el.classList.toggle('active', i === idx);
      });

      await Promise.all([loadWaterfall(currentTraceId), loadAnalysis(currentTraceId)]);
    }

    async function loadAnalysis(traceId) {
      const res = await fetch(`/api/traces/${traceId}/analysis`);
      const data = await res.json();

      document.getElementById('alerts-panel').style.display = 'block';
      document.getElementById('annotate-panel').style.display = 'block';

      const alertsBody = document.getElementById('alerts-body');
      if (data.alerts.length === 0) {
        alertsBody.innerHTML = '<div class="alert-ok">No silent-failure alerts triggered.</div>';
      } else {
        alertsBody.innerHTML = data.alerts
          .map(a => `<div class="alert-item"><strong>[${a.severity.toUpperCase()}] ${a.code}</strong>: ${a.message}</div>`)
          .join('');
      }

      const ann = data.annotation;
      document.getElementById('failure-tag').value = ann ? ann.failure_tag : '';
      document.getElementById('failure-note').value = ann ? ann.note : '';
      document.getElementById('annotation-status').textContent = ann
        ? `Current label: ${ann.label.toUpperCase()}${ann.failure_tag ? ' (' + ann.failure_tag + ')' : ''}`
        : 'Not labeled yet.';
    }

    async function saveLabel(label) {
      if (!currentTraceId) return;
      const tag = label === 'fail' ? document.getElementById('failure-tag').value : '';
      const note = document.getElementById('failure-note').value;

      await fetch(`/api/traces/${currentTraceId}/annotate`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ label: label, failure_tag: tag, note: note }),
      });

      await loadSummary();
      await loadTraces(currentTraceId);
    }

    async function promoteCurrent() {
      if (!currentTraceId) return;
      const res = await fetch(`/api/traces/${currentTraceId}/promote`, { method: 'POST' });
      const data = await res.json();
      document.getElementById('annotation-status').textContent =
        `Promoted trace to Golden Replay Test: ${data.case_id} (${data.recorded_tool_count} recorded tool steps)`;
      await loadSummary();
    }

    async function loadWaterfall(traceId) {
      const res = await fetch('/api/traces/' + traceId);
      const spans = await res.json();
      document.getElementById('trace-title').textContent = 'Trace: ' + traceId;

      const minStart = Math.min(...spans.map(s => s.start_time));
      const maxEnd = Math.max(...spans.map(s => s.end_time || s.start_time));
      const totalDuration = Math.max(maxEnd - minStart, 0.001);

      const container = document.getElementById('waterfall');
      container.innerHTML = '';

      spans.forEach(s => {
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

    document.addEventListener('keydown', (e) => {
      if (['INPUT', 'TEXTAREA', 'SELECT'].includes(document.activeElement.tagName)) return;
      if (e.key === 'p') saveLabel('pass');
      if (e.key === 'f') saveLabel('fail');
      if (e.key === 'j') selectTrace(currentIndex + 1);
      if (e.key === 'k') selectTrace(currentIndex - 1);
    });

    loadSummary();
    loadTraces();
  </script>
</body>
</html>
"""


@app.get("/", response_class=HTMLResponse)
def home():
    return WATERFALL_HTML
