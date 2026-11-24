// SPDX-License-Identifier: Apache-2.0
// Request-level drilldown for trace_export.py, using the same time origin as the main timeline.
(function () {
  "use strict";

  const number = new Intl.NumberFormat("zh-CN", { maximumFractionDigits: 3 });
  const colors = {
    edge: "#137c81", queue: "#a16514", network: "#4075aa", host: "#778594",
    cloud: "#405fa6", output: "#137051", native: "#7552a1"
  };
  const ms = value => Number.isFinite(value) ? number.format(value) + " ms" : "—";
  const span = (start, end) => Number.isFinite(start) && Number.isFinite(end) ? end - start : null;

  function el(tag, name, text) {
    const node = document.createElement(tag);
    if (name) node.className = "rq-" + name;
    if (text !== undefined) node.textContent = text;
    return node;
  }

  function style() {
    if (document.getElementById("rq-waterfall-css")) return;
    const sheet = document.createElement("style");
    sheet.id = "rq-waterfall-css";
    sheet.textContent = `
.rq-root{--rq-line:#dce5eb;--rq-muted:#526477;--rq-accent:#146970;color:#172c40;font:inherit;min-width:0}
.rq-root *{box-sizing:border-box}
.rq-root button,.rq-root select{font:inherit;color:inherit;letter-spacing:normal}
.rq-root button{cursor:pointer;text-transform:none}
.rq-root button:focus-visible,.rq-root select:focus-visible,.rq-root summary:focus-visible{outline:2px solid #137c81;outline-offset:2px;position:relative;z-index:2}
.rq-tools,.rq-nav,.rq-sectionline,.rq-scale,.rq-chartaxis{display:flex;align-items:center;gap:.6rem}
.rq-tools{gap:.8rem;align-items:end;flex-wrap:wrap}
.rq-field{display:grid;gap:.3rem;max-width:100%;font-size:.84rem;font-weight:650;color:#405367}
.rq-select{appearance:none;min-height:37px;color:#24394a!important;background:#fff;border:1px solid #c6d5df;border-radius:6px;padding:.38rem 2.1rem .38rem .65rem;max-width:100%;font-size:.9rem!important;background-image:linear-gradient(45deg,transparent 50%,#55717f 50%),linear-gradient(135deg,#55717f 50%,transparent 50%);background-position:calc(100% - 15px) 52%,calc(100% - 11px) 52%;background-size:4px 4px;background-repeat:no-repeat}
.rq-nav{gap:.35rem;flex-wrap:wrap}
.rq-btn{min-height:37px;padding:.35rem .66rem;border:1px solid #c6d5df;background:#fff;border-radius:6px;font-size:.86rem!important}
.rq-btn:hover,.rq-waterrow:hover{background:#edf6f5}
.rq-btn:disabled{color:#91a0aa;cursor:default;background:#f6f8fa}
.rq-metrics{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));border-block:1px solid var(--rq-line);margin:1rem 0;padding:.77rem 0;gap:.75rem}
.rq-stat{min-width:0;display:grid;gap:.22rem;padding:0 .85rem;border-left:1px solid var(--rq-line)}
.rq-stat:first-child{padding-left:0;border-left:0}
.rq-k,.rq-scale,.rq-chartaxis,.rq-note,.rq-stepmeta{font-size:.84rem;color:var(--rq-muted);line-height:1.5}
.rq-v{font-size:1.02rem;font-weight:670;font-variant-numeric:tabular-nums;overflow-wrap:anywhere}
.rq-sectionline{justify-content:space-between;flex-wrap:wrap;gap:.3rem .9rem;margin:.85rem 0 .25rem}
.rq-subtitle,.rq-drawer>summary{font-size:.95rem;font-weight:700;color:#203746}
.rq-number,.rq-scale,.rq-chartaxis,.rq-stepmeta,.rq-readout{font-variant-numeric:tabular-nums}
.rq-note,.rq-stepmeta,.rq-readout{margin:.25rem 0 .5rem}
.rq-drawer{border-bottom:1px solid var(--rq-line);padding:.65rem 0 .75rem}
.rq-drawer>summary{cursor:pointer;list-style:revert}
.rq-stepmeta{color:#334b63}
.rq-tokenchart{overflow-x:auto;overflow-y:hidden;padding:3px 0 5px;scrollbar-width:thin}
.rq-bars{height:74px;display:grid;grid-auto-flow:column;grid-auto-columns:minmax(3px,1fr);gap:1px;border-bottom:1px solid #b7cad3;background:repeating-linear-gradient(to top,transparent 0,transparent calc(50% - 1px),#eaf0f3 calc(50% - 1px),#eaf0f3 50%)}
.rq-barbtn{position:relative;border:0;background:transparent;min-height:0;min-width:0;width:100%;padding:0;border-radius:1px}
.rq-bar{position:absolute;bottom:0;left:0;right:0;border-radius:2px 2px 0 0;background:#5ca59f;min-height:2px;pointer-events:none}
.rq-barbtn[data-first] .rq-bar{background:#8d9cac}
.rq-barbtn[aria-pressed=true] .rq-bar,.rq-barbtn:hover .rq-bar,.rq-barbtn:focus-visible .rq-bar{background:#165b83}
.rq-barbtn[aria-pressed=true]{background:#d9eaf1}
.rq-chartaxis,.rq-scale{justify-content:space-between;gap:.4rem}
.rq-readout{min-height:1.3em;color:#344d60;font-size:.86rem}
.rq-water{margin:.3rem 0 .6rem}
.rq-waterrow,.rq-waterhead{display:grid;grid-template-columns:minmax(8rem,13.1rem) minmax(3rem,1fr) minmax(5.5rem,auto);align-items:center;gap:.75rem;width:100%;padding:.3rem .18rem}
.rq-waterhead{font-size:.8rem;color:var(--rq-muted)}
.rq-waterrow{text-align:left;min-height:29px;border:0;border-bottom:1px solid #edf1f4;background:transparent;border-radius:0;font-size:.84rem!important}
.rq-waterrow:last-child{border-bottom:0}
.rq-waterlabel{overflow-wrap:anywhere}
.rq-track{display:block;height:14px;position:relative;min-width:0;background:#f2f5f7;border-radius:3px}
.rq-segment{display:block;height:8px;position:absolute;top:3px;border-radius:2px;min-width:2px;max-width:100%}
.rq-number{text-align:right;white-space:nowrap}
.rq-sectionline .rq-btn{min-height:29px;font-size:.8rem!important}
.rq-batch{padding:.35rem 0 .5rem;margin:0;border-top:1px solid var(--rq-line)}
.rq-batch:first-of-type{border:0}
.rq-batchname{font-size:.86rem;font-weight:650;margin:.4rem 0}
.rq-tablescroll{overflow-x:auto}
.rq-ranks{border-collapse:collapse;width:100%;font:inherit;font-size:.82rem;font-variant-numeric:tabular-nums}
.rq-ranks th,.rq-ranks td{text-align:right;white-space:nowrap;padding:.27rem .45rem;border-bottom:1px solid #eef2f5;font-weight:400}
.rq-ranks th{color:var(--rq-muted);font-weight:600}
.rq-ranks th:first-child,.rq-ranks td:first-child{text-align:left}
.rq-rankbtn{padding:.1rem .2rem;border:0;background:transparent;color:#12686e!important;font-size:inherit;text-decoration:underline;text-underline-offset:3px}
@media(max-width:650px){.rq-tools{align-items:start;gap:.6rem}.rq-metrics{grid-template-columns:repeat(2,minmax(0,1fr));row-gap:.7rem}.rq-stat:nth-child(3){border:0;padding-left:0}.rq-waterrow,.rq-waterhead{grid-template-columns:minmax(6rem,8.3rem) minmax(2.3rem,1fr) 5.5rem;gap:.35rem}.rq-waterrow{min-height:33px}.rq-waterrow,.rq-k,.rq-scale,.rq-chartaxis{font-size:.8rem!important}}
`;
    document.head.append(sheet);
  }

  function button(label, key, event) {
    const node = el("button", "btn", label);
    node.type = "button";
    node.dataset.rqControl = key;
    node.addEventListener("click", event);
    return node;
  }

  function select(label, values, selected, key, event) {
    const field = el("label", "field", label);
    const input = el("select", "select");
    input.dataset.rqControl = key;
    values.forEach((value, i) => {
      const option = el("option", "", value);
      option.value = String(i);
      option.selected = i === selected;
      input.append(option);
    });
    input.addEventListener("change", () => event(Number(input.value)));
    field.append(input);
    return field;
  }

  function metrics(values) {
    const box = el("div", "metrics");
    for (const [label, value] of values) {
      const item = el("div", "stat");
      item.append(el("span", "k", label), el("strong", "v", value));
      box.append(item);
    }
    return box;
  }

  function stepNames(steps) {
    const tokens = [];
    let output = 0;
    const labels = steps.map((step, index) => {
      let suffix = "";
      if (step.emit) {
        tokens.push(index);
        output += 1;
        suffix = " · 输出 #" + output;
      }
      return "步 " + (index + 1) + "  " + step.phase + " · " + step.count + " 个位置" + suffix;
    });
    return { labels, tokens };
  }

  function tokenChart(request, tokenSteps, selectedStep, choose, focus) {
    const results = request.received || [];
    const box = el("section", "tokenpanel");
    const title = el("div", "sectionline");
    title.append(el("strong", "subtitle", "客户端 token 到达间隔"));
    box.append(title);
    if (!results.length) return box;
    const durations = results.map((end, index) => span(index ? results[index - 1] : request.submitted, end));
    const itls = durations.slice(1).filter(Number.isFinite);
    const peak = itls.length ? Math.max(...itls) : 0;
    title.append(el("span", "k", "ITL 纵轴上限 " + ms(peak)));
    box.append(el("p", "note", "首柱标记首 token。其余各柱按相邻到达间隔线性缩放。选择一柱可查看执行步并定位接收区间。"));
    const scroller = el("div", "tokenchart");
    const bars = el("div", "bars");
    bars.style.minWidth = Math.max(200, results.length * 5) + "px";
    bars.setAttribute("role", "group");
    bars.setAttribute("aria-label", "输出 token，使用左右方向键查看，回车定位");
    const readout = el("p", "readout");
    const active = tokenSteps.indexOf(selectedStep);
    const initial = active < 0 ? 0 : active;
    const buttons = [];
    function describe(i) {
      return "#" + (i + 1) + " · ID " + (request.tokens?.[i] ?? "—") +
        " · " + (i ? "ITL " : "TTFT ") + ms(durations[i]) + " · 收到于 " + ms(results[i]);
    }
    function activate(i) {
      if (Number.isInteger(tokenSteps[i])) choose(tokenSteps[i]);
      focus(i ? results[i - 1] : request.submitted, results[i]);
    }
    results.forEach((_, i) => {
      const cell = el("button", "barbtn");
      cell.type = "button";
      cell.dataset.rqControl = "token-" + i;
      if (!i) cell.dataset.first = "true";
      cell.title = describe(i);
      cell.setAttribute("aria-label", cell.title);
      cell.setAttribute("aria-pressed", String(i === active));
      cell.tabIndex = i === initial ? 0 : -1;
      const bar = el("span", "bar");
      bar.style.height = (!i ? 8 : Math.min(100, Math.max(2, 100 * durations[i] / (peak || 1)))) + "%";
      cell.append(bar);
      cell.addEventListener("click", () => activate(i));
      cell.addEventListener("pointerenter", () => { readout.textContent = describe(i); });
      cell.addEventListener("focus", () => { readout.textContent = describe(i); });
      cell.addEventListener("keydown", e => {
        let next = i;
        if (e.key === "ArrowLeft") next = Math.max(0, i - 1);
        else if (e.key === "ArrowRight") next = Math.min(results.length - 1, i + 1);
        else if (e.key === "Home") next = 0;
        else if (e.key === "End") next = results.length - 1;
        else return;
        e.preventDefault();
        buttons[i].tabIndex = -1;
        buttons[next].tabIndex = 0;
        buttons[next].focus();
      });
      buttons.push(cell);
      bars.append(cell);
    });
    bars.addEventListener("pointerleave", () => { readout.textContent = describe(initial); });
    scroller.append(bars);
    const axis = el("div", "chartaxis");
    axis.append(el("span", "", "输出 #1"), el("span", "", "#" + results.length));
    readout.textContent = describe(initial);
    box.append(scroller, axis, readout);
    return box;
  }

  function add(rows, label, start, end, kind, detail) {
    // Device clocks are correlated to the host. A negative cross-clock difference
    // cannot define a positive wait or a direction of causality.
    if (Number.isFinite(start) && Number.isFinite(end) && end >= start) {
      rows.push({ label, start, end, kind, detail });
    }
  }

  function sessionRows(request, steps, actions, split) {
    const rows = [];
    const s = request.session || {};
    if (split) {
      add(rows, "提交至端收到", request.submitted, s.edge_received, "network");
      add(rows, "端侧 KV 准入等待", s.edge_received, s.edge_kv_admitted, "queue",
          "从端收到请求至该会话获得本地 KV 页额度");
      add(rows, "端准入至云收到 open", s.edge_kv_admitted, s.cloud_open, "network");
      add(rows, "云侧会话准入等待", s.cloud_open, s.cloud_admitted, "queue");
      add(rows, "云准入至端收到确认", s.cloud_admitted, s.edge_session_accepted, "network");
      add(rows, "会话确认至首块排队", s.edge_session_accepted, steps[0]?.prefix_queue, "host");
    } else {
      const firstAction = actions[steps[0]?.actions?.[0]];
      add(rows, "提交至首批前向启动", request.submitted, firstAction?.start, "network",
          "整体跨度包含 HTTP 上行、接纳、原生调度及设备提交");
    }
    return rows;
  }

  function workRows(request, steps, index, tokenIndex, actions, split) {
    const step = steps[index];
    const intervals = [];
    const records = (step.actions || []).map(i => actions[i]).filter(Boolean);
    const first = records[0], last = records[records.length - 1];
    if (split) {
      add(intervals, "端前缀排队", step.prefix_queue, step.prefix_start, "queue");
      add(intervals, "端前缀执行", step.prefix_start, step.prefix_end, "edge", "端设备线程 RPC 的主机经过时间");
      add(intervals, "前缀结束至上传", step.prefix_end, step.upload, "host");
      add(intervals, "上传至云控制器收包", step.upload, step.ingress, "network", "含传输、协议处理和云进程收包等待");
      add(intervals, "云收包至激活就绪", step.ingress, step.activation, "host");
      if (Number.isFinite(step.ready) && step.ready > step.activation) {
        add(intervals, "激活至依赖均就绪", step.activation, step.ready, "queue");
      }
      add(intervals, "依赖就绪至入队", step.ready, step.enqueued, "host");
      add(intervals, "云入口排队", step.enqueued, step.pick, "queue", "工作单元入队至首次冻结入选");
      add(intervals, "入选至首段启动", step.pick, first?.start, "host");
    } else if (first) {
      const prev = steps[index - 1];
      const prevActions = (prev?.actions || []).map(id => actions[id]).filter(Boolean);
      const anchor = index ? Math.max(...prevActions.map(a => a.end)) : request.submitted;
      add(intervals, index ? "距本请求上批结束" : "提交至首批前向", anchor, first.start, "queue",
          "按两个观测端点计算的经过时间，可包含其他请求的设备工作");
    }
    records.forEach((a, i) => {
      if (i) {
        const previous = records[i - 1];
        add(intervals, previous.stage + " 至 " + a.stage, previous.end, a.start, "host",
            "同一请求两个动作之间的经过时间");
      }
      const label = a.stage === "forward" ? "原生整批前向" : a.stage === "sample" ? "原生整批采样区间" : a.stage + " 云侧执行";
      const context = "周期 " + a.cycle + " · " + (a.members?.length ?? "—") + " 条请求 · " +
        (a.tokens ?? "—") + " 个输入位置 · 批阶段 " + a.phase;
      add(intervals, label, a.start, a.end, split ? "cloud" : "native", context);
    });
    if (split) {
      add(intervals, "B 结束至云发回", last?.end, step.egress, "host");
      add(intervals, "云发回至端侧接收", step.egress, step.tail_queue, "network");
      add(intervals, "端末层排队", step.tail_queue, step.tail_start, "queue");
      add(intervals, "端末层执行", step.tail_start, step.tail_end, "edge", "端设备线程 RPC 的主机经过时间");
      add(intervals, "末层返回至本步完成", step.tail_end, step.done, "host");
      if (step.emit) {
        const sent = request.token_sent?.[tokenIndex];
        if (Number.isFinite(sent)) {
          add(intervals, "步完成至发出 token", step.done, sent, "output");
          add(intervals, "发出至客户端收到", sent, step.token_time, "output");
        } else {
          add(intervals, "步完成至客户端收到", step.done, step.token_time, "output");
        }
      }
    } else if (step.emit) {
      add(intervals, "批结束至客户端收到", last?.end, step.token_time, "output",
          "含结果处理、流式下发与客户端读取");
    }
    return intervals;
  }

  function waterfall(rows, focus) {
    if (!rows.length) return el("p", "note", "当前记录缺少可配对的起止时刻。");
    const left = Math.min(...rows.map(r => r.start));
    const right = Math.max(...rows.map(r => r.end));
    const width = Math.max(right - left, .000001);
    const chart = el("div", "water");
    const header = el("div", "waterhead");
    const axis = el("span", "scale");
    axis.append(el("span", "", ms(left)), el("span", "", ms(right)));
    header.append(el("span", "", "观测区间"), axis, el("span", "number", "经过时间"));
    chart.append(header);
    rows.forEach(r => {
      const row = el("button", "waterrow");
      row.type = "button";
      row.title = r.label + " · " + ms(r.start) + " 至 " + ms(r.end) + (r.detail ? " · " + r.detail : "");
      row.setAttribute("aria-label", row.title + "，定位该时段");
      const label = el("span", "waterlabel", r.label);
      const track = el("span", "track");
      const segment = el("span", "segment");
      segment.style.left = "min(calc(100% - 2px), " + (100 * (r.start - left) / width) + "%)";
      segment.style.width = (100 * (r.end - r.start) / width) + "%";
      segment.style.background = colors[r.kind];
      track.append(segment);
      row.append(label, track, el("span", "number", ms(r.end - r.start)));
      row.addEventListener("click", () => focus(r.start, r.end));
      chart.append(row);
    });
    return chart;
  }

  function batchDetails(data, step, requestIndex, stepIndex, focus) {
    const drawer = el("details", "drawer");
    drawer.append(el("summary", "", "查看本步参与的设备批次与各 rank"));
    const cols = Object.fromEntries((data.rank_columns || []).map((key, i) => [key, i]));
    for (const id of step.actions || []) {
      const a = data.actions[id];
      if (!a) continue;
      const batch = el("div", "batch");
      const member = (a.members || []).findIndex(([r, s]) => r === requestIndex && s === stepIndex);
      const joined = member < 0 || !Number.isInteger(a.inherited) ? "" :
        member < a.inherited ? " · 本请求从上游继承" : " · 本请求在此段补入";
      batch.append(el("p", "batchname", a.stage + " · 批 " + a.cycle + " · " +
        (a.members?.length ?? "—") + " 条请求 · " + a.tokens + " 个输入位置" + joined));
      if (a.ranks?.length) {
        const scroll = el("div", "tablescroll");
        const table = el("table", "ranks");
        table.setAttribute("aria-label", a.stage + " 各 rank 的时间与校准精度");
        const head = el("thead"), body = el("tbody"), labels = el("tr");
        const hasLayout = a.ranks.some(row => Number.isFinite(row[cols.layout_ms]));
        const headers = ["Rank", "开始（ms）", "结束（ms）", "区间时长", "校时半宽（µs）"];
        if (hasLayout) headers.push("激活布局");
        headers.forEach(label => {
          const cell = el("th", "", label);
          cell.scope = "col";
          labels.append(cell);
        });
        head.append(labels);
        a.ranks.forEach((r, index) => {
          const start = r[cols.start], end = r[cols.end];
          const tr = el("tr"), cell = el("td");
          const locate = el("button", "rankbtn", String(index));
          locate.type = "button";
          locate.title = "定位 " + a.stage + " 的 rank " + index;
          locate.disabled = !Number.isFinite(start) || !Number.isFinite(end);
          locate.addEventListener("click", () => focus(start, end));
          cell.append(locate);
          const fmt = v => Number.isFinite(v) ? number.format(v) : "—";
          tr.append(cell, el("td", "", fmt(start)), el("td", "", fmt(end)), el("td", "", ms(span(start, end))),
                    el("td", "", fmt(r[cols.clock_error_us])));
          if (hasLayout) tr.append(el("td", "", ms(r[cols.layout_ms])));
          body.append(tr);
        });
        table.append(head, body);
        scroll.append(table);
        batch.append(scroll);
      }
      drawer.append(batch);
    }
    return drawer;
  }

  function render({ container, data, requestIndex = 0, stepIndex = 0, onPick, onFocus }) {
    if (!container) return;
    style();
    const restore = container.contains(document.activeElement) ? document.activeElement.dataset.rqControl : null;
    const requests = data?.requests || [];
    const root = el("div", "root");
    if (!requests.length) {
      container.replaceChildren(el("p", "note", "当前回放没有请求记录。"));
      return;
    }
    const clamp = (value, length) => Math.max(0, Math.min(length - 1, Math.trunc(Number(value) || 0)));
    const ri = clamp(requestIndex, requests.length);
    const request = requests[ri];
    const steps = (request.steps || []).map(row => Array.isArray(row) ?
      Object.fromEntries(data.step_columns.map((field, i) => [field, row[i]])) : row);
    const si = clamp(stepIndex, steps.length);
    const split = data.backend === "fixed-ab";
    const actions = data.actions || [];
    const { labels, tokens } = stepNames(steps);
    const pick = (r, s) => {
      if (onPick) onPick(r, s);
      else render({ container, data, requestIndex: r, stepIndex: s, onFocus });
    };
    const focus = (start, end) => {
      if (onFocus && Number.isFinite(start) && Number.isFinite(end)) onFocus(start, end);
    };
    const received = request.received || [];
    const itls = received.slice(1).map((t, i) => t - received[i]).sort((a, b) => a - b);
    const last = received[received.length - 1];
    const controls = el("div", "tools");
    const previous = button("上一步", "previous", () => pick(ri, si - 1));
    const next = button("下一步", "next", () => pick(ri, si + 1));
    previous.disabled = si === 0;
    next.disabled = si + 1 >= steps.length;
    const nav = el("div", "nav");
    nav.append(previous, next, button("定位整条请求", "all", () => focus(request.submitted, last)));
    controls.append(select("请求", requests.map(r => String(r.id) + " · 入口 " + r.cut), ri, "request", r => pick(r, 0)),
                    select("执行步", labels, si, "step", s => pick(ri, s)), nav);
    root.append(controls, metrics([
      ["输入 / 输出 token", request.prompt + " / " + received.length],
      ["首 token 延迟 TTFT", ms(span(request.submitted, received[0]))],
      ["本请求 ITL P95", ms(itls[Math.ceil(itls.length * .95) - 1])],
      ["请求总时延", ms(span(request.submitted, last))]
    ]));
    const session = el("details", "drawer");
    session.open = si === 0;
    session.append(el("summary", "", split ? "会话准入与首块启动" : "原生首批启动"),
                   waterfall(sessionRows(request, steps, actions, split), focus));
    root.append(session, tokenChart(request, tokens, si, s => pick(ri, s), focus));
    if (steps.length) {
      const step = steps[si];
      const rows = workRows(request, steps, si, tokens.indexOf(si), actions, split);
      const heading = el("div", "sectionline");
      heading.append(el("strong", "subtitle", "步 " + (si + 1) + " · " + step.phase + " 瀑布"));
      if (rows.length) {
        const lo = Math.min(...rows.map(r => r.start)), hi = Math.max(...rows.map(r => r.end));
        heading.append(button("定位本步", "focusstep", () => focus(lo, hi)));
      }
      const token = tokens.indexOf(si);
      const endsAt = Number(step.pos) + Number(step.count) - 1;
      const annotation = "输入位置 " + step.pos + "–" + endsAt + "（从 0 计） · " +
        (step.emit ? "产生输出 #" + (token + 1) + "，ID " + (request.tokens?.[token] ?? "—") : "更新上下文，未产生输出");
      root.append(heading, el("p", "stepmeta", annotation), waterfall(rows, focus));
      if (split) {
        const stamps = [["云 KV 就绪", step.kv], ["激活就绪", step.activation], ["选中", step.pick]]
          .filter(pair => Number.isFinite(pair[1])).map(([label, time]) => label + " " + ms(time));
        if (stamps.length) root.append(el("p", "note", stamps.join(" · ")));
      }
      root.append(batchDetails(data, step, ri, si, focus),
                  el("p", "note", split
                    ? "端前缀与末层使用端侧工作线程的主机时钟。云层段使用各 rank 的设备事件包络。点击一行可定位对应区间。"
                    : "原生 forward 与 sample 按包含本请求的整批设备事件计时。HTTP 收包、队列与结果下发包含在相邻端点的跨度内。"));
    }
    container.replaceChildren(root);
    if (restore) root.querySelector('[data-rq-control="' + restore + '"]')?.focus({ preventScroll: true });
  }

  window.RequestView = { render };
})();
