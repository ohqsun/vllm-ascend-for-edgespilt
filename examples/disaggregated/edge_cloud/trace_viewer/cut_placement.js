// SPDX-License-Identifier: Apache-2.0
"use strict";
(() => {
  const study = JSON.parse(document.getElementById("placement-data").textContent);
  const {cases, rows, names} = study;
  const measured = ["hetero", "single", "routed"];
  const by = id => document.getElementById(id);
  const fmt = (n, digits = 2) => n.toLocaleString("zh-CN", {minimumFractionDigits: digits, maximumFractionDigits: digits});
  const node = (type, text) => {
    const element = document.createElement(type);
    if (text !== undefined) element.textContent = text;
    return element;
  };
  function table(id, headers, records) {
    const t = node("table"), head = t.createTHead().insertRow(), body = t.createTBody();
    for (const header of headers) {
      const th = node("th", header); th.scope = "col"; head.append(th);
    }
    for (const values of records) {
      const tr = body.insertRow();
      for (const value of values) {
        const cell = tr.insertCell();
        if (value instanceof Node) cell.append(value); else cell.textContent = value;
      }
    }
    by(id).append(t);
  }
  const delta = (cases.single.cloud_s - cases.hetero.cloud_s) / cases.single.cloud_s * 100;
  by("delta").textContent = fmt(Math.abs(delta), 1);
  by("hero-context").append(node("b", delta >= 0 ? "异构切分节省云时间" : "异构切分增加云时间"), node("span", "相对全切 2 单后缀"));
  const largest = Math.max(...measured.map(c => cases[c].cloud_s));
  for (const c of measured) {
    const row = node("div"), label = node("p"), bar = node("i");
    label.append(node("span", names[c]), node("strong", fmt(cases[c].cloud_s) + " s"));
    bar.style.width = (100 * cases[c].cloud_s / largest) + "%";
    row.append(label, bar); by("chart").append(row);
  }
  by("qualified").textContent = "三组共同达标的 " + study.included.length + " 个配对轮次。每轮 64 条请求、8,128 个相邻 token 间隔。";
  const runs = rows.filter(r => measured.includes(r.condition));
  const outside = runs.filter(r => !r.eligible);
  const excluded = [...new Set(runs.filter(r => !r.selected).map(r => r.round))];
  by("qual-detail").textContent = "实际提交减去计划到达的 P95 须 ≤10 ms，最大值须 ≤50 ms。三种配置按槽位共同入选。" +
    Object.entries(study.orderByBlock).map(([block, keys]) => block.toUpperCase() + " 组启动顺序为 " +
      keys.map(c => names[c]).join(" → ") + "。").join(" ") +
    (excluded.length ? "排除槽位 " + excluded.join("、") + "，该槽位的每组回放仍可查看。" : "全部槽位均通过。") +
    outside.map(r => " " + names[r.condition] + " " + r.label + " 的到达偏差 P95 为 " + fmt(r.arrival_p95_ms) +
      " ms，最大为 " + fmt(r.arrival_max_ms) + " ms。").join("");
  by("manifest").textContent = "去除切分字段后的有序请求清单 SHA-256　" + study.fingerprint;
  by("manifest").style.overflowWrap = "anywhere";
  table("perf", ["方案", "云组累计 s", "内部空档 s", "TTFT P50 / P95 ms", "ITL P50 / P95 ms", "E2E P95 s", "整轮 s", "输出 tok/s"],
    measured.map(c => { const v = cases[c]; return [names[c], fmt(v.cloud_s), fmt(v.internal_gap_s),
      fmt(v.ttft_p50_ms, 1) + " / " + fmt(v.ttft_p95_ms, 1), fmt(v.itl_p50_ms, 1) + " / " + fmt(v.itl_p95_ms, 1),
      fmt(v.e2e_p95_ms / 1000), fmt(v.wall_s), fmt(v.output_tps, 1)]; }));
  const paired = study.included.map(slot => {
    const cloud = c => rows.find(r => r.condition === c && r.round === slot).cloud_s;
    return (1 - cloud("hetero") / cloud("single")) * 100;
  });
  by("match-range").textContent = "逐轮配对计算，异构相对全切 2 单后缀的云时间降幅范围为 " +
    fmt(Math.min(...paired), 1) + "% 至 " + fmt(Math.max(...paired), 1) + "%。";
  table("work", ["方案", "云 token × 层/轮", "云动作/轮", "端前缀 RPC s/轮", "端末层 RPC s/轮"],
    measured.map(c => {const v = cases[c]; return [names[c],fmt(v.cloud_layer_positions,0),fmt(v.actions,1),
      fmt(v.edge_rpc.edge_prefix.s),fmt(v.edge_rpc.edge_tail.s)];}));
  table("stages-table", ["方案", "云段", "执行层", "调用/轮", "纯 decode 成员/批", "继承并补入的批/轮", "云组秒/轮"],
    measured.flatMap(c => Object.entries(cases[c].by_stage).map(([stage, s]) =>
      [names[c], stage, s.layers.join("–"), fmt(s.calls, 1), fmt(s.decode_seq_per_call, 1), fmt(s.join_calls, 1), fmt(s.cloud_s)])));
  table("edges", ["逻辑端", "方案", "端侧前缀层", "TTFT P95 ms", "ITL P95 ms", "prefill 入口排队 P95 ms", "decode 入口排队 P95 ms"],
    [1,2,3,4].flatMap(i => measured.map(c => { const v = cases[c].by_edge["edge" + i];
      return ["端 " + i, names[c], c === "hetero" ? 2*i : 2, ...["ttft_p95_ms","itl_p95_ms","prefill_queue_p95_ms","decode_queue_p95_ms"].map(k => fmt(v[k], 1))]; })));
  const partNames = {
    client_to_edge: "客户端提交至端接收", edge_kv_wait: "端侧等待 KV", open_uplink: "会话打开至云接收",
    cloud_kv_wait: "云侧等待 KV", accept_downlink: "云准入至端确认", handoffs: "端侧步骤交接（合计）",
    edge_dispatch_wait: "端侧前缀与末层排队（合计）", edge_rpc: "端卡前缀与末层 RPC（合计）",
    upload_to_ingress: "激活上传至云接收", cloud_input_ready: "云输入准备至可入队",
    entry_fcfs: "云入口 FCFS 排队", picked_to_egress: "云首次选中至发送结果",
    egress_to_tail: "云发结果至端末层入队", first_token_delivery: "端侧完成至客户端收到首 token"
  };
  function openTrace(index, requestId, _step, _scroll, data) {
    const row = rows[index], q = data.requests.find(r => r.id === (requestId ?? data.p95_request));
    const wrapper = by("request"), body = by("request-body"), native = row.condition === "native";
    const ttft = q.received[0]-q.submitted;
    body.replaceChildren(node("h3", names[row.condition]+" · "+row.label+" · "+q.id+" · "+q.edge),
      node("p", (native ? "原生完整模型" : "端切 "+q.cut+" 层")+"。提交 "+fmt(q.submitted,3)+" ms，首 token 到达 "+fmt(q.received[0],3)+
        " ms，末 token 到达 "+fmt(q.received.at(-1),3)+" ms。TTFT "+fmt(ttft,3)+" ms。"));
    if (data.first_paths[q.id]) {
      const list = node("dl");
      for (const [key, value] of Object.entries(data.first_paths[q.id])) list.append(node("dt",partNames[key] ?? key),node("dd",fmt(value,3)+" ms"));
      body.append(list);
    } else body.append(node("p","历史原生记录了客户端与云 NPU 动作，未采集分段请求的端云交接时间。"));
    wrapper.hidden = false; wrapper.scrollIntoView({block:"start"});
  }
  function useRow(c, slot) {
    const available = rows.filter(r => r.condition === c);
    const r = available.find(r => r.round === slot) ?? (c === "native" ? available[(slot-1) % available.length] : null);
    if (!r) throw new Error("缺少该槽位的实测回放");
    return rows.indexOf(r);
  }
  function download(name, text, type) {
    const url = URL.createObjectURL(new Blob([text], {type})), link = node("a");
    link.href=url; link.download=name; link.click(); setTimeout(() => URL.revokeObjectURL(url), 30000);
  }
  const viewer = window.PrefillResources({study, names, useRow, held: r => !r.selected && r.condition !== "native", openTrace, download});
  table("all-rounds", ["方案 / 实测轮", "用途", "到达偏差 P95 / 最大 ms", "云执行 s", "TTFT P95 ms", "ITL P95 ms", "整轮 s", "同原生完整序列", "回放"],
    rows.map((r, i) => {
      const go = node("button","打开泳道"); go.onclick = () => viewer.open(i);
      const status = r.condition === "native" ? "历史参照" : r.selected ? "入选" : r.eligible ? "同槽位另组超限" : "到达超限";
      return [names[r.condition]+" · "+r.label,status,fmt(r.arrival_p95_ms)+" / "+fmt(r.arrival_max_ms),
          fmt(r.cloud_s),fmt(r.ttft_p95_ms,1),fmt(r.itl_p95_ms,1),fmt(r.wall_s),r.accuracy+"/64",go];
    }));
})();
