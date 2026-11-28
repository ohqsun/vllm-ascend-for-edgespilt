"use strict";
const table = (head, body) =>
  '<div class="scroll"><table><thead><tr>' +
  head.map((v) => "<th>" + v + "</th>").join("") +
  "</tr></thead><tbody>" +
  body.map((row) => "<tr>" + row.map((v) => "<td>" + v + "</td>").join("") + "</tr>").join("") +
  "</tbody></table></div>";
const nano = (origin, ms) => String(BigInt(origin) + BigInt(Math.round(ms * 1e6)));
const num = (n, digits = 3) => (n == null ? "—" : fmt(n, digits));
const actionTitle = (a) => "周期 " + a.cycle + " · " + a.stage + " · " + a.phase;
const actionBtn = (idx, a) => '<button data-action="' + idx + '">' + actionTitle(a) + "</button>";
function members(d, pairs) {
  return pairs.length
    ? pairs
        .map(
          ([ri, step]) =>
            '<button data-member="' +
            ri +
            "," +
            step +
            '">' +
            esc(d.requests[ri].id) +
            " · 切 " +
            d.requests[ri].cut +
            " · 步 " +
            (step + 1) +
            "</button>",
        )
        .join("")
    : "无";
}
function actionDetail(d, idx) {
  const a = d.actions[idx],
    split = d.backend === "fixed-ab";
  let html =
    "<b>" +
    actionTitle(a) +
    "</b>　" +
    a.members.length +
    " 个成员 · " +
    a.tokens +
    " token · 云段 " +
    dur(a.end - a.start);
  html +=
    "<p>" +
    (split
      ? "cloud.jsonl · plan 行 " + a.planLine + " / completed 行 " + a.line
      : "rank-0…3.jsonl · 对应 forward / sample 的同一批次") +
    "</p>";
  if (split) {
    html += table(
      ["rank", "行映射 µs", "元数据提交 µs", "准备流 µs", "提前提交 µs", "提前备好行", "激活拼接 µs"],
      a.meta.map((v, i) => [
        "TP" + i,
        num(v[0] == null ? null : v[0] / 1000),
        num(v[1] == null ? null : v[1] / 1000),
        num(v[2] == null ? null : v[2] * 1000),
        num(v[3] == null ? null : v[3] / 1000),
        v[4] ?? "—",
        num(a.ranks[i][3] * 1000),
      ]),
    );
    html += "<p>各 rank 单独计时。表内记录用时；切换「云 NPU / 准备」可查看带起止时间的轨道。</p>";
    const q = d.queue.findLast((v) => v[0] <= a.freeze)?.slice(1) || d.cuts.map(() => 0);
    html +=
      "<p>冻结时登记队长　" +
      d.cuts.map((v, i) => "切 " + v + "：" + q[i]).join("　") +
      "</p><details><summary>继承 " +
      a.inherited +
      " 人 · 本入口补入 " +
      (a.members.length - a.inherited) +
      " 人</summary><div>继承　" +
      members(d, a.members.slice(0, a.inherited)) +
      "</div><div>补入　" +
      members(d, a.members.slice(a.inherited)) +
      "</div></details>";
  } else
    html +=
      "<details><summary>查看 " +
      a.members.length +
      " 个批成员</summary>" +
      members(d, a.members) +
      "</details>";
  return html;
}
function intersection(events, lo, hi) {
  let cursor = lo,
    total = 0;
  for (const [s, e] of events) {
    if (s >= hi) break;
    const l = Math.max(s, cursor),
      r = Math.min(e, hi);
    if (r > l) {
      total += r - l;
      cursor = r;
    }
  }
  return total;
}
function gapDetail(d, g) {
  const next = d.actions[g.right],
    prev = d.actions[g.left];
  let h =
    "<b>" +
    (prev.cycle === next.cycle ? "链内" : "跨周期") +
    "空档</b>　" +
    actionBtn(g.left, prev) +
    " → " +
    actionBtn(g.right, next);
  const parts = [
    ["队列中至少有一个就绪请求", g.ready_ms],
    ["控制器选批与计划", g.plan_ms],
    ["分发提交至下一段起算", g.rpc_to_start_ms],
    ["云收包至请求入队", g.ingress_to_enqueue_ms],
    ["端侧工作 RPC", g.edge_worker_ms],
  ];
  for (const [k, t] of [
    ["receive", "控制器收包处理"],
    ["retire", "回收与进度检查"],
    ["admit", "过期与接纳检查"],
    ["readyCheck", "就绪与边界复查"],
    ["progress", "合并进度 RPC"],
    ["rpc", "上传 RPC"],
    ["net_socket", "读取 socket"],
    ["net_unpack", "CPU 解包"],
    ["net_validate", "校验与 KV 登记"],
  ])
    if (d.extra?.[k]) parts.push([t, intersection(d.extra[k], g.start, g.end)]);
  const available = parts.filter(([, v]) => v != null);
  return (
    h +
    (available.length
      ? table(
          ["空档内同时观测到的活动", "交集 ms", "占此空档"],
          available.map(([t, v]) => [t, num(v, 4), num((100 * v) / (g.end - g.start), 1) + "%"]),
        ) + "<p>每项在空档内裁剪并取并集。多项可以覆盖同一时段。</p>"
      : "<p>原生记录提供设备事件，这个窗口缺少主机活动打点。</p>")
  );
}
function pickEvent(side, lane, at, focus = false) {
  const d = data[side],
    s = tracks[side]?.[lane],
    e = s?.events[at];
  if (!e) return;
  $("side").value = side;
  fill(
    $("track"),
    tracks[side].map((v, i) => [String(i), v.title + " · " + v.events.length]),
    String(lane),
  );
  $("eventno").value = at + 1;
  $("eventno").max = s.events.length;
  chosen = { canvas: $(side ? "right" : "left"), lane, at };
  const prefix =
    "<strong>" +
    esc(s.title) +
    "</strong>　" +
    num(e[0], 6) +
    " → " +
    num(e[1], 6) +
    " ms　·　" +
    dur(e[1] - e[0]) +
    "<p>" +
    esc(s.source) +
    "　·　单调时钟 " +
    nano(d.origin_ns, e[0]) +
    " → " +
    nano(d.origin_ns, e[1]) +
    " ns</p>";
  let h = "";
  if (s.kind === "act") h = actionDetail(d, e[2]);
  if (s.kind === "gap") h = gapDetail(d, d.gaps[e[2]]);
  if (s.kind === "intersection") {
    h =
      "上传记录 cloud.jsonl 行 " +
      e[3] +
      " · " +
      actionBtn(e[2], d.actions[e[2]]) +
      "<p>这里测量两个流事件包络的交集。底层 DMA 与模型算子的并行在 TP0 硬件放大镜单独计量。</p><div>上传成员　" +
      members(d, d.refs[e[4]]) +
      "</div>";
  }
  if (s.kind === "raw") {
    h = "原始日志行 " + e[2];
    if (e[3] != null)
      h += s.key.startsWith("ahead")
        ? "　" + actionBtn(e[3], d.actions[e[3]])
        : "<div>关联成员　" + members(d, d.refs[e[3]]) + "</div>";
  }
  if (["req", "tokens"].includes(s.kind)) {
    const n = s.kind === "tokens" ? e[3] + 1 : s.title === "末 token" ? d.requests[e[2]].received.length : 1;
    h =
      '<button data-output="' +
      e[2] +
      "," +
      n +
      '">查看 ' +
      esc(d.requests[e[2]].id) +
      " · 输出 " +
      n +
      "</button>";
  }
  if (s.kind === "link") {
    const [conn, dir, bytes] = d.link_chunks[e[2]];
    h = "中继连接 " + conn + " · " + esc(dir) + " · " + fmt(bytes, 0) + " 字节";
  }
  if (s.kind === "curve") h = "此时间段的数量　<b>" + e[3] + "</b>";
  $("detail").innerHTML = prefix + h;
  if (focus) center(e[0], e[1], 0.5);
  else draw();
}
function showAction(side, idx) {
  active = "device";
  $("side").value = side;
  setTracks();
  const lane = tracks[side].findIndex((s) => s.title === "云模型层段");
  const at = tracks[side][lane].events.findIndex((e) => e[2] === idx);
  pickEvent(side, lane, at, true);
}
function initReq() {
  const side = +$("reqside").value,
    d = data[side];
  fill(
    $("req"),
    d.requests.map((r, i) => [String(i), r.id + " · 切 " + r.cut]),
    "0",
  );
  $("token").value = 1;
  showPath();
}
function openOutput(side, ri, n) {
  $("reqside").value = side;
  initReq();
  $("req").value = ri;
  $("token").value = n;
  showPath();
  $("request").scrollIntoView({ block: "start" });
}
function openMember(side, ri, step) {
  const r = data[side].requests[ri],
    emit = data[side].step_columns.indexOf("emit");
  const n = 1 + r.steps.slice(0, step).filter((s) => s[emit]).length;
  openOutput(side, ri, Math.min(n, r.received.length));
}
function showPath() {
  if (!data.length) return;
  const side = +$("reqside").value,
    d = data[side],
    r = d.requests[+$("req").value];
  const n = Math.max(1, Math.min(r.received.length, Math.round(+$("token").value || 1)));
  $("token").value = n;
  $("token").max = r.received.length;
  const col = (name) => d.step_columns.indexOf(name),
    emits = r.steps.flatMap((s, i) => (s[col("emit")] ? [i] : []));
  const first = n === 1 ? 0 : emits[n - 2] + 1,
    last = emits[n - 1],
    left = n === 1 ? r.submitted : r.received[n - 2],
    right = r.received[n - 1];
  pathFocus = [left, right];
  let h =
    '<div class="pathgrid"><span>' +
    esc(r.id) +
    " · 切 " +
    r.cut +
    "</span><span>输出 " +
    n +
    " / " +
    r.received.length +
    "</span><span>" +
    (n === 1 ? "TTFT" : "ITL") +
    "　<b>" +
    dur(right - left) +
    "</b></span><span>客户端 " +
    num(left) +
    " → " +
    num(right) +
    " ms</span></div>";
  const windows = [
    ["端侧前缀排队", "prefix_queue", "prefix_start"],
    ["端侧前缀", "prefix_start", "prefix_end"],
    ["前缀结束至端发出", "prefix_end", "upload"],
    ["端发出至云收到", "upload", "ingress"],
    ["云收到至激活就绪", "ingress", "activation"],
    ["激活与 KV 均就绪至登记", "ready", "enqueued"],
    ["入口登记排队", "enqueued", "pick"],
    ["首次选入至云发回", "pick", "egress"],
    ["云发回至末层入队", "egress", "tail_queue"],
    ["端侧末层排队", "tail_queue", "tail_start"],
    ["端侧末层", "tail_start", "tail_end"],
    ["末层结束至端完成", "tail_end", "done"],
    ["端完成至客户端收到", "done", "token_time"],
  ];
  if (n === 1 && d.backend === "fixed-ab") {
    const marks = [
      ["客户端提交", r.submitted],
      ["端收到建会话", r.session.edge_received],
      ["端 KV 接纳", r.session.edge_kv_admitted],
      ["云打开会话", r.session.cloud_open],
      ["云 KV 接纳", r.session.cloud_admitted],
      ["端确认会话", r.session.edge_session_accepted],
    ];
    h +=
      "<details><summary>首 token 之前的会话建立与端云 KV 接纳</summary>" +
      table(
        ["事件", "相对零点 ms"],
        marks.map(([t, v]) => [t, num(v, 6)]),
      ) +
      "</details>";
  }
  for (let i = first; i <= last; i++) {
    const s = r.steps[i],
      get = (k) => s[col(k)];
    h +=
      "<p>步骤 " +
      (i + 1) +
      " · " +
      esc(get("phase")) +
      " · 起始位置 " +
      get("pos") +
      " · " +
      get("count") +
      " token　" +
      get("actions")
        .map((j) => actionBtn(j, d.actions[j]))
        .join(" ") +
      "</p>";
    if (d.backend === "fixed-ab") {
      h +=
        "<details><summary>该步骤的 13 段路径与 KV 就绪时刻</summary><p>激活就绪 " +
        num(get("activation"), 6) +
        " ms　KV 就绪 " +
        num(get("kv"), 6) +
        " ms　依赖齐备 " +
        num(get("ready"), 6) +
        " ms</p>" +
        table(
          ["路径", "开始 ms", "结束 ms", "耗时 ms"],
          windows.map(([t, a, b]) => [
            t,
            num(get(a), 6),
            num(get(b), 6),
            num(get(a) == null || get(b) == null ? null : get(b) - get(a), 6),
          ]),
        ) +
        "</details>";
    } else h += "<p>原生路径可按上方按钮查看 forward、sample 及各 TP rank。</p>";
  }
  $("path").innerHTML = h;
}
function entryMetrics(d) {
  const pick = d.step_columns.indexOf("pick"),
    enq = d.step_columns.indexOf("enqueued"),
    ready = d.step_columns.indexOf("ready");
  const p95 = (a) => (a.length ? a.sort((a, b) => a - b)[Math.ceil(0.95 * a.length) - 1] : null);
  return d.cuts.map((c) => {
    const rr = d.requests.filter((r) => r.cut === c);
    const wait = (k) =>
      p95(
        rr.flatMap((r) => r.steps.flatMap((s) => (s[pick] != null && s[k] != null ? [s[pick] - s[k]] : []))),
      );
    return [
      p95(rr.map((r) => r.received[0] - r.submitted)),
      p95(rr.flatMap((r) => r.received.slice(1).map((v, i) => v - r.received[i]))),
      wait(ready),
      wait(enq),
    ];
  });
}
function entryTable() {
  const [a, b] = data.map(entryMetrics);
  $("entry").innerHTML = table(
    ["入口", "首 token P95 ms", "相邻 token P95 ms", "依赖齐备至选入 P95 ms", "登记至选入 P95 ms"],
    a.map((v, i) => ["切 " + data[0].cuts[i], ...v.map((n, j) => num(n, 2) + " / " + num(b[i][j], 2))]),
  );
}
