(() => {
  "use strict";
  const $ = (id) => document.getElementById(id);
  const study = JSON.parse($("study").textContent);
  const { cases, rows, proof, order } = study;
  const names = {
    baseline: "原配置 · 24",
    compact48: "原容量 · 48",
    wide24: "扩容 · 24",
    half64: "扩容 · 64",
    full128: "扩容 · 128",
    restore: "恢复原配置 · 24",
    "native-192": "原生 192 / 48",
    "native-compact": "原生 192 / 48 复测",
    native1024: "原生 1,024 / 48",
    native64: "原生 1,024 / 64",
  };
  const groups = [
    ["云入口排队", "#087866", ["entry_fcfs"]],
    ["端侧调度等待", "#ae682a", ["edge_dispatch_wait"]],
    ["云选中至发送", "#47769c", ["picked_to_egress"]],
    ["上传与返回", "#8066a3", ["upload_to_ingress", "egress_to_tail"]],
    [
      "会话建立与准入",
      "#78989a",
      ["client_to_edge", "edge_kv_wait", "open_uplink", "cloud_kv_wait", "accept_downlink"],
    ],
    ["端侧执行与其他交接", "#b1bfc4", ["handoffs", "edge_rpc", "cloud_input_ready", "first_token_delivery"]],
  ];
  const groupOf = new Map(groups.flatMap((g, i) => g[2].map((key) => [key, i])));
  const blocks = [
    ["handoffs", "交接至前缀入队"],
    ["edge_dispatch_wait", "端侧前缀排队"],
    ["edge_rpc", "端侧前缀执行"],
    ["handoffs", "前缀完成至发起上传"],
    ["upload_to_ingress", "上传至云接收"],
    ["cloud_input_ready", "云接收至入口入队"],
    ["entry_fcfs", "云入口 FCFS 排队"],
    ["picked_to_egress", "云选中至结果发出"],
    ["egress_to_tail", "云返回至末层入队"],
    ["edge_dispatch_wait", "端侧末层排队"],
    ["edge_rpc", "端侧末层执行"],
    ["handoffs", "末层返回至该块完成"],
  ];
  const sessions = [
    ["client_to_edge", "客户端提交至端接收"],
    ["edge_kv_wait", "端侧 KV 准入"],
    ["open_uplink", "发起会话至云接收"],
    ["cloud_kv_wait", "云侧 KV 准入"],
    ["accept_downlink", "云准入确认返回端"],
  ];
  const metrics = {
    ttft_p95_s: ["TTFT P95", "秒", 3],
    itl_p95_ms: ["ITL P95", "毫秒", 1],
    cloud_s: ["累计云时间", "秒", 2],
    output_tps: ["输出吞吐", "token/s", 1],
  };
  const stageColor = ["#6c9795", "#407f80", "#306574", "#29495f", "#725596", "#ad7598"];
  function el(tag, text, cls) {
    const n = document.createElement(tag);
    if (text !== undefined) n.textContent = text;
    if (cls) n.className = cls;
    return n;
  }
  function btn(text, click, cls) {
    const b = el("button", text, cls);
    b.type = "button";
    b.onclick = click;
    return b;
  }
  function dot(color) {
    const n = el("i", undefined, "dot");
    n.style.background = color;
    return n;
  }
  function fmt(x, d = 1) {
    return Number(x).toLocaleString("en-US", { minimumFractionDigits: d, maximumFractionDigits: d });
  }
  const ms = (n, d = 2) => fmt(n / 1e6, d);
  const metric = (c, k) => cases[c].metrics[k].mean;
  const part = (c, i) => groups[i][2].reduce((t, k) => t + cases[c].witness_ms[k], 0);
  const useRow = (name, rep) =>
    rows.findIndex((row) => row.condition === name && Number(row.round) === Number(rep));
  const held = (row) => row.selected !== "True";
  const trialName = (row) => row.source + " / R" + row.round;
  const time = (r) => r.times[1] - r.times[0];
  const ranked = (list) =>
    list
      .map((_, i) => i)
      .sort((a, b) => time(list[a]) - time(list[b]) || list[a].id.localeCompare(list[b].id, "en"));
  const percentile = (arr) => arr[Math.ceil(arr.length * 0.95) - 1];
  function table(container, heads) {
    const t = el("table"),
      h = t.createTHead().insertRow();
    heads.forEach((title) => {
      const cell = el("th", title);
      cell.scope = "col";
      h.append(cell);
    });
    container.replaceChildren(t);
    return t.createTBody();
  }
  function pair(box, title, value) {
    const n = el("div", undefined, "pair");
    n.append(el("span", title), el("strong", value));
    box.append(n);
  }
  function download(name, text, type) {
    const url = URL.createObjectURL(new Blob([text], { type })),
      a = el("a");
    a.href = url;
    a.download = name;
    a.click();
    setTimeout(() => URL.revokeObjectURL(url), 1500);
  }
  const payloadCache = new Map();
  function loadRun(i) {
    if (payloadCache.has(i)) {
      const hit = payloadCache.get(i);
      payloadCache.delete(i);
      payloadCache.set(i, hit);
      return hit;
    }
    const run = JSON.parse($("trial-" + i).textContent);
    if (payloadCache.size >= 4) payloadCache.delete(payloadCache.keys().next().value);
    payloadCache.set(i, run);
    return run;
  }
  function stat(label, before, after, unit) {
    const box = el("div", undefined, "stat"),
      line = el("p");
    line.append(
      document.createTextNode(before),
      el("i", "→"),
      document.createTextNode(after),
      el("em", unit),
    );
    box.append(el("small", label), line);
    $("stats").append(box);
  }
  let highlighted = null;
  function paintParts() {
    document
      .querySelectorAll("#part-legend button")
      .forEach((b, i) => b.setAttribute("aria-pressed", String(highlighted === i)));
    const peak = metric("baseline", "ttft_p95_s") * 1000;
    const box = $("part-bars");
    box.replaceChildren();
    for (const name of ["baseline", "compact48", "wide24", "half64", "full128"]) {
      const row = el("div", undefined, "part-row"),
        stack = el("div", undefined, "stack");
      row.append(el("span", names[name]), stack, el("b", fmt(metric(name, "ttft_p95_s"), 3) + " s"));
      for (let i = 0; i < groups.length; i++) {
        const value = part(name, i),
          tip = names[name] + " · " + groups[i][0] + "　" + fmt(value) + " ms";
        const segment = btn("", () => openTrace(useRow(name, 1), null, i, true));
        segment.style.width = (100 * value) / peak + "%";
        segment.style.background = groups[i][1];
        segment.classList.toggle("dim", highlighted !== null && highlighted !== i);
        segment.title = tip;
        segment.setAttribute("aria-label", tip + "，打开 R1 对应实测区间");
        segment.onfocus = segment.onmouseenter = () => {
          $("part-hint").textContent = tip;
        };
        stack.append(segment);
      }
      box.append(row);
    }
    $("part-hint").textContent =
      highlighted === null
        ? "云入口累计排队　" + fmt(part("baseline", 0)) + " → " + fmt(part("full128", 0)) + " ms"
        : groups[highlighted][0] +
          "　" +
          fmt(part("baseline", highlighted)) +
          " → " +
          fmt(part("full128", highlighted)) +
          " ms";
  }
  function overview() {
    const old = metric("baseline", "ttft_p95_s"),
      fast = metric("full128", "ttft_p95_s");
    $("main-value").textContent = fmt(fast, 3);
    $("main-base").textContent = "相对原配置 " + fmt(old, 3) + " 秒 · TTFT P95";
    $("main-drop").textContent = "↓ " + fmt((1 - fast / old) * 100) + "%";
    const hero = [
      ["baseline", "原配置 · 24", "#556d79"],
      ["wide24", "扩容 · 24", "#80aaa0"],
      ["half64", "扩容 · 64", "#508f80"],
      ["full128", "扩容 · 128", "#087361"],
      ["native64", "原生 · 64 序列", "#7451a2"],
    ];
    for (const [id, label, color] of hero) {
      const val = metric(id, "ttft_p95_s"),
        row = btn("", () => openTrace(useRow(id, 1), null, null, true), "hrow");
      const rail = el("span", undefined, "rail"),
        bar = el("i");
      bar.style.width = (100 * val) / old + "%";
      bar.style.background = color;
      rail.append(bar);
      row.append(el("span", label), rail, el("strong", fmt(val, 3)));
      row.title = "打开 " + names[id] + " 的 R1 实测 P95 请求";
      $("hero-bars").append(row);
    }
    $("hero-note").textContent = "前三个入选轮的 P95 均值。原生 64 序列对齐本次 64 个会话。";
    stat("P95 请求的云入口排队", fmt(part("baseline", 0)), fmt(part("full128", 0)), "毫秒");
    stat(
      "每轮 prefill 上传",
      fmt(metric("baseline", "prefill_units"), 0),
      fmt(metric("full128", "prefill_units"), 0),
      "次",
    );
    stat("每轮累计云执行", fmt(metric("baseline", "cloud_s"), 2), fmt(metric("full128", "cloud_s"), 2), "秒");
    groups.forEach((g, i) => {
      const b = btn("", () => {
        highlighted = highlighted === i ? null : i;
        paintParts();
      });
      b.append(dot(g[1]), el("span", g[0]));
      $("part-legend").append(b);
    });
    paintParts();
    const cuts = Object.keys(cases.baseline.by_cut);
    const cap = Math.max(...cuts.map((c) => cases.baseline.by_cut[c].ttft_ms_p95.mean)) * 1.06;
    for (const cut of cuts) {
      const x = cases.baseline.by_cut[cut].ttft_ms_p95.mean,
        y = cases.full128.by_cut[cut].ttft_ms_p95.mean;
      const b = btn("", () => openTrace(useRow("full128", 1), { cut: Number(cut) }, null, true), "cut-row"),
        rail = el("span", undefined, "dumb");
      const span = el("i");
      span.style.left = (100 * Math.min(x, y)) / cap + "%";
      span.style.width = (100 * Math.abs(x - y)) / cap + "%";
      rail.append(span);
      for (const [v, cls] of [
        [x, "old"],
        [y, "new"],
      ]) {
        const k = el("b", undefined, cls);
        k.style.left = (100 * v) / cap + "%";
        rail.append(k);
      }
      b.append(el("span", "切分点 " + cut), rail, el("strong", fmt(x / 1000, 3) + " → " + fmt(y / 1000, 3)));
      b.title = "查看整块 R1 此入口的 P95 请求";
      $("cut-chart").append(b);
    }
    const before = cases.baseline.prefill_stages,
      after = cases.full128.prefill_stages;
    pair($("mechanism"), "每条请求首 token 前的 prefill 块", "6 → 1 块");
    pair(
      $("mechanism"),
      "每轮含 prefill 的 B 执行",
      fmt(before.B.calls.mean) + " → " + fmt(after.B.calls.mean) + " 次",
    );
    pair(
      $("mechanism"),
      "B 实际最大 token 行数",
      before.B.peak_rows_any_batch.max + " → " + after.B.peak_rows_any_batch.max,
    );
    pair(
      $("mechanism"),
      "纯 decode 的 B 平均序列数",
      fmt(metric("baseline", "pure_decode_mean_sequences"), 2) +
        " → " +
        fmt(metric("full128", "pure_decode_mean_sequences"), 2),
    );
    const accuracy = proof.full128_vs_native64_all_formal;
    $("verified").textContent =
      proof.formal_rounds +
      " 轮均满足到达门槛，" +
      proof.selected +
      " 轮进入主表。整块配置四轮与原生 64 序列逐 token 比对，" +
      fmt(accuracy.matching_tokens, 0) +
      " / " +
      fmt(accuracy.compared_tokens, 0) +
      " 一致。逐段核对 " +
      fmt(proof.reconciled_first_tokens, 0) +
      " 条分段首 token 路径。";
  }

  let rowIndex = 0,
    run = null,
    orderOfRequests = [],
    current = -1,
    phases = [],
    cloud = [],
    own = [],
    availableGaps = [],
    choice = null;
  let start = 0,
    end = 1,
    viewL = 0,
    viewR = 1,
    hits = [],
    plotLayout = null,
    drag = null;
  function req() {
    return run.clients[current];
  }
  function openTrace(i, preferred = null, group = null, scroll = false) {
    if (i < 0) return;
    const row = rows[i];
    rowIndex = i;
    run = loadRun(i);
    orderOfRequests = ranked(run.clients);
    $("case").value = row.condition;
    $("round").replaceChildren(
      ...rows.flatMap((r, j) =>
        r.condition === row.condition
          ? [new Option("R" + r.round + " · " + (held(r) ? "保留" : "入选"), String(j))]
          : [],
      ),
    );
    $("round").value = String(i);
    $("req").replaceChildren(
      ...orderOfRequests.map((id, k) => {
        const r = run.clients[id];
        return new Option(
          "#" + (k + 1) + " · " + r.id + " · 切分点 " + r.cut + " · " + ms(time(r), 1) + " ms",
          String(id),
        );
      }),
    );
    let id = percentile(orderOfRequests);
    if (typeof preferred === "string") {
      const found = run.clients.findIndex((r) => r.id === preferred);
      if (found >= 0) id = found;
    } else if (preferred?.cut)
      id = percentile(orderOfRequests.filter((k) => run.clients[k].cut === preferred.cut));
    selectRequest(id, group);
    if (scroll) $("request").scrollIntoView({ block: "start" });
  }
  function selectRequest(id, group) {
    current = id;
    $("req").value = String(id);
    const r = req();
    start = r.times[0];
    end = r.times[1];
    viewL = start;
    viewR = end;
    const split = run.backend === "fixed-ab",
      row = rows[rowIndex];
    let cursor = start,
      prev = "result.json · submitted_ns";
    phases = [];
    own = [];
    function advance(key, label, t, lane, field, chunk) {
      phases.push({
        type: "phase",
        key,
        label,
        lo: cursor,
        hi: t,
        lane,
        from: prev,
        to: field,
        chunk,
        group: groupOf.get(key),
      });
      cursor = t;
      prev = field;
    }
    if (split) {
      r.session.forEach((t, i) => advance(...sessions[i], t, 0, study.session[i], null));
      r.blocks.forEach((b, i) => b[2].forEach((t, k) => advance(...blocks[k], t, i + 1, study.edges[k], i)));
      advance(
        "first_token_delivery",
        "最后一块完成至客户端首 token",
        end,
        0,
        "result.json · received_ns[0]",
        null,
      );
    } else {
      phases.push({
        type: "phase",
        key: "client",
        label: "客户端实际提交至首 token",
        lo: start,
        hi: end,
        lane: 0,
        from: "result.json · submitted_ns",
        to: "result.json · received_ns[0]",
        group: null,
        chunk: null,
      });
    }
    r.blocks.forEach((b, k) =>
      b[3].forEach((a) =>
        own.push({ type: "action", i: a, chunk: k, lo: run.actions[a][0], hi: run.actions[a][1] }),
      ),
    );
    cloud = run.actions.flatMap((a, i) =>
      a[1] >= start && a[0] <= end ? [{ type: "action", i, lo: a[0], hi: a[1] }] : [],
    );
    availableGaps = run.gaps
      .filter((g) => g[0] >= start && g[1] <= end)
      .map((g) => ({ type: "gap", g, lo: g[0], hi: g[1] }));
    const pos = orderOfRequests.indexOf(id) + 1;
    $("trace-state").textContent =
      trialName(row) +
      " · " +
      (held(row) ? "合格保留轮" : "入选轮") +
      "　|　排名 " +
      pos +
      " / " +
      run.clients.length +
      "　|　" +
      (split ? "切分点 " : "负载分组 ") +
      r.cut +
      "　|　首 token " +
      ms(end - start, 3) +
      " ms　|　" +
      r.blocks.length +
      " 个 prefill 块";
    $("trace-caption").textContent = r.id + (r.id === run.p95 ? " · 本轮 P95" : "");
    $("plot-scope").textContent = "相对该请求实际提交 · 毫秒";
    $("run-source").textContent =
      "raw/" + row.source + ".tar.gz　·　trials/" + run.backend + "/" + run.trial + "　·　wire_id " + r.wire;
    $("same").textContent = row.condition === "baseline" ? "同请求对照整块 128" : "同请求对照原配置";
    $("long-wait").textContent = split ? "最长入口等待" : "定位首次前向";
    $("gap").disabled = !availableGaps.length;
    const matching = phases.filter((s) => s.group === (group ?? 0));
    const best = matching.reduce((b, s) => (!b || s.hi - s.lo > b.hi - b.lo ? s : b), null);
    choice = split ? best || phases[0] : own[0] || phases[0];
    eventTable();
    inspect();
    if (group !== null && group !== undefined && choice) focus(choice);
    else paint();
  }
  function actName(i) {
    const a = run.actions[i];
    return (
      study.stages[a[3]] +
      " · " +
      study.phases[a[4]] +
      " · " +
      (run.backend === "native" ? "批次 " : "周期 ") +
      a[2]
    );
  }
  function showSelection(s, zoom = false) {
    choice = s;
    inspect();
    if (zoom) focus(s);
    else paint();
  }
  function focus(s) {
    const width = Math.min(end - start, Math.max((s.hi - s.lo) * 2.3, (end - start) / 1200, 30000));
    setView((s.lo + s.hi) / 2, width);
  }
  function setView(mid, width) {
    width = Math.min(end - start, Math.max(width, Math.min(end - start, 10000)));
    viewL = Math.min(end - width, Math.max(start, mid - width / 2));
    viewR = viewL + width;
    paint();
  }
  function eventTable() {
    const body = table($("event-table"), [
      "区间 / 云动作",
      "prefill 块",
      "开始（ms）",
      "结束（ms）",
      "耗时（ms）",
      "定位",
    ]);
    for (const s of [...phases, ...own].sort((a, b) => a.lo - b.lo)) {
      const line = body.insertRow();
      [
        s.type === "action" ? actName(s.i) : s.label,
        s.chunk === null ? "会话 / 返回" : String(s.chunk + 1),
        ms(s.lo - start, 3),
        ms(s.hi - start, 3),
        ms(s.hi - s.lo, 3),
      ].forEach((v) => (line.insertCell().textContent = v));
      line.insertCell().append(btn("查看", () => showSelection(s, true)));
    }
  }
  function inspect() {
    const box = $("event");
    box.replaceChildren();
    const s = choice;
    if (!s) return;
    box.append(
      el(
        "h4",
        s.type === "action" ? actName(s.i) : s.type === "gap" ? "TP4 计时动作之间的内部空档" : s.label,
      ),
      el("p", ms(s.hi - s.lo, 3) + " ms", "big"),
      el("p", "相对该请求提交　" + ms(s.lo - start, 3) + " → " + ms(s.hi - start, 3) + " ms"),
      el("p", "相对本轮首个提交　" + ms(s.lo, 3) + " → " + ms(s.hi, 3) + " ms"),
    );
    if (s.type === "phase") {
      box.append(
        el(
          "p",
          (s.chunk === null ? "会话 / 客户端" : "prefill 块 " + (s.chunk + 1)) + "　" + s.from + " → " + s.to,
        ),
      );
      if (s.key === "entry_fcfs")
        box.append(
          el(
            "p",
            "入口队列开始于 enqueued，结束于首次被云调度器选中 pick。可对照下方 TP4 泳道查看同期工作。",
          ),
        );
      if (s.key === "picked_to_egress")
        box.append(el("p", "含排入执行器、各后续层段以及结果发出。设备执行可在同窗的 TP4 泳道查看。"));
      if (s.key === "client")
        box.append(
          el("p", "原生记录提供客户端边界和逐批设备计时。单独的入口 FCFS、端侧与网络分解只在分段模式采集。"),
        );
    } else if (s.type === "gap") {
      const g = s.g;
      box.append(el("p", "由完整云动作的覆盖并集得到。此空档的两端都落在本请求的 TTFT 窗口内。"));
      if (g[4] !== null) box.append(el("p", "空档内至少一个入口有就绪请求的重叠　" + ms(g[4], 3) + " ms"));
      for (const [label, i] of [
        ["前一动作", g[2]],
        ["后一动作", g[3]],
      ])
        box.append(
          btn(label + " · " + actName(i), () =>
            showSelection({ type: "action", i, lo: run.actions[i][0], hi: run.actions[i][1] }, true),
          ),
        );
    } else {
      const a = run.actions[s.i],
        split = run.backend === "fixed-ab",
        members = a[7];
      box.append(
        el(
          "p",
          a[5] +
            " 个 token 行 · " +
            members.length +
            " 个序列" +
            (split ? " · 继承 " + a[6] + "，补入 " + (members.length - a[6]) : ""),
        ),
        el(
          "p",
          split
            ? "cloud.jsonl · completed / cycle " + a[2] + " / " + study.stages[a[3]]
            : "rank-0…3.jsonl · native_batch / batch " + a[2],
        ),
      );
      box.append(el("p", "本轮设备时钟锚定的最大误差估计　" + fmt(run.clockErrorUs, 1) + " μs"));
      if (a[9]) box.append(el("p", "冻结时四入口队长（2 / 4 / 6 / 8）　" + a[9].join(" / ")));
      const details = el("details"),
        summary = el("summary", "四个 rank 与批成员");
      details.append(summary);
      a[8].forEach((pair, i) =>
        details.append(
          el("p", "rank " + i + "　" + ms(pair[0] - start, 3) + " → " + ms(pair[1] - start, 3) + " ms"),
        ),
      );
      const memberBox = el("div", undefined, "member-list");
      members.forEach(([rid, step], k) => {
        const client = run.clients[rid],
          label = (split ? (k < a[6] ? "继承 " : "补入 ") : "") + client.id + " / 步 " + step;
        const b = btn(label, () => selectRequest(rid, null));
        b.title = "打开该成员的首 token 路径，原始步号从 0 起";
        memberBox.append(b);
      });
      details.append(memberBox);
      box.append(details);
    }
  }

  const theme = { ink: "#243c41", muted: "#526a6f", line: "#d7e1df", gray: "#8b9d9f" };
  function surface(canvas, height) {
    const width = canvas.getBoundingClientRect().width,
      ratio = Math.min(window.devicePixelRatio || 1, 2.5);
    canvas.height = Math.round(height * ratio);
    canvas.width = Math.round(width * ratio);
    canvas.style.height = height + "px";
    const ctx = canvas.getContext("2d");
    ctx.scale(ratio, ratio);
    ctx.font = "11px Arial,'Microsoft YaHei',sans-serif";
    return { ctx, width };
  }
  function paint() {
    if (!run || !choice) return;
    const split = run.backend === "fixed-ab",
      r = req(),
      laneLabels = split
        ? ["会话与交付", ...r.blocks.map((b, i) => "块 " + (i + 1) + " · " + b[1] + " token")]
        : ["客户端 TTFT"];
    const allLane = laneLabels.length,
      ownLane = allLane + 1;
    laneLabels.push("TP4 全部请求", "TP4 本请求");
    const top = 26,
      rh = 32,
      h = top + rh * laneLabels.length + 3,
      { ctx, width } = surface($("waterfall"), h);
    const rail = width < 450 ? 80 : 106,
      lim = width - 8,
      plot = Math.max(1, lim - rail),
      scale = viewR - viewL;
    const x = (t) => rail + ((t - viewL) / scale) * plot,
      bound = (v) => Math.max(rail, Math.min(lim, v));
    plotLayout = { rail, plot };
    hits = [];
    ctx.textBaseline = "middle";
    for (let i = 0; i < laneLabels.length; i++) {
      ctx.fillStyle = i >= allLane ? "#e8efee" : i % 2 ? "#f3f6f5" : "#edf2f0";
      ctx.fillRect(rail, top + i * rh, plot, rh - 2);
      ctx.fillStyle = theme.ink;
      ctx.textAlign = "left";
      ctx.fillText(laneLabels[i], 0, top + i * rh + rh / 2, rail - 5);
    }
    const ticks = width > 650 ? 5 : width > 430 ? 4 : 3;
    for (let i = 0; i <= ticks; i++) {
      const t = viewL + (scale * i) / ticks,
        xx = x(t);
      ctx.strokeStyle = theme.line;
      ctx.beginPath();
      ctx.moveTo(xx, top);
      ctx.lineTo(xx, h);
      ctx.stroke();
      ctx.fillStyle = theme.muted;
      ctx.textAlign = i === 0 ? "left" : i === ticks ? "right" : "center";
      ctx.fillText(ms(t - start, scale < 1e8 ? 1 : 0), xx, 12, Math.max(10, plot / ticks - 2));
    }
    let outline = null;
    function rect(s, lane, color) {
      if (s.hi < viewL || s.lo > viewR) return;
      const x1 = bound(x(s.lo)),
        x2 = Math.min(lim, Math.max(x1 + 1, bound(x(s.hi))));
      const y = top + lane * rh + 6;
      ctx.fillStyle = color;
      ctx.fillRect(x1, y, x2 - x1, 19);
      const Hit = { s, x1, x2, y };
      hits.push(Hit);
      if (s === choice || (s.type === "action" && choice.type === "action" && s.i === choice.i))
        outline = Hit;
    }
    for (const s of phases) rect(s, s.lane, s.group === null ? "#b5a6ca" : groups[s.group][1]);
    for (const s of cloud) rect(s, allLane, stageColor[run.actions[s.i][3]]);
    for (const s of own) rect(s, ownLane, stageColor[run.actions[s.i][3]]);
    if (choice.type === "gap" && choice.hi >= viewL && choice.lo <= viewR) {
      const a = bound(x(choice.lo)),
        b = bound(x(choice.hi)),
        yy = top + allLane * rh + 2;
      ctx.fillStyle = "#f3d59a";
      ctx.fillRect(a, yy, Math.max(1, b - a), rh - 4);
      ctx.strokeStyle = "#8b5b18";
      ctx.strokeRect(a + 0.5, yy + 0.5, Math.max(1, b - a - 1), rh - 5);
    }
    if (outline) {
      ctx.strokeStyle = "#112e30";
      ctx.lineWidth = 2;
      ctx.strokeRect(outline.x1, outline.y - 1, Math.max(2, outline.x2 - outline.x1), 21);
    }
    $("axis-range").textContent = ms(viewL - start, 1) + " – " + ms(viewR - start, 1) + " ms";
    const travel = end - start - (viewR - viewL);
    $("pan").disabled = travel < 1;
    $("pan").value = travel < 1 ? 0 : Math.round(((viewL - start) / travel) * 1000);
  }
  function controls() {
    order.forEach((id) => $("case").add(new Option(names[id], id)));
    $("case").onchange = () => openTrace(useRow($("case").value, 1));
    $("round").onchange = () => openTrace(Number($("round").value));
    $("req").onchange = () => selectRequest(Number($("req").value), null);
    $("p95").onclick = () => selectRequest(percentile(orderOfRequests), null);
    $("same").onclick = () => {
      const row = rows[rowIndex];
      openTrace(useRow(row.condition === "baseline" ? "full128" : "baseline", row.round), req().id);
    };
    $("long-wait").onclick = () => {
      if (run.backend === "native" && own[0]) {
        showSelection(own[0], true);
        return;
      }
      const largest = phases
        .filter((s) => s.key === "entry_fcfs")
        .sort((a, b) => b.hi - b.lo - (a.hi - a.lo))[0];
      if (largest) showSelection(largest, true);
    };
    $("gap").onclick = () => {
      const largest = availableGaps.reduce((a, b) => (!a || b.hi - b.lo > a.hi - a.lo ? b : a), null);
      if (largest) showSelection(largest, true);
    };
    $("zin").onclick = () => setView((viewL + viewR) / 2, (viewR - viewL) / 2);
    $("zout").onclick = () => setView((viewL + viewR) / 2, (viewR - viewL) * 2);
    $("fit").onclick = () => setView((start + end) / 2, end - start);
    $("pan").oninput = () => {
      const span = viewR - viewL;
      setView(start + ((end - start - span) * Number($("pan").value)) / 1000 + span / 2, span);
    };
    const c = $("waterfall");
    c.onpointerdown = (e) => {
      if (e.button !== 0) return;
      drag = { x: e.clientX, left: viewL, width: viewR - viewL, moved: false };
      c.setPointerCapture(e.pointerId);
    };
    c.onpointermove = (e) => {
      if (!drag) return;
      const dx = e.clientX - drag.x;
      if (Math.abs(dx) > 3) drag.moved = true;
      if (drag.moved) setView(drag.left + drag.width / 2 - (dx / plotLayout.plot) * drag.width, drag.width);
    };
    c.onpointercancel = () => {
      drag = null;
    };
    c.onpointerup = (e) => {
      if (!drag) return;
      const moved = drag.moved;
      drag = null;
      if (moved) return;
      const rect = c.getBoundingClientRect(),
        x = e.clientX - rect.left,
        y = e.clientY - rect.top;
      const hit = [...hits]
        .reverse()
        .find((h) => h.x1 - 1 <= x && x <= h.x2 + 1 && h.y - 2 <= y && y <= h.y + 21);
      if (hit) showSelection(hit.s);
    };
    c.onkeydown = (e) => {
      if (e.key === "+" || e.key === "=") {
        $("zin").click();
        e.preventDefault();
        return;
      }
      if (e.key === "-") {
        $("zout").click();
        e.preventDefault();
        return;
      }
      if (!["ArrowRight", "ArrowLeft"].includes(e.key) || !hits.length) return;
      e.preventDefault();
      let i = hits.findIndex((h) => h.s === choice);
      i = Math.max(0, Math.min(hits.length - 1, i + (e.key === "ArrowRight" ? 1 : -1)));
      showSelection(hits[i].s);
    };
    $("save-request").onclick = () => {
      const row = rows[rowIndex],
        r = req();
      const acts = own.map(({ i, chunk }) => {
        const a = run.actions[i];
        return {
          chunk: chunk + 1,
          cycle: a[2],
          stage: study.stages[a[3]],
          phase: study.phases[a[4]],
          start_ns: a[0],
          end_ns: a[1],
          token_rows: a[5],
          inherited: a[6],
          ranks_ns: a[8],
          queue_at_freeze: a[9],
          members: a[7].map(([rid, step]) => ({ request: run.clients[rid].id, step })),
        };
      });
      const exported = {
        source: row.source,
        round: Number(row.round),
        selected: !held(row),
        archive: "raw/" + row.source + ".tar.gz",
        trial: run.trial,
        request: r.id,
        wire_id: r.wire,
        cut: r.cut,
        origin_ns: run.origin,
        time_unit: "ns relative to first client submission in this run",
        submitted_ns: start,
        first_received_ns: end,
        last_received_ns: r.times[2],
        ttft_ns: end - start,
        session_fields: study.session,
        session_ns: r.session,
        block_fields: study.edges,
        blocks: r.blocks.map(([position, count, edges]) => ({ position, count, boundaries_ns: edges })),
        intervals: phases.map((s) => ({
          category: s.key,
          label: s.label,
          chunk: s.chunk === null ? null : s.chunk + 1,
          start_ns: s.lo,
          end_ns: s.hi,
          from: s.from,
          to: s.to,
        })),
        request_cloud_actions: acts,
        trace_sha256: proof.trace_sha256,
      };
      download(
        row.source + "-r" + row.round + "-" + r.id + "-ttft.json",
        JSON.stringify(exported, null, 2),
        "application/json",
      );
    };
  }

  function renderMatrix() {
    const key = $("metric").value,
      [label, unit, digits] = metrics[key];
    const body = table($("run-table"), [
      "执行配置",
      "入选均值 · " + unit,
      "入选范围",
      "R1",
      "R2",
      "R3",
      "R4",
    ]);
    for (const name of order) {
      const attempts = rows.map((r, i) => [r, i]).filter(([r]) => r.condition === name);
      const values = attempts.filter(([r]) => !held(r)).map(([r]) => Number(r[key]));
      const mean = values.reduce((a, b) => a + b, 0) / values.length;
      const row = body.insertRow();
      if (name === "full128") row.className = "bestrow";
      row.insertCell().textContent = names[name];
      row.insertCell().append(el("strong", fmt(mean, digits)));
      row.insertCell().textContent =
        fmt(Math.min(...values), digits) + " – " + fmt(Math.max(...values), digits);
      for (const [r, i] of attempts) {
        const b = btn(
          fmt(r[key], digits),
          () => openTrace(i, null, null, true),
          "run-num" + (held(r) ? " hold" : ""),
        );
        b.title =
          trialName(r) +
          " · " +
          label +
          " · " +
          (held(r) ? "合格保留" : "入选") +
          "；提交偏差 P95 " +
          fmt(r.submission_p95_ms, 2) +
          " ms / 最大 " +
          fmt(r.submission_max_ms, 2) +
          " ms";
        row.insertCell().append(b);
      }
    }
  }
  function downloads() {
    for (const [key, [label, unit]] of Object.entries(metrics))
      $("metric").add(new Option(label + "（" + unit + "）", key));
    $("metric").onchange = renderMatrix;
    renderMatrix();
    $("save-runs").onclick = () => {
      const keys = Object.keys(rows[0]);
      const quote = (v) => '"' + String(v).replaceAll('"', '""') + '"';
      download(
        "ttft-replays.csv",
        "\uFEFF" +
          [keys, ...rows.map((r) => keys.map((k) => r[k]))].map((v) => v.map(quote).join(",")).join("\r\n"),
        "text/csv;charset=utf-8",
      );
    };
    $("save-proof").onclick = () =>
      download("ttft-verification.json", JSON.stringify(proof, null, 2), "application/json");
  }
  let nativeHits = [];
  function paintRank() {
    const rep = $("rank-round").value;
    if (!rep) return;
    const series = ["native1024", "native64"].map((name) => {
      const index = useRow(name, rep),
        data = loadRun(index);
      return {
        name,
        index,
        data,
        order: ranked(data.clients),
        color: name === "native64" ? "#7451a2" : "#a96930",
      };
    });
    const { ctx, width } = surface($("rankplot"), 205),
      l = 38,
      r = width - 13,
      top = 13,
      bottom = 172;
    const peak =
      Math.ceil(Math.max(...series.flatMap((s) => s.order.map((i) => time(s.data.clients[i]) / 1e9))) / 2) *
      2;
    const xp = (i) => l + (i / 63) * (r - l),
      yp = (sec) => bottom - (sec / peak) * (bottom - top);
    ctx.textBaseline = "middle";
    for (let i = 0; i <= 4; i++) {
      const val = (peak * i) / 4,
        y = yp(val);
      ctx.strokeStyle = theme.line;
      ctx.beginPath();
      ctx.moveTo(l, y);
      ctx.lineTo(r, y);
      ctx.stroke();
      ctx.fillStyle = theme.muted;
      ctx.textAlign = "right";
      ctx.fillText(fmt(val, val % 1 ? 1 : 0) + " s", l - 5, y);
    }
    [1, 16, 32, 48, 64].forEach((k) => {
      ctx.fillStyle = theme.muted;
      ctx.textAlign = "center";
      ctx.fillText(String(k), xp(k - 1), bottom + 12);
    });
    ctx.textAlign = "center";
    ctx.fillText("本轮 TTFT 排名", (l + r) / 2, 198);
    ctx.setLineDash([3, 4]);
    ctx.strokeStyle = "#aeb9b6";
    ctx.beginPath();
    ctx.moveTo(xp(47.5), top);
    ctx.lineTo(xp(47.5), bottom);
    ctx.stroke();
    ctx.setLineDash([]);
    nativeHits = [];
    for (const s of series) {
      const pts = s.order.map((id, i) => ({
        x: xp(i),
        y: yp(time(s.data.clients[id]) / 1e9),
        index: s.index,
        id: s.data.clients[id].id,
      }));
      ctx.strokeStyle = s.color;
      ctx.lineWidth = 2;
      ctx.beginPath();
      pts.forEach((p, i) => (i ? ctx.lineTo(p.x, p.y) : ctx.moveTo(p.x, p.y)));
      ctx.stroke();
      for (const [i, p] of pts.entries()) {
        ctx.beginPath();
        ctx.arc(p.x, p.y, [47, 48, 60].includes(i) ? 3.5 : 1.4, 0, 2 * Math.PI);
        ctx.fillStyle = s.color;
        ctx.fill();
        nativeHits.push(p);
      }
    }
    const story = $("native-story");
    story.replaceChildren(el("h3", "第 48 与第 49 个请求"));
    for (const s of series) {
      const seq = s.name === "native64" ? 64 : 48;
      const p = el("p");
      p.append(
        el("strong", seq + " 序列　"),
        document.createTextNode("首个请求完成前，" + s.data.admitted + " 条已收到首 token。"),
      );
      story.append(p);
      for (const k of [48, 49]) {
        const client = s.data.clients[s.order[k - 1]];
        const b = btn("#" + k + "　" + fmt(time(client) / 1e9, 3) + " s", () =>
          openTrace(s.index, client.id, null, true),
        );
        b.title = trialName(rows[s.index]) + " / " + client.id;
        story.append(b);
      }
    }
    story.append(el("p", "每条曲线独立排序。选择排名点或上述按钮可追到实际请求。"));
  }
  function nativeView() {
    const attempts = rows.filter((r) => r.condition === "native64");
    for (const row of attempts)
      $("rank-round").add(new Option("R" + row.round + " · " + (held(row) ? "保留" : "入选"), row.round));
    $("rank-round").onchange = paintRank;
    $("rankplot").onclick = (e) => {
      const rect = e.currentTarget.getBoundingClientRect(),
        x = e.clientX - rect.left,
        y = e.clientY - rect.top;
      let best = null,
        dist = 100;
      for (const p of nativeHits) {
        const d = (x - p.x) ** 2 + (y - p.y) ** 2;
        if (d < dist) {
          best = p;
          dist = d;
        }
      }
      if (best) openTrace(best.index, best.id, null, true);
    };
    paintRank();
  }
  overview();
  controls();
  downloads();
  nativeView();
  openTrace(useRow("full128", 1));
  const resources = window.PrefillResources({ study, names, useRow, held, openTrace, download });
  $("to-resources").onclick = () => resources.open(rowIndex);
  window.addEventListener("resize", () => {
    paint();
    paintRank();
  });
})();
