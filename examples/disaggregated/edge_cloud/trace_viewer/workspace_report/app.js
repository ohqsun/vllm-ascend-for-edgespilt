"use strict";
const $ = (id) => document.getElementById(id);
const groups = new Map(study.groups.map((g) => [g[0], g])),
  rows = study.rows;
const esc = (v) =>
  String(v ?? "—").replace(
    /[&<>"']/g,
    (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" })[c],
  );
const fmt = (v, n = 2) =>
  v == null ? "—" : Number(v).toLocaleString("en-US", { minimumFractionDigits: n, maximumFractionDigits: n });
const dur = (ms) =>
  ms < 1 ? fmt(ms * 1000, 2) + " µs" : ms >= 1000 ? fmt(ms / 1000, 3) + " s" : fmt(ms, 3) + " ms";
const opt = (v, t) => new Option(t, v);
const palette = {
  A1: "#227e75",
  A2: "#3974b8",
  A3: "#7763ae",
  B: "#244867",
  forward: "#244867",
  sample: "#a76824",
  gap: "#c48331",
  net: "#368f96",
  cpu: "#517ca3",
  rank: "#337e72",
  copy: "#ad7342",
};
const names = {
  overview: "全链路",
  cpu: "控制器 CPU",
  device: "云 NPU / 准备",
  upload: "上传细分",
  edge: "端卡与 TCP",
  queue: "各入口队列",
};
let active = "overview",
  data = [],
  pairRows = [],
  tracks = [],
  windowMs = [0, 1],
  maximum = 1,
  generation = 0,
  chosen = null,
  pathFocus = null;
let hw = null,
  hwKey = "",
  hwRange = [0, 1],
  hwHit = -1,
  hwCopy = -1,
  hwGen = 0;
const pending = new Map();
window.loadTimelineChunk = (key, encoded) => {
  const entry = pending.get(key);
  if (!entry) return;
  try {
    const bytes = Uint8Array.from(atob(encoded), (c) => c.charCodeAt(0));
    const stream = new Blob([bytes]).stream().pipeThrough(new DecompressionStream("gzip"));
    new Response(stream).json().then((value) => {
      entry.settled = true;
      entry.resolve(value);
    }, entry.reject);
  } catch (error) {
    entry.reject(error);
  }
};
function load(key) {
  if (!pending.has(key)) {
    let resolve, reject;
    const promise = new Promise((yes, no) => {
      resolve = yes;
      reject = no;
    });
    pending.set(key, { promise, resolve, reject });
    const script = document.createElement("script");
    script.src = "data/" + key + ".js";
    script.onerror = () =>
      reject(new Error("无法读取 " + script.src + "，请解压整个网页包并使用新版浏览器。"));
    script.onload = () => script.remove();
    document.head.append(script);
  }
  return pending.get(key).promise;
}
function prune(keys) {
  for (const k of pending.keys())
    if (pending.get(k).settled && !keys.includes(k) && !k.startsWith("hw-")) pending.delete(k);
}
function label(r) {
  return groups.get(r.group)[1] + " · " + r.source + " / R" + r.rep;
}
function roundText(r) {
  return r.source + " · R" + r.rep;
}
function fill(sel, items, value) {
  sel.replaceChildren(...items.map(([v, t]) => opt(v, t)));
  sel.value = value;
  if (sel.selectedIndex < 0) sel.selectedIndex = 0;
}
function pickRef(primary, group) {
  const choices = rows.filter((r) => r.group === group);
  if (group.startsWith("native") && primary.campaign === "u" && !primary.source.startsWith("trace-"))
    return choices.find((r) => r.rep === primary.block * 2 + primary.rep) || choices[0];
  return (
    choices.find((r) => r.block === primary.block && r.rep === primary.rep) ||
    choices.find((r) => r.rep === primary.rep) ||
    choices[0]
  );
}
function setRef() {
  const a = rows.find((r) => r.key === $("round").value);
  const ref = $("ref").value === "auto" ? groups.get(a.group)[4] : $("ref").value;
  fill(
    $("refround"),
    rows.filter((r) => r.group === ref).map((r) => [r.key, roundText(r)]),
    pickRef(a, ref).key,
  );
}
function setCase(key, rep = null) {
  $("case").value = key;
  fill(
    $("round"),
    rows.filter((r) => r.group === key).map((r) => [r.key, roundText(r)]),
    rep || "",
  );
  $("ref").value = "auto";
  setRef();
  refresh();
}
function fact(a, b, k, title, scale, unit) {
  const va = a[k],
    vb = b[k],
    n = scale === 1000 ? 3 : 2;
  return (
    '<div class="card"><span>' +
    title +
    "</span><b>" +
    fmt(va == null ? null : va / scale, n) +
    "</b> " +
    unit +
    "<small>对照 " +
    fmt(vb == null ? null : vb / scale, n) +
    " " +
    unit +
    (va != null && vb > 0 ? " · " + (va >= vb ? "+" : "") + fmt(100 * (va / vb - 1), 1) + "%" : "") +
    "</small></div>"
  );
}
async function refresh() {
  const id = ++generation;
  const m = [$("round").value, $("refround").value].map((key) => rows.find((r) => r.key === key));
  if (m.some((r) => !r)) return;
  $("status").textContent = "正在读取两轮实测日志…";
  try {
    const loaded = await Promise.all(m.map((r) => load(r.key)));
    if (id !== generation) return;
    prune(m.map((r) => r.key));
    data = loaded;
    pairRows = m;
    chosen = null;
    $("aname").textContent = label(m[0]);
    $("bname").textContent = label(m[1]);
    $("pairnote").textContent =
      (m[0].campaign === m[1].campaign && m[0].block === m[1].block && m[0].rep === m[1].rep
        ? "同批次、同启动块、同轮号。"
        : "相同请求轨迹的独立回放。") +
      " 两侧分别计零。" +
      (m.some((r) => r.source.startsWith("trace-")) ? "此处含诊断回放，开销与正式轮次分开统计。" : "");
    $("kpis").innerHTML =
      fact(...m, "cloud", "累计云段执行", 1000, "s") +
      fact(...m, "gap", "链内段间空档", 1000, "s") +
      fact(...m, "wall", "客户端整轮", 1000, "s") +
      fact(...m, "meta", "纯 decode 元数据提交", 1, "ms");
    $("source").textContent = m
      .map((r, i) =>
        [
          i ? "对照" : "实验",
          label(r),
          r.source + ".tar.gz / trials/" + r.backend + "/" + r.trial,
          "首个实际提交 " + data[i].origin_ns + " ns · 最大设备校时误差 " + fmt(r.error, 2) + " µs",
          "归档 SHA-256 " + r.sha,
          "轨迹 SHA-256 " + r.traceHash,
          "布局 " + JSON.stringify(r.layout),
        ].join("\n"),
      )
      .join("\n\n");
    document
      .querySelectorAll("[data-case]")
      .forEach((b) => b.classList.toggle("active", b.dataset.case === m[0].group));
    maximum = Math.max(...m.map((r) => r.wall));
    windowMs = [0, maximum];
    setTracks();
    initReq();
    entryTable();
    phaseTable();
    boundaryTable();
    $("status").textContent = "";
  } catch (e) {
    if (id === generation) $("status").textContent = e.message;
  }
}
function lanes(d) {
  const list = [];
  const rank = +$("rank").value;
  const split = d.backend === "fixed-ab";
  const push = (title, source, events, kind, color, extra = {}) => {
    events.sort((a, b) => a[0] - b[0]);
    list.push({ title, source, events, kind, color, ...extra });
  };
  const acts = (title, src, begin, end, color, filter = () => true) =>
    push(
      title,
      src,
      d.actions.flatMap((a, i) => {
        const l = begin(a),
          r = end(a);
        return filter(a) && l != null && r != null && r >= l ? [[l, r, i]] : [];
      }),
      "act",
      color,
    );
  const raw = (key, title, fields, color = palette.cpu) =>
    push(
      title,
      (key.startsWith("edge_") ? "edge.jsonl" : "cloud.jsonl") + " · " + fields,
      d.extra?.[key] || [],
      "raw",
      color,
      { key },
    );
  const gaps = () =>
    push(
      "云段间空档",
      "TP4 云段包络并集的补集",
      d.gaps.flatMap((g, i) => (g.kind === "internal" ? [[g.start, g.end, i]] : [])),
      "gap",
      palette.gap,
    );
  const model = () =>
    acts(
      "云模型层段",
      split ? "completed.s_ns → e_ns" : "rank-*.jsonl · forward / sample",
      (a) => a.start,
      (a) => a.end,
      null,
    );
  if (active === "overview") {
    for (const [title, fn] of [
      ["客户端提交", (r) => r.submitted],
      ["首 token", (r) => r.received[0]],
      ["末 token", (r) => r.received.at(-1)],
    ]) {
      push(
        title,
        "result.json · 客户端单调时钟",
        d.requests.map((r, i) => [fn(r), fn(r), i]),
        "req",
        "#577ba2",
      );
    }
    if (split) {
      raw("edge_prefix", "端侧前缀 RPC", "edge_batch.start_ns → end_ns", palette.net);
      raw(
        d.extra.progress ? "progress" : "rpc",
        "云输入 / 进度 RPC",
        "ingress_batch / progress_rpc.start_ns → submitted_ns",
      );
      acts(
        "选批与 KV 表",
        "plan.prep_ns → v_ns",
        (a) => a.prep,
        (a) => a.submit,
        palette.cpu,
      );
    }
    model();
    gaps();
    if (split) raw("edge_tail", "端侧末层 RPC", "edge_batch.start_ns → end_ns", palette.net);
  }
  if (active === "cpu") {
    if (split) {
      for (const [k, t, src] of [
        ["receive", "收包处理", "start_ns → received_ns"],
        ["retire", "回收 / 进度检查", "received_ns → retired_ns"],
        ["admit", "过期与接纳检查", "retired_ns → admitted_ns"],
        ["readyCheck", "就绪与边界复查", "admitted_ns → ready_ns"],
      ])
        raw(k, t, "control_pass." + src);
      acts(
        "选人 / 冻结",
        "plan.prep_ns → freeze_ns",
        (a) => a.prep,
        (a) => a.freeze,
        "#51869e",
      );
      acts(
        "准备 KV 页表",
        "plan.freeze_ns → v_ns",
        (a) => a.freeze,
        (a) => a.submit,
        "#287e79",
      );
      acts(
        "分发调用",
        "plan.v_ns → launch_return_ns",
        (a) => a.submit,
        (a) => a.dispatchEnd,
        "#9569a0",
      );
      acts(
        "主机发射完成确认",
        "plan.v_ns → host_launch_completed.ns",
        (a) => a.submit,
        (a) => a.hostDone,
        "#594f8a",
      );
      acts(
        "输出可用至回收",
        "completed.f_ns → omega_ns",
        (a) => a.available,
        (a) => a.retire,
        "#977042",
      );
    } else push("原生 CPU 调度", "此历史回放缺少调度起止记录", [], "na", null);
    model();
    gaps();
  }
  if (active === "device") {
    model();
    for (let i = 0; i < 4; i++)
      acts(
        "TP" + i + " 段执行",
        "rank[" + i + "].s_ns → e_ns",
        (a) => a.ranks[i][0],
        (a) => a.ranks[i][1],
        null,
      );
    if (split) {
      const div = (a) => Math.min(a.ranks[rank][1], a.ranks[rank][0] + a.ranks[rank][3]);
      acts("TP" + rank + " 激活拼接", "s_ns 与实测 layout_ms", (a) => a.ranks[rank][0], div, palette.copy);
      acts("TP" + rank + " 模型 forward", "s_ns + layout_ms → e_ns", div, (a) => a.ranks[rank][1], null);
      raw("ahead" + rank, "TP" + rank + " 提前填充", "rank.ahead_start_ns → ahead_end_ns", "#8b66a3");
      acts(
        "TP" + rank + " 输出可用等待",
        "rank.e_ns → f_ns",
        (a) => a.ranks[rank][1],
        (a) => a.ranks[rank][5],
        palette.net,
      );
    }
    gaps();
  }
  if (active === "upload") {
    if (split) {
      raw(
        d.extra.progress ? "progress" : "rpc",
        "上传 / 进度 RPC",
        "ingress_batch / progress_rpc.start_ns → submitted_ns",
      );
      for (const [k, t] of [
        ["poll", "控制器轮询"],
        ["net_socket", "读取 socket"],
        ["net_unpack", "解包"],
        ["net_validate", "校验与 KV 登记"],
        ["net_control", "控制消息"],
      ])
        raw(k, t, k === "poll" ? "control_pass.start_ns → poll_end_ns" : "ingress_cpu.spans · " + k.slice(4));
      for (const [k, t] of [
        ["wire", "字节帧转视图"],
        ["pin", "锁页复制"],
        ["allocate", "设备缓冲分配"],
        ["h2d_submit", "提交 H2D"],
        ["broadcast_submit", "提交 TP 广播"],
        ["h2d", "上传流 H2D 事件"],
        ["broadcast", "上传流广播事件"],
      ])
        raw(
          "r" + rank + "_" + k,
          "TP" + rank + " " + t,
          "upload_ranks.ranks[" + rank + "] · " + k,
          k === "h2d" || k === "broadcast" ? palette.copy : palette.cpu,
        );
      const forward = d.actions
        .map((a, i) => {
          const v = a.ranks[rank];
          return [Math.min(v[1], v[0] + v[3]), v[1], i];
        })
        .sort((a, b) => a[0] - b[0]);
      push("TP" + rank + " 模型 forward", "本卡 rank.s_ns + layout_ms → e_ns", forward, "act", null);
      for (const [key, title] of [
        ["h2d", "H2D"],
        ["broadcast", "广播"],
      ]) {
        const laneKey = "r" + rank + "_" + key,
          uploads = d.extra[laneKey] || [],
          hits = [];
        let first = 0;
        for (const u of uploads) {
          while (first < forward.length && forward[first][1] <= u[0]) first++;
          for (let j = first; j < forward.length && forward[j][0] < u[1]; j++) {
            const run = forward[j],
              left = Math.max(u[0], run[0]),
              right = Math.min(u[1], run[1]);
            if (left < right) hits.push([left, right, run[2], u[2], u[3]]);
          }
        }
        push(
          "TP" + rank + " " + title + " ∩ 正向",
          "同一卡的上传流事件与 forward 包络取交",
          hits,
          "intersection",
          "#a44b64",
          { measured: uploads.length > 0 },
        );
      }
    }
    model();
  }
  if (active === "edge") {
    if (split) {
      raw("edge_prefix", "端卡前缀 RPC", "edge_batch.start_ns → end_ns", palette.net);
      raw("edge_tail", "端卡末层 RPC", "edge_batch.start_ns → end_ns", palette.net);
    }
    for (const [dir, title] of [
      ["upload", "链路上行分块"],
      ["download", "链路下行分块"],
    ])
      push(
        title,
        "link-chunks.jsonl · read_ns → write_ns",
        d.link_chunks.flatMap((c, i) => (c[1] === dir ? [[c[3], c[4], i]] : [])),
        "link",
        dir === "upload" ? palette.net : palette.copy,
      );
    push(
      "客户端全部输出",
      "result.json · received_ns",
      d.requests.flatMap((r, i) => r.received.map((t, j) => [t, t, i, j])),
      "tokens",
      "#4a729e",
    );
  }
  if (active === "queue") {
    const curve = (title, src, c, idx) =>
      push(
        title,
        src,
        c.map((v, i) => [v[0], c[i + 1]?.[0] ?? d.duration_ms, i, v[idx]]),
        "curve",
        palette.net,
      );
    if (split)
      d.cuts.forEach((cut, i) =>
        curve("切 " + cut + " 队长", "ready.enq_ns 至首次选入的 plan.pick_ns", d.queue, i + 1),
      );
    curve("未完成会话", "客户端提交及最后 token", d.client_pending, 1);
    model();
    gaps();
  }
  return list;
}
function setTracks() {
  if (!data.length) return;
  tracks = data.map(lanes);
  $("rank").disabled = !["device", "upload"].includes(active);
  $("tabs")
    .querySelectorAll("button")
    .forEach((b) => b.classList.toggle("active", b.dataset.tab === active));
  const side = +$("side").value;
  fill(
    $("track"),
    tracks[side].map((l, i) => [String(i), l.title + " · " + l.events.length]),
    "0",
  );
  $("eventno").value = 1;
  chosen = null;
  $("detail").innerHTML =
    active === "device"
      ? "选择一个云段，查看该批每个 rank 的行映射、元数据提交和准备流实测用时。"
      : "点击色块可查看原始起止时间、请求或批次。密集处拖选放大，或按轨道与事件序号定位。";
  draw();
}
const L = 114,
  R = 10,
  H = 26,
  TOP = 31;
function graph(canvas, series, lo, hi, end, onColor, unit) {
  const w = canvas.getBoundingClientRect().width;
  if (!w) return;
  const h = TOP + series.length * H + 6,
    ratio = window.devicePixelRatio || 1;
  canvas.style.height = h + "px";
  canvas.width = Math.round(w * ratio);
  canvas.height = Math.round(h * ratio);
  const c = canvas.getContext("2d");
  c.scale(ratio, ratio);
  c.font = "12px Consolas, 'Microsoft YaHei', sans-serif";
  const plot = w - L - R,
    X = (v) => L + ((v - lo) * plot) / (hi - lo);
  c.fillStyle = "#fff";
  c.fillRect(0, 0, w, h);
  for (let i = 0; i < series.length; i++) {
    const y = TOP + i * H;
    c.fillStyle = i % 2 ? "#f4f7f9" : "#fff";
    c.fillRect(0, y, w, H);
    c.fillStyle = "#253d4d";
    c.fillText(series[i].title, 7, y + 17, L - 11);
  }
  if (end < hi) {
    const x = Math.max(L, X(end));
    c.fillStyle = "#e1e6eb";
    c.fillRect(x, TOP, Math.max(0, w - R - x), h - TOP);
  }
  const ticks = Math.max(2, Math.floor(plot / 85)),
    raw = (hi - lo) / ticks,
    mag = 10 ** Math.floor(Math.log10(raw)),
    step = ([1, 2, 5, 10].find((s) => s * mag >= raw) || 10) * mag;
  for (let i = Math.ceil(lo / step); i * step <= hi + step * 1e-8; i++) {
    const t = i * step,
      x = X(t);
    c.strokeStyle = "#dbe4e8";
    c.beginPath();
    c.moveTo(x, TOP);
    c.lineTo(x, h);
    c.stroke();
    c.fillStyle = "#435d6e";
    let v = unit === "ms" && hi - lo >= 4000 ? t / 1000 : t;
    const suffix = unit === "ms" && hi - lo >= 4000 ? "s" : unit;
    c.fillText(Number(v.toFixed(4)) + " " + suffix, Math.min(w - 49, Math.max(L, x - 10)), 18);
  }
  c.save();
  c.beginPath();
  c.rect(L, TOP, plot, h - TOP);
  c.clip();
  series.forEach((s, i) => {
    const y = TOP + i * H,
      rows = s.events;
    if (!rows.length) {
      c.fillStyle = "#6b7d89";
      c.fillText(s.measured ? "实测交集为零" : "此轮无可定位记录", L + 6, y + 17);
      return;
    }
    if (s.kind === "curve" && s.max == null)
      s.max = Math.max(
        1,
        rows.reduce((m, r) => Math.max(m, r[3]), 0),
      );
    for (let j = 0; j < rows.length; j++) {
      const e = rows[j];
      if (e[0] > hi) break;
      if (e[1] < lo) continue;
      const x = Math.max(L, X(e[0])),
        width = Math.max(0.95, Math.min(w - R, X(e[1])) - x);
      c.fillStyle = onColor(s, e);
      c.globalAlpha = e[1] > e[0] ? Math.max(0.14, Math.min(1, ((e[1] - e[0]) * plot) / (hi - lo))) : 0.8;
      if (s.kind === "curve") {
        const height = 1 + (17 * e[3]) / s.max;
        c.fillRect(x, y + 22 - height, width, height);
      } else {
        c.fillRect(x, y + 6, width, 14);
        if (width > 40 && s.kind === "act") {
          c.fillStyle = "white";
          c.fillText(s.short?.(e) || "", x + 3, y + 17, width - 5);
        }
      }
    }
    c.globalAlpha = 1;
    if (chosen && chosen.canvas === canvas && chosen.lane === i && rows[chosen.at]) {
      const v = rows[chosen.at];
      c.strokeStyle = "#ca4328";
      c.lineWidth = 2;
      c.strokeRect(X(v[0]) - 1, y + 3, Math.max(3, X(v[1]) - X(v[0]) + 2), 20);
      c.lineWidth = 1;
    }
  });
  c.restore();
}
function draw() {
  if (!data.length) return;
  for (let i = 0; i < 2; i++) {
    const d = data[i];
    for (const l of tracks[i])
      if (l.kind === "act") l.short = (e) => d.actions[e[2]].stage + " · " + d.actions[e[2]].members.length;
    graph(
      $(i ? "right" : "left"),
      tracks[i],
      ...windowMs,
      d.duration_ms,
      (s, e) => s.color || palette[d.actions[e[2]]?.stage] || palette.cpu,
      "ms",
    );
  }
  $("range").textContent = fmt(windowMs[0], 3) + " – " + fmt(windowMs[1], 3) + " ms";
  if ($("coverage").open) coverageTable();
  const travel = maximum - (windowMs[1] - windowMs[0]);
  $("pan").disabled = travel < 0.00001;
  $("pan").value = travel > 0 ? (1000 * windowMs[0]) / travel : 0;
}
function bounds(lo, hi, max, min) {
  const width = Math.min(max, Math.max(min, hi - lo));
  const l = Math.max(0, Math.min(max - width, (lo + hi - width) / 2));
  return [l, l + width];
}
function zoom(l, r) {
  windowMs = bounds(l, r, maximum, 0.0005);
  draw();
}
function center(a, b, pad) {
  const p = Math.max(pad, (b - a) * 0.23);
  zoom(a - p, b + p);
}
function pointer(canvas, getSeries, getWindow, select, zoomTo) {
  let start = null;
  canvas.addEventListener("pointerdown", (e) => {
    start = e.clientX;
    canvas.setPointerCapture(e.pointerId);
  });
  canvas.addEventListener("pointercancel", () => {
    start = null;
  });
  canvas.addEventListener("pointerup", (e) => {
    if (start === null) return;
    const rect = canvas.getBoundingClientRect(),
      [lo, hi] = getWindow(),
      x = e.clientX - rect.left,
      prev = start - rect.left;
    start = null;
    const time = (p) => lo + (hi - lo) * Math.max(0, Math.min(1, (p - L) / (rect.width - L - R)));
    if (Math.abs(x - prev) > 5 && Math.max(x, prev) > L) {
      zoomTo(Math.min(time(x), time(prev)), Math.max(time(x), time(prev)));
      return;
    }
    const lane = Math.floor((e.clientY - rect.top - TOP) / H),
      s = getSeries()[lane];
    if (!s || !s.events.length || x < L) return;
    const t = time(x),
      tol = ((hi - lo) * 4) / (rect.width - L - R);
    let idx = -1,
      best = Infinity;
    s.events.some((r, i) => {
      if (r[0] > t + tol) return true;
      const dist = Math.max(r[0] - t, t - r[1], 0);
      if (dist <= tol && dist < best) {
        idx = i;
        best = dist;
      }
      return false;
    });
    if (idx >= 0) select(lane, idx);
  });
}
