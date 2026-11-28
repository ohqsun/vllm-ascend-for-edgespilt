"use strict";
let hwSeries = [];
function drawHW() {
  if (hw) graph($("hwplot"), hwSeries, ...hwRange, hw.span / 1000, (s) => s.color, "µs");
}
function zoomHW(l, r) {
  hwRange = bounds(l, r, hw.span / 1000, 0.002);
  drawHW();
}
function inspectHW(lane, i, focus) {
  const key = ["dma", "kernels", "hits"][lane],
    v = hw[key][i];
  if (!v) return;
  const [l, r] = v,
    raw = (t) => String(BigInt(hw.origin) + BigInt(t));
  let h =
    "<strong>" +
    ["激活 DMA", "模型算子", "DMA 与算子真实交叠"][lane] +
    "</strong>　" +
    num((r - l) / 1000, 3) +
    " µs　·　采样内 " +
    num(l / 1000, 3) +
    " → " +
    num(r / 1000, 3) +
    " µs";
  if (lane < 2) h += "<p>" + esc(v[2]) + " · traceEvents[" + v[3] + "]</p>";
  else {
    const d = hw.dma[v[2]],
      k = hw.kernels[v[3]];
    h += "<p>" + esc(d[2]) + " × " + esc(k[2]) + "　·　traceEvents[" + d[3] + "] / [" + k[3] + "]</p>";
    hwHit = i;
  }
  if (lane === 0) hwCopy = i;
  $("hwdetail").innerHTML =
    h + "<p>" + esc(hw.source) + " · 原始设备时间 " + raw(l) + " → " + raw(r) + " ns</p>";
  if (focus) {
    const margin = Math.max(7, (r - l) / 1000);
    zoomHW(l / 1000 - margin, r / 1000 + margin);
  } else drawHW();
}
async function changeHW() {
  const gen = ++hwGen;
  hwKey = $("hwcase").value;
  try {
    const item = await load("hw-" + hwKey);
    if (gen !== hwGen) return;
    hw = item;
    hwHit = hwCopy = -1;
    hwSeries = [
      ["dma", "上传流 " + hw.streams.upload, palette.copy],
      ["kernels", "计算流 " + hw.streams.compute, palette.rank],
      ["hits", "真实交叠", "#ab4e59"],
    ].map(([k, title, color]) => ({
      title,
      kind: "hw",
      color,
      events: hw[k].map((v, i) => [v[0] / 1000, v[1] / 1000, i]),
    }));
    const unique = new Set(hw.hits.map((h) => h[2])).size;
    $("hwstat").innerHTML =
      "<span><b>" +
      hw.dma.length +
      "</b> 次 DMA</span><span><b>" +
      unique +
      "</b> 次与模型交叠</span><span><b>" +
      num(hw.overlap, 2) +
      "</b> / " +
      num(hw.total, 2) +
      " µs 上传时间</span><span><b>" +
      num((100 * hw.overlap) / hw.total, 2) +
      "%</b> 实际交叠</span>";
    $("hwhit").disabled = !hw.hits.length;
    inspectHW(hw.hits.length ? 2 : 0, 0, true);
  } catch (e) {
    $("hwdetail").textContent = e.message;
  }
}
function phaseTable() {
  const stages = ["A1", "A2", "A3", "B", "forward", "sample"];
  const metrics = (d, stage) => {
    const a = d.actions.filter((v) => v.stage === stage),
      p = a.filter((v) => v.phase === "decode");
    if (!a.length) return null;
    const sum = (set, fn) => set.reduce((v, u) => v + fn(u), 0);
    return [
      a.length,
      sum(a, (x) => x.end - x.start) / 1000,
      p.length ? sum(p, (x) => x.members.length) / p.length : null,
      d.backend === "fixed-ab" ? sum(a, (x) => x.freeze - x.prep) : null,
      d.backend === "fixed-ab" ? sum(a, (x) => x.submit - x.freeze) : null,
      d.backend === "fixed-ab" ? sum(a, (x) => Math.max(...x.ranks.map((v) => v[3]))) : null,
    ];
  };
  const paired = (a, b, i, n) => num(a?.[i], n) + " / " + num(b?.[i], n);
  const body = stages.flatMap((s) => {
    const [a, b] = data.map((d) => metrics(d, s));
    return a || b ? [[s, ...[0, 3, 2, 2, 2, 2].map((n, i) => paired(a, b, i, n))]] : [];
  });
  $("stages").innerHTML = table(
    ["段", "动作数", "累计云段 s", "纯 decode 人/批", "选人冻结 ms", "准备 KV 表 ms", "激活拼接 ms"],
    body,
  );
}
function meanTable() {
  const order = ["ubase", "notify", "joint", "jointahead", "pbase", "reuse", "ahead", "native48", "native64"];
  const sets = order.flatMap((k) => {
    const rr = rows.filter((r) => r.group === k);
    return ["pbase", "ahead"].includes(k) ? [rr.filter((r) => !r.block), rr.filter((r) => r.block)] : [rr];
  });
  $("tbody").innerHTML = sets
    .map((set) => {
      const first = set[0],
        mean = (k) => (first[k] == null ? null : set.reduce((a, r) => a + r[k], 0) / set.length);
      const title =
        groups.get(first.group)[1] +
        (["pbase", "ahead"].includes(first.group) ? (first.block ? " · 复测" : " · 首次") : "");
      return (
        '<tr><td><button data-run="' +
        first.key +
        '">' +
        esc(title) +
        "</button></td><td>" +
        set.length +
        "</td>" +
        ["cloud", "gap", "wall", "meta", "itl"]
          .map((k, i) => {
            const m = mean(k);
            return "<td>" + num(m == null ? null : m / (i < 3 ? 1000 : 1), i === 4 ? 2 : 3) + "</td>";
          })
          .join("") +
        "</tr>"
      );
    })
    .join("");
}
function boundaryTable() {
  const stats = data.map((d) => {
    const buckets = new Map();
    for (const g of d.gaps) {
      if (g.kind !== "internal") continue;
      const a = d.actions[g.left],
        b = d.actions[g.right],
        key = a.cycle === b.cycle ? a.stage + " → " + b.stage : "跨周期";
      if (!buckets.has(key)) buckets.set(key, []);
      buckets.get(key).push(g.end - g.start);
    }
    return buckets;
  });
  const keys = new Set([
    "A1 → A2",
    "A2 → A3",
    "A3 → B",
    ...stats.flatMap((s) => [...s.keys()].filter((k) => k !== "跨周期")),
    "跨周期",
  ]);
  const output = [...keys].map((k) => {
    const vals = stats.map((s, idx) => {
      const arr = s.get(k) || [];
      if (!arr.length)
        return data[idx].backend === "fixed-ab" && (k.startsWith("A") || k === "跨周期")
          ? [0, 0, null, null]
          : [];
      arr.sort((a, b) => a - b);
      return [
        arr.length,
        arr.reduce((a, b) => a + b, 0) / 1000,
        arr[Math.ceil(arr.length * 0.5) - 1],
        arr[Math.ceil(arr.length * 0.95) - 1],
      ];
    });
    return [k, ...[0, 3, 3, 3].map((n, i) => num(vals[0][i], n) + " / " + num(vals[1][i], n))];
  });
  $("boundaries").innerHTML = table(["相邻云段", "正空档数", "累计 s", "P50 ms", "P95 ms"], output);
}
function coverageTable() {
  if (!tracks.length) return;
  const values = tracks.map(
    (side) =>
      new Map(
        side.map((l) => {
          if (!l.events.length) return [l.title, l.measured ? [0, 0] : [null, null]];
          const [lo, hi] = windowMs;
          const ev = l.events.filter((e) => e[0] <= hi && e[1] >= lo && (l.kind !== "curve" || e[3] > 0));
          return [l.title, [ev.length, intersection(ev, lo, hi)]];
        }),
      ),
  );
  const keys = new Set(values.flatMap((s) => [...s.keys()]));
  $("coveragebody").innerHTML = table(
    ["当前资源轨道", "实验事件数", "实验覆盖 ms", "对照事件数", "对照覆盖 ms"],
    [...keys].map((k) => [
      k,
      ...values.flatMap((s) => {
        const [n, ms] = s.get(k) || [];
        return [num(n, 0), num(ms, 3)];
      }),
    ]),
  );
}

function ingressTables() {
  const evidence = study.ingress;
  const labels = {
    poll: "轮询 socket",
    socket: "读取消息帧",
    unpack: "解包",
    validate: "校验输入与登记 KV",
    control: "处理控制消息",
    upload_rpc: "阻塞式上传 RPC",
    other: "循环、记录与其他控制工作",
    before_worker: "控制器发起至关键 rank 开始",
    after_worker: "关键 rank 完成提交至 RPC 返回",
    worker_setup: "进入处理至首个记录的操作",
    worker_publish: "最后操作至就绪事件登记完成",
    between_ops: "同一输入的相邻操作间隔",
    wire: "字节帧拼接、转视图",
    pin: "复制至锁页主机内存",
    h2d_submit: "主机提交 H2D",
    broadcast_submit: "主机发起 TP 广播",
    between_inputs: "同条命令内的输入间隔",
    allocate: "非根 rank 分配设备输入",
    worker_other: "未覆盖余量",
  };
  for (const [id, key] of [
    ["ingressparts", "recv"],
    ["rpcparts", "rpc"],
  ]) {
    const total = evidence[key + "_total"];
    $(id).innerHTML = table(
      ["主机诊断 R1", "空档内耗时 s", "占该区间"],
      [
        ...Object.entries(evidence[key]).map(([k, v]) => [
          labels[k] || esc(k),
          num(v, 4),
          num((100 * v) / total, 1) + "%",
        ]),
        ["合计", num(total, 4), "100%"],
      ],
    );
  }
  const h = evidence.historical;
  $("historynote").textContent =
    "原版首次三轮的收包流程平均 " +
    num(h.before_recv_s, 4) +
    " s，其中上传 RPC 占 " +
    num(h.before_upload_rpc_s, 4) +
    " s。下表使用另一次带主机打点的原版实测，其收包流程为 " +
    num(evidence.recv_total, 4) +
    " s。";
  $("hostjump").onclick = () => {
    active = "upload";
    setCase("hosttrace", evidence.host_key);
    $("explore").scrollIntoView();
  };
}

function setup() {
  fill(
    $("case"),
    study.groups.map((g) => [g[0], g[1]]),
    "notify",
  );
  fill($("ref"), [["auto", "配对参照（默认）"], ...study.groups.map((g) => [g[0], g[1]])], "auto");
  Object.entries(names).forEach(([id, name]) => {
    const b = document.createElement("button");
    b.dataset.tab = id;
    b.textContent = name;
    $("tabs").append(b);
  });
  $("case").onchange = (e) => setCase(e.target.value);
  $("round").onchange = () => {
    setRef();
    refresh();
  };
  $("ref").onchange = () => {
    setRef();
    refresh();
  };
  $("refround").onchange = refresh;
  document.querySelectorAll("[data-case]").forEach(
    (b) =>
      (b.onclick = () => {
        if (b.dataset.case === "threadtrace") active = "upload";
        setCase(b.dataset.case);
      }),
  );
  $("tabs").onclick = (e) => {
    if (e.target.dataset.tab) {
      active = e.target.dataset.tab;
      setTracks();
    }
  };
  $("rank").onchange = setTracks;
  $("side").onchange = setTracks;
  $("track").onchange = () => {
    $("eventno").value = 1;
    $("eventno").max = Math.max(1, tracks[+$("side").value][+$("track").value].events.length);
  };
  $("find").onclick = () => {
    if (!tracks.length) return;
    const side = +$("side").value,
      l = +$("track").value,
      events = tracks[side][l].events;
    if (events.length)
      pickEvent(
        side,
        l,
        Math.max(0, Math.min(events.length - 1, Math.round(+$("eventno").value || 1) - 1)),
        true,
      );
    else $("detail").textContent = "此轨道在选定回放中没有起止时间记录。";
  };
  ["left", "right"].forEach((id, i) =>
    pointer(
      $(id),
      () => tracks[i] || [],
      () => windowMs,
      (l, k) => pickEvent(i, l, k),
      zoom,
    ),
  );
  const travel = (factor, shift = 0) => {
    const w = windowMs[1] - windowMs[0],
      c = (windowMs[0] + windowMs[1]) / 2 + w * shift;
    zoom(c - (w * factor) / 2, c + (w * factor) / 2);
  };
  $("reset").onclick = () => zoom(0, maximum);
  $("plus").onclick = () => travel(0.5);
  $("minus").onclick = () => travel(2);
  $("back").onclick = () => travel(1, -0.65);
  $("next").onclick = () => travel(1, 0.65);
  $("pan").oninput = () => {
    const w = windowMs[1] - windowMs[0],
      l = ((maximum - w) * +$("pan").value) / 1000;
    zoom(l, l + w);
  };
  $("prefill").onclick = () => {
    if (data.length) zoom(0, Math.max(...data.flatMap((d) => d.requests.map((r) => r.received[0]))) * 1.025);
  };
  $("batch").onclick = () => {
    if (!data.length) return;
    const d = data[0],
      pool = d.actions;
    let i = pool.findIndex((a) => a.phase === "decode" && a.inherited > 0 && a.inherited < a.members.length);
    if (i < 0) i = pool.findIndex((a) => a.phase === "decode");
    if (i >= 0) showAction(0, i);
  };
  $("gap").onclick = () => {
    if (!data.length) return;
    const d = data[0];
    let gaps = d.gaps.filter(
      (g) => g.kind === "internal" && d.actions[g.left].cycle === d.actions[g.right].cycle,
    );
    if (!gaps.length) {
      $("detail").textContent = "此轮没有记录同一周期相邻层段的空档。";
      return;
    }
    const g = gaps.reduce((a, b) => (a.end - a.start > b.end - b.start ? a : b));
    active = "cpu";
    setTracks();
    const l = tracks[0].findIndex((s) => s.kind === "gap");
    pickEvent(
      0,
      l,
      tracks[0][l].events.findIndex((e) => d.gaps[e[2]] === g),
      true,
    );
  };
  $("detail").onclick = (e) => {
    const side = +$("side").value,
      t = e.target.dataset;
    if (t.member) openMember(side, ...t.member.split(",").map(Number));
    if (t.output) openOutput(side, ...t.output.split(",").map(Number));
    if (t.action != null) showAction(side, +t.action);
  };
  $("reqside").onchange = initReq;
  $("req").onchange = () => {
    $("token").value = 1;
    showPath();
  };
  $("token").onchange = showPath;
  $("reqzoom").onclick = () => {
    if (pathFocus) {
      center(...pathFocus, 0.7);
      $("explore").scrollIntoView();
    }
  };
  $("slow").onclick = () => {
    if (!data.length) return;
    let best = [-1, 0, 1];
    data[0].requests.forEach((r, i) =>
      r.received.slice(1).forEach((v, j) => {
        if (v - r.received[j] > best[0]) best = [v - r.received[j], i, j + 2];
      }),
    );
    openOutput(0, best[1], best[2]);
  };
  $("path").onclick = (e) => {
    if (e.target.dataset.action != null) {
      showAction(+$("reqside").value, +e.target.dataset.action);
      $("explore").scrollIntoView();
    }
  };
  $("tbody").onclick = (e) => {
    if (e.target.dataset.run) {
      const r = rows.find((r) => r.key === e.target.dataset.run);
      setCase(r.group, r.key);
      $("explore").scrollIntoView();
    }
  };
  const hwScale = (f) => {
    if (!hw) return;
    const c = (hwRange[0] + hwRange[1]) / 2,
      w = (hwRange[1] - hwRange[0]) * f;
    zoomHW(c - w / 2, c + w / 2);
  };
  $("hwcase").onchange = changeHW;
  $("hwfull").onclick = () => hw && zoomHW(0, hw.span / 1000);
  $("hwhit").onclick = () => hw && hw.hits.length && inspectHW(2, (hwHit + 1) % hw.hits.length, true);
  $("hwcopy").onclick = () => hw && inspectHW(0, (hwCopy + 1) % hw.dma.length, true);
  $("hwminus").onclick = () => hwScale(2);
  $("hwplus").onclick = () => hwScale(0.5);
  pointer(
    $("hwplot"),
    () => hwSeries,
    () => hwRange,
    (l, i) => inspectHW(l, i, false),
    zoomHW,
  );
  let scheduled = false;
  window.addEventListener("resize", () => {
    if (!scheduled) {
      scheduled = true;
      requestAnimationFrame(() => {
        scheduled = false;
        draw();
        drawHW();
      });
    }
  });
  $("coverage").ontoggle = () => {
    if ($("coverage").open) coverageTable();
  };
  ingressTables();
  meanTable();
  setCase("notify");
  changeHW();
}
setup();
