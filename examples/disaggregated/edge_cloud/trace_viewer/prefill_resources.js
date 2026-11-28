/* SPDX-License-Identifier: Apache-2.0 */
"use strict";
window.PrefillResources = function ({ study, names, useRow, held, openTrace, download }) {
  const { Timeline, collect, intervalLane, colors, cutColors } = window.TraceTimeline;
  const by = (id) => document.getElementById(id);
  const $ = (suffix) => by("res-" + suffix);
  const num = (n, digits = 3) => n.toLocaleString("zh-CN", { maximumFractionDigits: digits });
  const at = (ms) => num(ms, 6) + " ms";
  const seconds = (ms) => num(ms / 1000, 3) + " s";
  const node = (tag, text) => {
    const element = document.createElement(tag);
    element.textContent = text;
    return element;
  };
  const comparison = study.resourceComparison;
  const roles = { primary: "当前条件", reference: comparison ? "对照条件" : "原生对照" };
  const nativeCases = comparison?.choices ?? study.order.filter((c) => study.cases[c].effective_chunk == null);
  const id = (row) => row.run ?? row.source + "/r" + row.round;
  const roundLabel = (row) => row.label ?? "R" + row.round;
  const runLabel = (row) => names[row.condition] + " · " + roundLabel(row) + (held(row) ? "（保留）" : "");
  const phaseNames = { prefill: "纯 prefill", decode: "纯 decode", mixed: "混合批" };
  const cpu = "#976245",
    tables = "#aa7830",
    input = "#83669b";
  const nativeMatch = comparison?.match ?? {
    baseline: "native-192",
    restore: "native-192",
    compact48: "native-compact",
    wide24: "native1024",
    half64: "native1024",
    full128: "native1024",
    "native-192": "native-compact",
    "native-compact": "native-192",
    native1024: "native64",
    native64: "native1024",
  };

  function extraLanes(d, ranks, wire) {
    const client = [
      ["客户端 · 提交请求", "submit", (r) => r.submitted],
      ["客户端 · 首 token", "first", (r) => r.received[0]],
      ["客户端 · 末 token", "last", (r) => r.received.at(-1)],
    ].map(([label, kind, time]) =>
      intervalLane(
        label,
        d.requests.map((r, ri) => ({ s: time(r), e: time(r), kind, ri })),
        "points",
      ),
    );
    const hosts = [];
    if (d.backend === "fixed-ab") {
      hosts.push(
        intervalLane(
          "云 CPU · 输入 RPC",
          d.input_calls.map(([s, e], idx) => ({ s, e, idx, kind: "input", color: input })),
          "span",
        ),
      );
      hosts.push(
        intervalLane(
          "云 CPU · 选批",
          d.actions.map((a, idx) => ({
            s: a.prep,
            e: a.freeze,
            kind: "prep",
            idx,
            phase: a.phase,
            color: cpu,
          })),
          "span",
        ),
      );
      hosts.push(
        intervalLane(
          "云 CPU · 准备 KV 表",
          d.actions.map((a, idx) => ({
            s: a.freeze,
            e: a.submit,
            kind: "tables",
            idx,
            phase: a.phase,
            color: tables,
          })),
          "span",
        ),
      );
    } else {
      hosts.push({
        type: "missing",
        title: "云 CPU · 调度",
        height: 25,
        description: "未采集调度起止",
      });
    }
    return [...client, ...collect(d, ranks, wire, hosts)];
  }

  let pair = null,
    indices = {},
    selection = null,
    ticket = 0;
  const cache = new Map();
  const tl = new Timeline(
    inspect,
    (lo, hi) => {
      $("range").textContent = seconds(lo) + " – " + seconds(hi);
      const travel = Math.max(0, tl.max - hi + lo);
      $("pan").disabled = travel < 0.000001;
      $("pan").value = travel > 0 ? Math.round((lo / travel) * 1000) : 0;
    },
    {
      collect: extraLanes,
      title: (d, role) => roles[role] + "  /  " + runLabel(study.rows[indices[role]]),
      shadeOutside: true,
    },
  );

  function read(index) {
    if (cache.has(index)) return cache.get(index);
    const row = study.rows[index];
    const task = (async () => {
      if (!window.DecompressionStream)
        throw Error("打开全轮数据需要支持 gzip 解压的浏览器。请使用新版 Edge、Chrome、Firefox 或 Safari。");
      const binary = atob(by("resource-" + index).textContent);
      const bytes = Uint8Array.from(binary, (char) => char.charCodeAt(0));
      const stream = new Blob([bytes]).stream().pipeThrough(new DecompressionStream("gzip"));
      const d = await new Response(stream).json();
      if (d.run !== id(row) || d.trace_sha256 !== (row.sha256 ?? study.proof.trace_sha256))
        throw Error("泳道数据与运行索引不一致");
      return d;
    })();
    cache.set(index, task);
    task.catch(() => {
      if (cache.get(index) === task) cache.delete(index);
    });
    return task;
  }

  function listRounds(round) {
    const condition = $("case").value;
    $("round").replaceChildren(
      ...study.rows
        .filter((r) => r.condition === condition)
        .map((r) => new Option(roundLabel(r) + " · " + (r.condition === "native" ? "历史" : held(r) ? "保留" : "入选"), r.round)),
    );
    $("round").value = String(round);
    if ($("round").selectedIndex < 0) $("round").selectedIndex = 0;
    for (const option of $("native").options) option.disabled = option.value === condition;
    if ($("native").value === condition) $("native").value = "auto";
  }

  function comparisonText(a, b) {
    if (!b) return "正在查看当前条件的单轮实测。";
    if (comparison) {
      const native = [a, b].find((row) => row.condition === "native");
      return native ? comparison.nativeNote + " 当前历史回放为 " + roundLabel(native) + "。" : comparison.note;
    }
    let criterion;
    if (a.condition.startsWith("native")) criterion = "两组原生的 token / 序列上限见配置名";
    else if (b.condition === "native64") criterion = "原生 64 序列对齐分段的 64 个驻留会话";
    else if (b.condition === nativeMatch[a.condition])
      criterion = "原生单批 token 与序列上限对齐该分段配置的 B 段";
    else criterion = "手动选取原生配置，单批上限见配置名";
    return criterion + "。两轮使用相同的 64 条请求轨迹。";
  }

  async function refresh() {
    const generation = ++ticket;
    const chosen = $("case").value,
      round = Number($("round").value),
      ref = $("native").value;
    const refName = ref === "auto" ? nativeMatch[chosen] : ref;
    const next = { primary: useRow(chosen, round) };
    if (refName && refName !== chosen) next.reference = useRow(refName, round);
    for (const key of cache.keys()) if (!Object.values(next).includes(key)) cache.delete(key);
    pair = null;
    tl.pair = null;
    selection = null;
    $("facts").replaceChildren();
    $("track").replaceChildren();
    $("detail").replaceChildren();
    $("range").textContent = "";
    $("chosen").hidden = true;
    $("status").textContent = "正在读取本地回放…";
    $("match").textContent = comparisonText(study.rows[next.primary], study.rows[next.reference]);
    const board = by("tracks").parentElement;
    board.style.visibility = "hidden";
    try {
      const entries = await Promise.all(
        Object.entries(next).map(async ([role, index]) => [role, await read(index)]),
      );
      if (generation !== ticket) return;
      indices = next;
      pair = Object.fromEntries(entries);
      board.style.visibility = "";
      setTracks(true);
      for (const [role, d] of entries) {
        const box = node("article", ""),
          dl = node("dl", "");
        box.append(node("h3", roles[role] + " · " + runLabel(study.rows[next[role]])), dl);
        for (const [name, value] of [
          ["整轮墙钟", d.duration_ms],
          ["累计云时间", d.summary.cloud_ms],
          ["云覆盖并集", d.summary.busy_union_ms],
          ["云内部空档", d.summary.internal_gap_ms],
          ["TTFT P95", d.summary.ttft_ms.p95],
        ]) {
          const field = node("div", "");
          field.append(node("dt", name), node("dd", seconds(value)));
          dl.append(field);
        }
        $("facts").append(box);
      }
      $("status").textContent = entries
        .map(([role, d]) => roles[role] + " " + num(d.actions.length) + " 个云动作")
        .join(" · ");
      $("ref-gap").disabled = !pair.reference;
      $("detail").append(
        node("h3", "查看实测事件"),
        node("p", "点击泳道里的色块或客户端刻线，或选择一条轨道逐条查看。概览支持拖选时间窗。"),
      );
    } catch (error) {
      if (generation === ticket) {
        board.style.visibility = "hidden";
        $("status").textContent = String(error.message || error);
      }
    }
  }

  function setTracks(reset) {
    if (!pair) return;
    tl.ranks = $("ranks").checked;
    tl.wire = $("wire").checked;
    tl.phase = $("phase").value;
    if (reset) tl.setPair(pair, "both");
    else tl.setView("both");
    selection = null;
    tl.selection = null;
    const groups = {};
    tl.lanes.forEach((lane, index) => {
      if (lane.type === "header") return;
      const group = (groups[lane.backend] ||= document.createElement("optgroup"));
      group.label = roles[lane.backend] + " · " + runLabel(study.rows[indices[lane.backend]]);
      group.append(new Option(lane.title, String(index)));
    });
    $("track").replaceChildren(...Object.values(groups));
    $("prev").disabled = $("next").disabled = false;
    const key = [];
    if (Object.values(pair).some((d) => d.backend === "fixed-ab")) {
      key.push(
        [input, "输入 RPC"],
        [cpu, "CPU 选批"],
        [tables, "KV 表"],
        [colors.prefix, "端前缀"],
        [colors.tail, "端末层"],
      );
      const layouts = Object.values(pair).filter((d) => d.backend === "fixed-ab");
      const cuts = [...new Set(layouts.flatMap((d) => d.cuts))].sort((a, b) => a - b);
      const stages = new Set(layouts.flatMap((d) => d.actions.map((a) => a.stage)));
      for (const s of ["A1", "A2", "A3", "B"]) if (stages.has(s)) key.push([colors[s], s]);
      cuts.forEach((cut, i) => key.push([cutColors[i], "队列 c=" + cut]));
    }
    if (Object.values(pair).some((d) => d.backend === "native"))
      key.push([colors.forward, "forward"], [colors.sample, "sample"]);
    if (tl.wire) key.push([colors.upload, "TCP 上行"], [colors.download, "TCP 下行"]);
    key.push([colors.gap, "云内部空档"], ["#225cb3", "客户端打点"], ["#dce2e4", "观测窗外"]);
    $("key").replaceChildren(
      ...key.map(([color, label]) => {
        const text = node("span", ""),
          mark = node("i", "");
        mark.style.background = color;
        text.append(mark, document.createTextNode(label));
        return text;
      }),
    );
  }

  function cloudName(a) {
    return a.stage + " · 批 " + a.cycle;
  }
  function inspect(e, role, title) {
    if (!pair) return;
    const d = pair[role],
      row = study.rows[indices[role]],
      detail = $("detail");
    const laneIndex = tl.lanes.findIndex((l) => l.backend === role && l.title === title);
    const lane = tl.lanes[laneIndex];
    if (!lane) return;
    const list = lane.entries || lane.data || [];
    const i = e.kind === "curve" ? list.findIndex((p) => p[0] === (e.sampleTime ?? e.s)) : list.indexOf(e);
    selection = { lane, i };
    $("track").value = String(laneIndex);
    $("prev").disabled = i <= 0;
    $("next").disabled = i >= list.length - 1;
    const heading = node("h3", roles[role] + " · " + title);
    $("chosen").hidden = false;
    $("chosen").textContent = heading.textContent + (e.s == null ? "" : "　" + at(e.s)) + "　查看事件详情 ↓";
    detail.replaceChildren(heading);
    const line = (value) => detail.append(node("p", value));
    const file = (name) =>
      (row.archive ?? "raw/" + row.source + ".tar.gz") + " › " +
      (name === "edge.jsonl" ? "" : "trials/" + d.backend + "/" + d.trial + "/") +
      name;
    const absolute = (t) => (BigInt(d.origin_ns) + BigInt(Math.round(t * 1e6))).toString();
    if (e.s != null) {
      line(e.s === e.e ? "时点 " + at(e.s) : at(e.s) + " → " + at(e.e) + "　·　历时 " + at(e.e - e.s));
    }
    let source,
      members = [],
      inherited = null;
    if (["prep", "tables", "rank", "action"].includes(e.kind)) {
      const a = d.actions[e.idx];
      heading.append("　" + cloudName(a));
      line(
        phaseNames[a.phase] +
          " · " +
          a.tokens +
          " token · " +
          a.members.length +
          " 个成员" +
          (a.inherited == null
            ? ""
            : "（继承 " + a.inherited + "，补入 " + (a.members.length - a.inherited) + "）"),
      );
      members = a.members;
      inherited = a.inherited;
      if (e.kind === "prep") source = file("cloud.jsonl") + " · plan.prep_ns → freeze_ns";
      else if (e.kind === "tables")
        source = file("cloud.jsonl") + " · plan.freeze_ns → v_ns（调用 launch 之前）";
      else {
        const split = d.backend === "fixed-ab";
        const rs = e.kind === "rank" ? [e.rank] : a.ranks.map((_, rank) => rank);
        for (const rank of rs) {
          const r = a.ranks[rank];
          line("rank " + rank + "　" + at(r[0]) + " → " + at(r[1]) + "　·　校时误差界 " + num(r[2]) + " µs");
        }
        source = split
          ? file("cloud.jsonl") + " · completed.ranks[].s_ns / e_ns"
          : file(e.kind === "rank" ? "rank-" + e.rank + ".jsonl" : "rank-{0,1,2,3}.jsonl") +
            " · native_batch." +
            a.stage +
            "_start / " +
            a.stage +
            "_end";
      }
    } else if (e.kind === "edge_group") {
      const c = d.edge_calls[e.idx];
      members = c.members;
      line(phaseNames[c.phase] + " · " + c.tokens + " token · " + members.length + " 个成员共享一次端卡 RPC");
      source = file("edge.jsonl") + " · edge_batch / edge_" + c.method + " · start_ns → end_ns";
    } else if (e.kind === "input") {
      members = d.input_calls[e.idx][2].map((ri) => [ri, null]);
      line(members.length + " 条激活合入一次云主机输入 RPC。");
      const kind = d.input_calls[e.idx][3] || "ingress_batch";
      if (kind === "progress_rpc") line("本次调用还包括回收已完成的层段和查询各卡就绪状态。");
      source = file("cloud.jsonl") + " · " + kind + ".start_ns → submitted_ns";
    } else if (e.kind === "gap") {
      const g = d.gaps[e.idx];
      line(
        cloudName(d.actions[g.left]) +
          " → " +
          cloudName(d.actions[g.right]) +
          (g.ready_ms == null
            ? "。原生入口就绪队列未采集。"
            : "。其中至少一个入口有就绪工作的时间为 " + at(g.ready_ms) + "。"),
      );
      source =
        file(d.backend === "fixed-ab" ? "cloud.jsonl" : "rank-{0,1,2,3}.jsonl") + " · 相邻 TP 组执行覆盖边界";
    } else if (e.kind === "link") {
      const [connection, dir, bytes] = d.link_chunks[e.idx];
      line(
        "连接 " + connection + " · " + (dir === "upload" ? "上行" : "下行") + " · " + num(bytes) + " 字节",
      );
      source = file("link-chunks.jsonl") + " · read_ns → write_ns";
    } else if (["submit", "first", "last"].includes(e.kind)) {
      const r = d.requests[e.ri];
      members = [[e.ri, null]];
      const placement = d.backend === "native" ? "原生完整模型" : "切分点 " + r.cut;
      line(r.id + " · " + placement + " · " + r.received.length + " 个输出");
      source =
        file("result.json") +
        " · requests[]." +
        { submit: "submitted_ns", first: "received_ns[0]", last: "received_ns[-1]" }[e.kind];
    } else if (e.kind === "curve") {
      line(e.description + "　·　" + e.point.join(" / "));
      if (e.sampleTime != null) line("最近一次计数变化 " + at(e.sampleTime));
      const files = title.includes("在途")
        ? "result.json"
        : title.includes("云入口")
          ? "cloud.jsonl"
          : "edge.jsonl";
      source = file(files);
      if (title.includes("待云收包")) source += " ＋ " + file("cloud.jsonl");
    } else if (e.kind === "missing") {
      line(e.description + "。该轮可查客户端、代理与各云卡，调度器的 CPU 用时未知。");
    }
    if (source) {
      const p = node(
        "p",
        source + (e.kind === "curve" || e.s == null ? "" : " · 原始起点 ns " + absolute(e.s)),
      );
      p.className = "mono";
      detail.append(p);
    }
    if (members.length) {
      const box = document.createElement("details"),
        content = node("div", "");
      content.className = "members";
      box.append(node("summary", "成员与请求路径（" + members.length + "）"), content);
      for (const [pos, [ri, si]] of members.entries()) {
        const r = d.requests[ri];
        const b = node(
          "button",
          r.id +
            (si == null ? "" : " · 步 " + si) +
            (inherited == null ? "" : pos < inherited ? " · 继承" : " · 补入"),
        );
        b.title = "打开此请求的首 token 路径";
        b.onclick = () => openTrace(indices[role], r.id, null, true, d);
        content.append(b);
      }
      detail.append(box);
    }
  }

  function choose(lane, i, focus) {
    if (!lane) return;
    if (lane.type === "missing") {
      inspect({ kind: "missing", description: lane.description }, lane.backend, lane.title);
      return;
    }
    const list = lane.entries || lane.data,
      item = list[i];
    if (!item) return;
    const e =
      lane.type === "curve"
        ? {
            kind: "curve",
            s: item[0],
            e: item[0],
            sampleTime: item[0],
            point: item.slice(1),
            description: lane.description,
          }
        : item;
    tl.selection = { entry: e };
    inspect(e, lane.backend, lane.title);
    if (focus) tl.focus(e.s, e.e);
    else tl.redraw();
  }

  function browse(delta) {
    if (!pair) return;
    const lane = tl.lanes[Number($("track").value)];
    if (lane.type === "missing") {
      choose(lane, 0, false);
      return;
    }
    const list = lane.entries || lane.data;
    let i = selection?.lane === lane ? selection.i + delta : list.findIndex((e) => (e.e ?? e[0]) >= tl.lo);
    const dir = delta < 0 ? -1 : 1;
    while (i >= 0 && i < list.length && list[i].phase && tl.phase !== "all" && list[i].phase !== tl.phase)
      i += dir;
    if (i < 0 || i >= list.length || (delta === 0 && (list[i].s ?? list[i][0]) > tl.hi)) {
      if (delta === 0) {
        selection = null;
        $("chosen").hidden = true;
        $("detail").textContent = "该轨道在所选窗口和批阶段下没有记录。";
      }
      return;
    }
    choose(lane, i, delta !== 0);
  }

  function longest(role) {
    if (!pair?.[role]) return;
    const lane = tl.lanes.find((l) => l.backend === role && l.type === "gap");
    const best = lane.entries.reduce(
      (idx, e, i, a) => (idx < 0 || e.e - e.s > a[idx].e - a[idx].s ? i : idx),
      -1,
    );
    if (best >= 0) choose(lane, best, true);
    else {
      $("track").value = String(tl.lanes.indexOf(lane));
      selection = null;
      tl.selection = null;
      $("chosen").hidden = true;
      tl.redraw();
      $("prev").disabled = $("next").disabled = true;
      $("detail").replaceChildren(
        node("h3", roles[role] + " · 本轮没有云内部空档"),
        node(
          "p",
          "从第一个云动作开始到最后一个云动作结束，实测 TP4 组区间的并集连续。各 rank 的记录可以在各自泳道查看。",
        ),
      );
    }
  }

  study.order.forEach((c) => $("case").add(new Option(names[c], c)));
  $("case").value = comparison?.defaultCase ?? "full128";
  $("native").add(new Option(comparison ? "自动匹配同轮对照" : "自动匹配原生配置", "auto"));
  nativeCases.forEach((c) => $("native").add(new Option(names[c], c)));
  $("native").add(new Option("仅当前条件", ""));
  $("case").onchange = () => {
    listRounds($("round").value || 1);
    refresh();
  };
  $("round").onchange = $("native").onchange = refresh;
  for (const id of ["ranks", "wire", "phase"])
    $(id).onchange = () => {
      if (pair) {
        setTracks(false);
        browse(0);
      }
    };
  $("track").onchange = () => {
    selection = null;
    browse(0);
  };
  $("prev").onclick = () => browse(-1);
  $("next").onclick = () => browse(1);
  $("in").onclick = () => {
    if (pair) tl.zoom(0.5);
  };
  $("out").onclick = () => {
    if (pair) tl.zoom(2);
  };
  $("fit").onclick = () => {
    if (pair) tl.fit();
  };
  $("pan").oninput = () => {
    if (!pair) return;
    const w = tl.hi - tl.lo,
      l = ((tl.max - w) * Number($("pan").value)) / 1000;
    tl.range(l, l + w);
  };
  $("first").onclick = () => {
    if (pair)
      tl.range(0, Math.max(...Object.values(pair).flatMap((d) => d.requests.map((r) => r.received[0]))));
  };
  $("gap").onclick = () => longest("primary");
  $("cpu").onclick = () => {
    if (!pair) return;
    const lane = tl.lanes.find(
      (l) => l.backend === "primary" && (l.type === "missing" || l.entries?.[0]?.kind === "prep"),
    );
    if (!lane) return;
    if (lane.type === "missing") {
      choose(lane, 0, false);
      return;
    }
    const entries = lane.entries;
    const eligible = (e) => tl.phase === "all" || tl.phase === e.phase;
    const i = entries.reduce(
      (best, e, index) =>
        eligible(e) && (best < 0 || e.e - e.s > entries[best].e - entries[best].s) ? index : best,
      -1,
    );
    if (i >= 0) choose(lane, i, true);
    else {
      $("track").value = String(tl.lanes.indexOf(lane));
      selection = null;
      browse(0);
    }
  };
  $("ref-gap").onclick = () => longest("reference");
  $("cycle").onclick = () => {
    if (!pair) return;
    $("phase").value = "all";
    tl.phase = "all";
    const stage = pair.primary.backend === "fixed-ab" ? "B" : "forward";
    const lane = tl.lanes.find(
      (l) =>
        l.backend === "primary" &&
        l.entries?.some((e) => e.kind === "action" && pair.primary.actions[e.idx].stage === stage),
    );
    if (lane)
      choose(
        lane,
        lane.entries.findIndex((e) => e.phase === "decode"),
        true,
      );
  };
  $("request").onclick = () => {
    if (pair) openTrace(indices.primary, null, null, true, pair.primary);
  };
  $("save").onclick = () => {
    if (pair)
      download(
        pair.primary.run.replace("/", "-") + "-resources.json",
        JSON.stringify(pair.primary),
        "application/json",
      );
  };
  listRounds(1);
  refresh();
  return {
    open(index) {
      const row = study.rows[index];
      $("case").value = row.condition;
      $("native").value = "auto";
      listRounds(row.round);
      refresh();
      by("trace").scrollIntoView({ block: "start" });
    },
  };
};
