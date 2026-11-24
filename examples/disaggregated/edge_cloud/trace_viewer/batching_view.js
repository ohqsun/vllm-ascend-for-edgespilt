/* SPDX-License-Identifier: Apache-2.0 */
(() => {
    "use strict";
    const { meta, labels, order, $, fmt, ms, seconds, esc, facts, stats, table, picks, render } =
        window.BatchReport;
    const { Timeline, colors, cutColors } = window.TraceTimeline;
    const phases = { prefill: "纯 prefill", decode: "纯 decode", mixed: "混合批" };
    const cache = new Map();
    let pair = null,
        current = null,
        requestBackend = null,
        generation = 0;
    const tl = new Timeline(showEvent, (lo, hi) => {
        $("range").textContent = fmt(lo / 1000, 3) + " – " + fmt(hi / 1000, 3) + " s";
    });
    const info = (d) => meta.index.runs[d.report_run];
    const runName = (d) => {
        const r = info(d);
        return labels[r.case] + " · " + r.source + " r" + r.round;
    };
    const jumpButtons = ["cycle", "edgeGroup", "gap", "longItl"];

    function option(select, value, label) {
        const o = document.createElement("option");
        o.value = value;
        o.textContent = label;
        select.append(o);
    }
    function listRounds(c) {
        $("round").replaceChildren();
        picks(c).forEach((row, i) =>
            option($("round"), String(i + 1), "入选 " + (i + 1) + " · " + row.source + " r" + row.round),
        );
    }
    async function readRun(key) {
        if (cache.has(key)) return cache.get(key);
        const load = (async () => {
            if (typeof DecompressionStream === "undefined")
                throw Error(
                    "此浏览器需要支持 gzip 解压。可用新版 Edge、Chrome、Firefox 或 Safari 打开本地 HTML。",
                );
            const node = $("trace-" + key);
            if (!node) throw Error("缺少回放 " + key);
            const binary = atob(node.textContent.trim()),
                bytes = new Uint8Array(binary.length);
            for (let i = 0; i < binary.length; i++) bytes[i] = binary.charCodeAt(i);
            const stream = new Blob([bytes]).stream().pipeThrough(new DecompressionStream("gzip"));
            const d = await new Response(stream).json();
            if (d.report_run !== key || d.trace_sha256 !== meta.summary.trace_sha256)
                throw Error("回放与实验索引不一致");
            return d;
        })();
        cache.set(key, load);
        if (cache.size > 3) cache.delete(cache.keys().next().value);
        try {
            return await load;
        } catch (error) {
            if (cache.get(key) === load) cache.delete(key);
            throw error;
        }
    }
    function changeFromSummary(c, i = 0) {
        $("case").value = c;
        listRounds(c);
        $("round").value = String(i + 1);
        refresh();
        $("timeline").scrollIntoView({ block: "start" });
    }
    function legend() {
        const items = [];
        if (pair?.["fixed-ab"]) {
            for (const key of ["prefix", "tail", "A1", "A2", "A3", "B"])
                items.push([colors[key], { prefix: "端前缀", tail: "端末层" }[key] || key]);
            [2, 4, 6, 8].forEach((c, i) => items.push([cutColors[i], "队列 c=" + c]));
        }
        if (pair?.native) items.push([colors.forward, "forward"], [colors.sample, "sample"]);
        if ($("wire").checked) items.push([colors.upload, "TCP 上行"], [colors.download, "TCP 下行"]);
        items.push([colors.gap, "云内部空泡"]);
        $("trackLegend").innerHTML = items
            .map(([color, k]) => '<span><i style="--sw:' + color + '"></i>' + esc(k) + "</span>")
            .join("");
    }
    function requestAt(backend, ri, si, scroll = false) {
        if (!pair?.[backend]) return;
        const d = pair[backend];
        requestBackend = backend;
        $("requestSource").textContent = runName(d) + " · 同一相对时间轴";
        $("entry").value = String(d.requests[ri].cut);
        tl.markRequest(backend, ri);
        window.RequestView.render({
            container: $("requestRoot"),
            data: d,
            requestIndex: ri,
            stepIndex: si,
            onPick: (r, s) => requestAt(backend, r, s),
            onFocus: (left, right) => {
                tl.focus(left, right);
                $("timeline").scrollIntoView({ block: "start" });
            },
        });
        if (scroll) $("request").scrollIntoView({ block: "start" });
    }
    function memberButtons(d, members, inherited = null) {
        return (
            '<h4>参与请求与执行步</h4><div class="member-buttons">' +
            members
                .map(([ri, si], i) => {
                    const role = inherited == null ? "" : i < inherited ? " · 继承" : " · 补入";
                    return (
                        '<button type="button" data-ri="' +
                        ri +
                        '" data-si="' +
                        si +
                        '">' +
                        esc(d.requests[ri].id) +
                        " · 步 " +
                        (si + 1) +
                        role +
                        "</button>"
                    );
                })
                .join("") +
            "</div>"
        );
    }
    function cycleDetails(d, action) {
        const steps = d.step_columns,
            enq = steps.indexOf("enqueued"),
            pick = steps.indexOf("pick");
        const pending = [];
        d.requests.forEach((request, ri) =>
            request.steps.forEach((s, si) => {
                if (s[enq] <= action.freeze && action.freeze < s[pick])
                    pending.push({ ri, si, at: s[enq], cut: request.cut });
            }),
        );
        pending.sort((a, b) => a.cut - b.cut || a.at - b.at);
        const queueAt = (t) => {
            let lo = 0,
                hi = d.queue.length;
            while (lo < hi) {
                const mid = (lo + hi) >>> 1;
                if (d.queue[mid][0] <= t) lo = mid + 1;
                else hi = mid;
            }
            return lo ? d.queue[lo - 1].slice(1) : d.cuts.map(() => 0);
        };
        const chain = d.actions.filter((a) => a.cycle === action.cycle);
        const waiting = pending.length
            ? '<div class="member-buttons">' +
              pending
                  .map(
                      ({ ri, si, cut }) =>
                          '<button data-ri="' +
                          ri +
                          '" data-si="' +
                          si +
                          '">' +
                          esc(d.requests[ri].id) +
                          " · c=" +
                          cut +
                          " · 步 " +
                          (si + 1) +
                          "</button>",
                  )
                  .join("") +
              "</div>"
            : '<p class="note">此时四个入口的已入队请求均已获选。</p>';
        return (
            '<details class="cycle-detail"><summary>周期 ' +
            esc(action.cycle) +
            " 的逐段接纳与队列</summary>" +
            table(
                ["层段", "冻结（ms）", "继承", "补入", "token", "冻结后等待（切分点 2 / 4 / 6 / 8）"],
                chain.map((a) => [
                    esc(a.stage),
                    fmt(a.freeze, 3),
                    a.inherited,
                    a.members.length - a.inherited,
                    a.tokens,
                    queueAt(a.freeze).join(" / "),
                ]),
                chain.indexOf(action),
            ) +
            "<h4>所选层段冻结后仍在等待 · " +
            pending.length +
            " 个工作单元</h4>" +
            waiting +
            '<p class="note">等待从云端确认入队至该步首次获选。同一时间戳完成的获选已扣除。端上未发出或仍在途的工作可在端侧与网络泳道查看。</p></details>'
        );
    }
    function showEvent(event, backend, lane) {
        if (!pair?.[backend]) return;
        const d = pair[backend],
            e = event;
        let title = lane,
            more = "",
            rows = [
                ["开始", ms(e.s, 3)],
                ["结束", ms(e.e, 3)],
                ["区间时长", ms(e.e - e.s, 3)],
            ];
        if (["action", "prep", "rank"].includes(e.kind)) {
            const a = d.actions[e.idx];
            title =
                (e.kind === "rank" ? "rank " + e.rank + " · " : e.kind === "prep" ? "CPU 准备 · " : "") +
                a.stage +
                " · " +
                phases[a.phase];
            rows.push(["周期 / 批号", a.cycle], ["请求数 / token 数", a.members.length + " / " + a.tokens]);
            if (a.inherited != null) {
                rows.push(
                    ["继承 / 补入", a.inherited + " / " + (a.members.length - a.inherited)],
                    ["准备 / 冻结 / 提交", ms(a.prep, 3) + " / " + ms(a.freeze, 3) + " / " + ms(a.submit, 3)],
                );
                if (typeof a.reserved_tokens === "number") rows.push(["预留 token", a.reserved_tokens]);
            }
            more =
                memberButtons(d, a.members, a.inherited) +
                "<details><summary>四个 rank 的设备记录</summary>" +
                table(
                    ["rank", "起点（ms）", "终点（ms）", "时长（ms）", "校时半区间（µs）", "布局（ms）"],
                    a.ranks.map((r, i) => [
                        i,
                        fmt(r[0], 3),
                        fmt(r[1], 3),
                        fmt(r[1] - r[0], 3),
                        fmt(r[2], 1),
                        fmt(r[3], 3),
                    ]),
                ) +
                "</details>";
            if (d.backend === "fixed-ab") more += cycleDetails(d, a);
        } else if (e.kind === "edge_group") {
            const c = d.edge_calls[e.idx],
                cuts = [...new Set(c.members.map(([ri]) => d.requests[ri].cut))].sort((a, b) => a - b);
            title = "端侧" + (c.method === "prefix" ? "前缀" : "末层") + " RPC · " + phases[c.phase];
            rows.push(
                ["成员数 / token 数", c.members.length + " / " + c.tokens],
                ["成员切分点", cuts.join("、")],
                ["时间口径", "一个串行设备线程上的一次实际调用"],
            );
            more = memberButtons(d, c.members);
        } else if (e.kind === "gap") {
            const g = d.gaps[e.idx];
            title = "云 TP4 内部空泡";
            rows.push(["相邻动作", d.actions[g.left]?.stage + " / " + d.actions[g.right]?.stage]);
            if (g.ready_ms != null)
                rows.push(
                    ["与就绪队列重叠", ms(g.ready_ms, 3)],
                    ["与 CPU 选批重叠", ms(g.plan_ms, 3)],
                    ["与提交后待启动重叠", ms(g.rpc_to_start_ms, 3)],
                    ["与云收包至入队重叠", ms(g.ingress_to_enqueue_ms, 3)],
                    ["与端线程执行重叠", ms(g.edge_worker_ms, 3)],
                );
            more =
                '<p class="note">重叠量各自取与本空泡的交集。相同时间可被多个观察项覆盖，不能将它们相加作为因果分解。</p>';
        } else if (e.kind === "client_token") {
            const req = d.requests[e.ri],
                token = e.token,
                col = d.step_columns.indexOf("emit");
            const si = req.steps.map((s, i) => (s[col] ? i : -1)).filter((i) => i >= 0)[token];
            title = "客户端收到 token #" + (token + 1);
            rows = [
                ["请求 / 入口", req.id + " / " + req.cut],
                ["到达时刻", ms(e.s, 3)],
                ["token ID", req.tokens[token]],
                [token ? "本次 ITL" : "TTFT", ms(e.s - (token ? req.received[token - 1] : req.submitted), 3)],
            ];
            more = memberButtons(d, [[e.ri, si]]);
        } else if (e.kind === "link") {
            const block = d.link_chunks[e.idx];
            title = "TCP 转发器 · " + (block[1] === "upload" ? "上行" : "下行");
            rows.push(["连接号", block[0]], ["字节数", fmt(block[2], 0)]);
            more =
                '<p class="note">起止点为代理读到此块及交给下游写端。传输块按 TCP 连接记录，连接号与会话请求 ID 独立。</p>';
        } else if (e.kind === "curve") {
            title = lane;
            rows = [
                ["观测时刻", ms(e.s, 3)],
                ["观测数量", e.point.join(" / ")],
            ];
            more =
                '<p class="note">' +
                esc(e.description) +
                (e.point.length === 4 ? "。四列依次为切分点 2、4、6、8" : "") +
                "。</p>";
        } else if (e.kind === "long_itl") {
            const r = d.requests[e.ri];
            title = "最长相邻 token 间隔";
            rows.push(
                ["请求 / 入口", r.id + " / " + r.cut],
                ["输出序号", "#" + e.token + " 至 #" + (e.token + 1)],
            );
            more = memberButtons(d, [[e.ri, e.si]]);
        }
        $("detail").innerHTML =
            '<p class="caption">' +
            esc(runName(d)) +
            "</p><h3>" +
            esc(title) +
            "</h3>" +
            facts(rows) +
            (e.e > e.s ? '<button type="button" class="small-btn" id="focusEvent">放大此区间</button>' : "") +
            more;
        if ($("focusEvent")) $("focusEvent").onclick = () => tl.focus(e.s, e.e);
        $("detail")
            .querySelectorAll("button[data-ri]")
            .forEach((b) => (b.onclick = () => requestAt(backend, +b.dataset.ri, +b.dataset.si, true)));
    }
    function gaps(d) {
        return d.gaps
            .map((g, i) => ({ g, i }))
            .filter((x) => x.g.kind === "internal")
            .sort((a, b) => b.g.end - b.g.start - (a.g.end - a.g.start));
    }
    function selectGap(d, index) {
        const g = d.gaps[index];
        tl.focus(g.start, g.end);
        showEvent({ kind: "gap", idx: index, s: g.start, e: g.end }, d.backend, "内部空泡");
    }
    function renderGaps(d) {
        const s = d.summary;
        $("gapSummary").innerHTML =
            '<p class="caption">' +
            esc(runName(d)) +
            "</p>" +
            stats([
                ["设备并集", seconds(s.busy_union_ms)],
                ["内部空泡", seconds(s.internal_gap_ms)],
                ["首段前", ms(s.leading_ms, 1)],
                ["末段后", ms(s.trailing_ms, 1)],
            ]);
        const top = gaps(d).slice(0, 5);
        $("gapList").innerHTML = top.length
            ? table(
                  ["定位（s）", "相邻动作", "时长（ms）", "有就绪成员（ms）"],
                  top.map(({ g, i }) => [
                      '<button class="row-link" data-gap="' + i + '">' + fmt(g.start / 1000, 3) + "</button>",
                      esc(d.actions[g.left].stage) + " / " + esc(d.actions[g.right].stage),
                      fmt(g.end - g.start, 3),
                      fmt(g.ready_ms, 3),
                  ]),
              )
            : '<p class="note">本轮云区间并集内没有内部空泡。</p>';
        $("gapList")
            .querySelectorAll("[data-gap]")
            .forEach((b) => (b.onclick = () => selectGap(d, +b.dataset.gap)));
        const relay = document.createElement("details");
        relay.innerHTML =
            "<summary>本轮 TCP 转发观测</summary>" +
            table(
                ["方向", "数据块", "MiB", "最短驻留（ms）", "平均（ms）", "最长（ms）"],
                ["upload", "download"].map((dir) => {
                    const side = d.link[dir];
                    return [
                        dir === "upload" ? "上行" : "下行",
                        fmt(side.chunks, 0),
                        fmt(side.bytes / 1048576),
                        fmt(side.min_ms),
                        fmt(side.mean_ms),
                        fmt(side.max_ms),
                    ];
                }),
            ) +
            '<p class="note">共 ' +
            fmt(d.link.connections, 0) +
            " 条连接，每方向设置 " +
            fmt(d.link.one_way_ms, 0) +
            " ms。这里计 TCP 数据块在代理中的驻留。单请求上传至云接收还包含应用协议和处理时间。</p>";
        $("gapList").append(relay);
    }
    function jumpCycle() {
        const ix = current.backend === "native" ? "forward" : "B";
        let best = -1;
        current.actions.forEach((a, i) => {
            if (
                a.stage === ix &&
                a.phase === "decode" &&
                (best === -1 || a.members.length > current.actions[best].members.length)
            )
                best = i;
        });
        if (best < 0) return;
        const a = current.actions[best],
            chain = current.actions.filter((x) => x.cycle === a.cycle);
        allPhases();
        tl.focus(Math.min(...chain.map((x) => x.start)), Math.max(...chain.map((x) => x.end)));
        showEvent({ kind: "action", s: a.start, e: a.end, idx: best }, current.backend, ix);
    }
    function jumpEdge() {
        const calls = current?.edge_calls || [];
        let best = -1,
            score = -1;
        calls.forEach((c, i) => {
            if (c.members.length < 2) return;
            const count = new Set(c.members.map(([ri]) => current.requests[ri].cut)).size;
            const priority = count * 100 + c.members.length;
            if (priority > score) {
                score = priority;
                best = i;
            }
        });
        if (best < 0) return;
        const c = calls[best];
        allPhases();
        tl.focus(c.start, c.end);
        showEvent({ kind: "edge_group", idx: best, s: c.start, e: c.end }, current.backend, "端侧合批");
    }
    function jumpLongItl() {
        let longest = { len: -1 };
        current.requests.forEach((r, ri) =>
            r.received.forEach((end, token) => {
                if (token > 0 && end - r.received[token - 1] > longest.len)
                    longest = { len: end - r.received[token - 1], ri, token, s: r.received[token - 1], e: end };
            }),
        );
        const r = current.requests[longest.ri],
            emit = current.step_columns.indexOf("emit");
        const steps = r.steps.map((s, i) => (s[emit] ? i : -1)).filter((i) => i >= 0);
        const si = steps[longest.token];
        allPhases();
        requestAt(current.backend, longest.ri, si);
        tl.focus(longest.s, longest.e);
        showEvent({ ...longest, si, kind: "long_itl" }, current.backend, "最长 ITL");
    }
    function allPhases() {
        $("phase").value = "all";
        tl.phase = "all";
    }
    function setBusy(busy) {
        const panel = document.querySelector(".instrument");
        panel.dataset.busy = String(busy);
        for (const id of [...jumpButtons, "ranks", "wire", "phase", "fit", "zoomin", "zoomout"])
            $(id).disabled = busy;
        $("entry").disabled = busy;
        if (busy) {
            $("runStats").textContent = "";
            $("detail").replaceChildren();
            $("requestRoot").replaceChildren();
            $("gapSummary").replaceChildren();
            $("gapList").replaceChildren();
            $("requestSource").textContent = "";
        }
    }
    async function refresh() {
        const gen = ++generation,
            c = $("case").value,
            ordinal = +$("round").value;
        const split = !c.startsWith("native");
        if (!split) $("compare").checked = false;
        const overlay = split && $("compare").checked;
        $("compare").disabled = !split;
        setBusy(true);
        $("loading").textContent = "正在解压本轮原始事件…";
        try {
            const [d, native] = await Promise.all([
                readRun(c + "-" + ordinal),
                overlay ? readRun("native-" + ordinal) : null,
            ]);
            if (gen !== generation) return;
            current = d;
            pair = { [d.backend]: d };
            if (native) pair.native = native;
            tl.ranks = $("ranks").checked;
            tl.wire = $("wire").checked;
            allPhases();
            tl.setPair(pair, overlay ? "both" : d.backend);
            setBusy(false);
            $("loading").textContent = "";
            legend();
            const data = [
                ["本轮云时间", seconds(d.summary.cloud_ms)],
                ["本轮客户端窗口", seconds(d.duration_ms)],
                ["TTFT P95", seconds(d.summary.ttft_ms.p95)],
                ["ITL P95", ms(d.summary.itl_ms.p95, 1)],
                ["最大校时半区间", fmt(d.summary.clock_error_us_max, 1) + " µs"],
            ];
            $("runStats").innerHTML =
                stats(data) +
                (overlay
                    ? "<span>并列 " + esc(runName(native)) + "，按入选顺序配对，各自以首次提交对齐。</span>"
                    : "");
            $("edgeGroup").disabled = !d.edge_calls?.some((c) => c.members.length > 1);
            $("gap").disabled = !d.gaps.some((g) => g.kind === "internal");
            renderGaps(d);
            requestAt(d.backend, 0, 0);
            const first = d.actions.findIndex((a) => a.stage === (split ? "B" : "forward"));
            const a = d.actions[first];
            showEvent({ kind: "action", idx: first, s: a.start, e: a.end }, d.backend, a.stage);
        } catch (error) {
            if (gen !== generation) return;
            pair = null;
            current = null;
            $("loading").textContent = "回放加载失败。" + error.message;
            console.error(error);
        }
    }
    for (const c of order) option($("case"), c, labels[c]);
    for (const cut of [2, 4, 6, 8]) option($("entry"), String(cut), "切分点 " + cut);
    $("case").onchange = () => {
        listRounds($("case").value);
        refresh();
    };
    $("round").onchange = refresh;
    $("compare").onchange = refresh;
    for (const id of ["ranks", "wire"])
        $(id).onchange = () => {
            if (pair) {
                tl[id] = $(id).checked;
                tl.setView(tl.view);
                legend();
            }
        };
    $("phase").onchange = () => {
        tl.phase = $("phase").value;
        tl.redraw();
    };
    $("fit").onclick = () => tl.fit();
    $("zoomin").onclick = () => tl.zoom(0.5);
    $("zoomout").onclick = () => tl.zoom(2);
    $("cycle").onclick = jumpCycle;
    $("edgeGroup").onclick = jumpEdge;
    $("longItl").onclick = jumpLongItl;
    $("gap").onclick = () => {
        const top = gaps(current)[0];
        if (top) selectGap(current, top.i);
    };
    $("entry").onchange = () => {
        const d = pair?.[requestBackend],
            cut = +$("entry").value;
        if (!d || !cut) return;
        const i = d.requests.findIndex((r) => r.cut === cut);
        if (i >= 0) requestAt(requestBackend, i, 0);
    };
    render(changeFromSummary);
    $("case").value = "combined";
    listRounds("combined");
    refresh();
})();
