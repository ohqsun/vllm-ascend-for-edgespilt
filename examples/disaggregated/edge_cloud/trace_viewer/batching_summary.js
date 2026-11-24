/* SPDX-License-Identifier: Apache-2.0 */
(() => {
    "use strict";
    const $ = (id) => document.getElementById(id);
    const meta = JSON.parse($("reportData").textContent);
    const cases = meta.summary.cases;
    const labels = {
        native: "原生参照",
        serial: "端侧逐条",
        prefix: "仅前缀合批",
        tail: "仅末层合批",
        combined: "前缀与末层均合批",
        "native-end": "原生复测",
    };
    const order = ["native", "serial", "prefix", "tail", "combined", "native-end"];
    const split = ["serial", "prefix", "tail", "combined"];
    const fmt = (x, digits = 2) =>
        Number.isFinite(x)
            ? x.toLocaleString("zh-CN", { minimumFractionDigits: digits, maximumFractionDigits: digits })
            : "—";
    const seconds = (x) => fmt(x / 1000) + " s";
    const ms = (x, digits = 2) => fmt(x, digits) + " ms";
    const esc = (x) =>
        String(x ?? "").replace(
            /[&<>"']/g,
            (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" })[c],
        );
    const metric = (c, k) => cases[c].metrics[k].mean;
    const picks = (c) => cases[c].arrival_attempts.filter((row) => row.selected);
    const selectedKey = (c, i) => c + "-" + (i + 1);
    function table(headers, rows, highlighted = -1) {
        return (
            '<div class="tablebox"><table><thead><tr>' +
            headers.map((h) => '<th scope="col">' + esc(h) + "</th>").join("") +
            "</tr></thead><tbody>" +
            rows
                .map(
                    (row, i) =>
                        "<tr" +
                        (i === highlighted ? ' class="focus"' : "") +
                        ">" +
                        row.map((cell) => "<td>" + cell + "</td>").join("") +
                        "</tr>",
                )
                .join("") +
            "</tbody></table></div>"
        );
    }
    function facts(rows) {
        return (
            '<dl class="facts">' +
            rows.map(([k, v]) => "<dt>" + esc(k) + "</dt><dd>" + esc(v) + "</dd>").join("") +
            "</dl>"
        );
    }
    function stats(rows) {
        return (
            '<div class="inline-text">' +
            rows.map(([k, v]) => "<span>" + esc(k) + " <b>" + esc(v) + "</b></span>").join("") +
            "</div>"
        );
    }
    const gain = (c) => -cases[c].cloud_change_vs_serial_pct;
    function download(filename, text, type) {
        const url = URL.createObjectURL(new Blob([text], { type }));
        const link = document.createElement("a");
        link.href = url;
        link.download = filename;
        link.click();
        setTimeout(() => URL.revokeObjectURL(url), 1000);
    }
    function renderImplementation() {
        const topics = [
            ["就绪队列的兼容成员选择", "edge_batch.py", "_take"],
            ["同切分点的前缀计算", "worker.py", "edge_prefix_batch"],
            ["返回激活的末层计算与采样", "worker.py", "edge_tail_batch"],
            ["会话与串行设备线程的交接", "edge.py", "device_step"],
            ["端服务命令行参数", "cli.py", "build_parser"],
        ];
        const select = $("whichCode"),
            code = meta.implementation;
        topics.forEach(([title], i) => {
            const opt = document.createElement("option");
            opt.value = i;
            opt.textContent = title;
            select.append(opt);
        });
        function show() {
            const [, file, name] = topics[Number(select.value)],
                mod = code.modules[file];
            const [lo, hi] = mod.ranges[name];
            $("sourceRef").textContent =
                "实测提交 " +
                code.git.slice(0, 7) +
                " · vllm_ascend/edge_cloud/" +
                file +
                " · 第 " +
                lo +
                "–" +
                hi +
                " 行";
            $("sourceExcerpt").textContent = mod.code
                .split(/\r?\n/)
                .slice(lo - 1, hi)
                .map((s, i) => String(i + lo).padStart(3) + "   " + s)
                .join("\n");
            $("saveCode").onclick = () => download(file, mod.code, "text/x-python;charset=utf-8");
        }
        select.onchange = show;
        show();
    }
    function renderBars(go) {
        $("saving").textContent = fmt(gain("combined")) + "%";
        const old = metric("serial", "cloud_s"),
            both = metric("combined", "cloud_s"),
            native = metric("native", "cloud_s");
        $("headline").textContent =
            "逐条 " +
            fmt(old) +
            " 秒，两者合批 " +
            fmt(both) +
            " 秒。距原生参照还差 " +
            fmt(both - native) +
            " 秒。";
        const chartLabels = { ...labels, combined: "两者均合批" };
        const chartCases = ["serial", "tail", "prefix", "combined", "native"];
        const max = Math.max(...chartCases.map((c) => metric(c, "cloud_s")));
        for (const c of chartCases) {
            const seconds = metric(c, "cloud_s"),
                button = document.createElement("button");
            button.type = "button";
            button.className = "cost-bar";
            button.dataset.chartCase = c;
            button.title = "打开" + labels[c] + "的实测时间线";
            const pieces =
                c === "native"
                    ? [[seconds, "#72649a"]]
                    : [
                          [metric(c, "a_s"), "#17958d"],
                          [metric(c, "b_s"), "#154e54"],
                      ];
            button.innerHTML =
                '<span class="bar-label">' +
                esc(chartLabels[c]) +
                '</span><span class="bar-track">' +
                pieces
                    .map(([v, color]) => '<i style="width:' + (v / max) * 100 + "%;background:" + color + '"></i>')
                    .join("") +
                '</span><span class="bar-value">' +
                fmt(seconds) +
                "</span>";
            button.onclick = () => go(c, 0);
            $("cloudBars").append(button);
        }
    }
    function renderCosts() {
        $("prefixResult").innerHTML =
            "单项节省 <b>" +
            fmt(gain("prefix"), 1) +
            "%</b> 云时间。前缀 RPC 每轮由 " +
            fmt(metric("serial", "edge_prefix_calls"), 0) +
            " 次降至 " +
            fmt(metric("prefix", "edge_prefix_calls"), 0) +
            " 次。";
        $("tailResult").innerHTML =
            "单项节省 <b>" +
            fmt(gain("tail"), 1) +
            "%</b> 云时间，该配置的 ITL P95 为 " +
            fmt(metric("tail", "itl_p95_ms"), 1) +
            " ms，高于逐条的 " +
            fmt(metric("serial", "itl_p95_ms"), 1) +
            " ms。";
        $("bothResult").innerHTML =
            "合计节省 <b>" +
            fmt(gain("combined")) +
            "%</b> 云时间。整轮完成时间从 " +
            fmt(metric("serial", "wall_s")) +
            " 秒降到 " +
            fmt(metric("combined", "wall_s")) +
            " 秒。";
        $("matrix").innerHTML = table(
            [
                "配置",
                "云时间（s）",
                "相对原生",
                "整轮（s）",
                "批数/轮",
                "纯 decode 条/批",
                "TTFT P95（s）",
                "ITL P95（ms）",
            ],
            order.map((c) => [
                labels[c],
                fmt(metric(c, "cloud_s")),
                fmt(cases[c].cloud_over_native) + "×",
                fmt(metric(c, "wall_s")),
                fmt(metric(c, "b_or_native_batches"), 1),
                fmt(metric(c, "pure_decode_mean_sequences")),
                fmt(metric(c, "ttft_p95_s")),
                fmt(metric(c, "itl_p95_ms"), 1),
            ]),
            4,
        );
        $("stageCost").innerHTML =
            table(
                ["累计执行", "逐条（s）", "两者合批（s）", "节省（s）"],
                [
                    ["A1–A3", "a_s"],
                    ["B", "b_s"],
                    ["合计", "cloud_s"],
                ].map(([name, k]) => [
                    name,
                    fmt(metric("serial", k)),
                    fmt(metric("combined", k)),
                    fmt(metric("serial", k) - metric("combined", k)),
                ]),
                2,
            ) +
            "<p>B 单批从 " +
            fmt(metric("serial", "b_mean_ms")) +
            " ms 变为 " +
            fmt(metric("combined", "b_mean_ms")) +
            " ms。" +
            "若 B 维持当前用时，A1–A3 需要从 " +
            fmt(metric("combined", "a_s")) +
            " 秒降至 " +
            fmt(metric("native", "cloud_s") - metric("combined", "b_s")) +
            " 秒，分段累计云时间才能达到本次原生参照。</p>";
        const underfilled = (c) => {
            const total = { empty: 0, waiting: 0 };
            for (const row of picks(c)) {
                const item = meta.suffix[row.source].find(
                    (r) => r.round === row.round,
                ).pure_decode_B_below_sequence_limit;
                total.empty += item.empty_deep_entry;
                total.waiting += item.waiting_deep_entry;
            }
            return total;
        };
        const before = underfilled("serial"),
            after = underfilled("combined");
        $("readiness").innerHTML =
            "<p>用户请求在同一条轨迹上提交。下一步 decode 的激活还需等前一步返回、端侧前缀和上传完成。" +
            "纯 decode 的 B 从平均 " +
            fmt(metric("serial", "pure_decode_mean_sequences")) +
            " 条增至 " +
            fmt(metric("combined", "pure_decode_mean_sequences")) +
            " 条，每轮 B 从 " +
            fmt(metric("serial", "b_or_native_batches"), 0) +
            " 批降至 " +
            fmt(metric("combined", "b_or_native_batches"), 0) +
            " 批。</p>" +
            "<p>三轮内，少于 16 条就冻结的纯 decode B 从 " +
            fmt(before.empty + before.waiting, 0) +
            " 批降至 " +
            fmt(after.empty + after.waiting, 0) +
            " 批。冻结时第四入口（切分点 8）仍有排队请求的分别为 " +
            before.waiting +
            " 批和 " +
            after.waiting +
            " 批。</p>";
        $("edgeCost").innerHTML = table(
            [
                "配置",
                "前缀调用/轮",
                "前缀条/批",
                "前缀占用（s）",
                "末层调用/轮",
                "末层条/批",
                "末层占用（s）",
                "前缀排队（ms）",
                "末层排队（ms）",
                "云内部空泡（s）",
            ],
            split.map((c) => [
                labels[c],
                fmt(metric(c, "edge_prefix_calls"), 1),
                fmt(metric(c, "edge_prefix_size")),
                fmt(metric(c, "edge_prefix_busy_s")),
                fmt(metric(c, "edge_tail_calls"), 1),
                fmt(metric(c, "edge_tail_size")),
                fmt(metric(c, "edge_tail_busy_s")),
                fmt(metric(c, "edge_prefix_queue_ms"), 1),
                fmt(metric(c, "edge_tail_queue_ms"), 1),
                fmt(metric(c, "internal_gap_s")),
            ]),
            3,
        );
        const cuts = ["2", "4", "6", "8"];
        $("cuts").innerHTML = table(
            ["配置", ...cuts.map((v) => "切分点 " + v)],
            order.map((c) => [
                labels[c],
                ...cuts.map((i) => {
                    const x = cases[c].by_cut[i];
                    return fmt(x.ttft_ms_p95.mean / 1000) + " / " + fmt(x.itl_ms_p95.mean, 1);
                }),
            ]),
            4,
        );
    }
    function renderEvidence(go) {
        const v = meta.verification,
            m = meta.environment;
        let matched = 0,
            outputs = 0,
            requests = 0,
            correct = 0,
            totalTails = 0,
            cross = 0;
        for (const c of split) {
            const a = cases[c].accuracy;
            matched += a.matching_tokens;
            outputs += a.output_tokens;
            requests += a.matching_requests;
            correct += a.correct_tasks;
        }
        for (const row of picks("combined")) {
            const hist = v.edge_call_histogram_by_distinct_cuts[row.source][row.round].edge_tail;
            for (const [cuts, n] of Object.entries(hist)) {
                totalTails += n;
                if (Number(cuts) > 1) cross += n;
            }
        }
        $("validation").innerHTML =
            stats([
                ["完整匹配请求", fmt(requests, 0)],
                ["匹配输出位置", fmt(matched, 0) + " / " + fmt(outputs, 0)],
                ["数列答对", fmt(correct, 0)],
            ]) +
            "<p>原始四卡事件、每步 B 覆盖和 token ID 已复核。" +
            esc(v.unit_tests) +
            " 项单元测试与 " +
            esc(v.worker_numerical_tests) +
            " 项实机数值测试通过。云时间为每次 TP4 设备包络之和，端卡为主机 RPC 区间。各自时钟的校准误差可在单轮查看。</p>" +
            "<p>两项合批共 " +
            fmt(totalTails, 0) +
            " 次末层调用，其中 " +
            fmt(cross, 0) +
            " 次（" +
            fmt((100 * cross) / totalTails, 1) +
            "%）跨切分点。四台独立物理端只能各自在本机合批，端到端收益需在对应拓扑下实测。业务达标需结合各入口的 TTFT、ITL 门槛。</p>";
        const audits = order.flatMap((c) =>
            cases[c].arrival_attempts.map((row) => {
                const ordinal = picks(c).findIndex((p) => p.source === row.source && p.round === row.round);
                const status = row.selected ? "入选" : row.eligible ? "合格未入选" : "超限";
                const run = esc(row.source) + " · r" + row.round;
                return [
                    labels[c],
                    row.selected
                        ? '<button class="row-link" data-trial="' +
                          selectedKey(c, ordinal) +
                          '">' +
                          run +
                          "</button>"
                        : run,
                    fmt(row.submission_p95_ms, 2),
                    fmt(row.submission_max_ms, 2),
                    fmt(row.cloud_s),
                    '<span class="' + (row.eligible ? "status-good" : "status-late") + '">' + status + "</span>",
                ];
            }),
        );
        $("attempts").innerHTML =
            stats([
                ["正式回放", v.formal_replays],
                ["纳入比较", v.selected_formal_replays],
                ["原始归档", v.archives],
                ["已核验文件摘要", v.sha256_files],
            ]) +
            "<details><summary>查看全部 " +
            audits.length +
            " 轮的实测提交偏差与选择结果</summary>" +
            table(["配置", "实际来源 / 轮号", "提交 P95（ms）", "最大偏差（ms）", "云时间（s）", "结果"], audits) +
            "</details>";
        for (const button of $("attempts").querySelectorAll("[data-trial]")) {
            const run = meta.index.runs[button.dataset.trial];
            button.onclick = () => go(run.case, run.ordinal - 1);
        }
        const files = [
            ["逐轮汇总", "qualified-summary.json", meta.summary],
            ["原始事件复核", "verification.json", v],
            ["B 覆盖核对", "suffix-audit-all.json", meta.suffix],
            ["运行环境", "environment.json", m],
            ["回放索引与摘要", "timeline-index.json", meta.index],
        ];
        for (const [name, file, payload] of files) {
            const button = document.createElement("button");
            button.type = "button";
            button.textContent = name;
            button.onclick = () => download(file, JSON.stringify(payload, null, 2), "application/json");
            $("downloads").append(button);
        }
        $("versions").textContent =
            "运行源码 " +
            m.verified_sources.src.git.slice(0, 7) +
            " · 逐条对照 " +
            m.verified_sources["control-src"].git.slice(0, 7) +
            " · 分析源码 " +
            m.analysis_commit.slice(0, 7) +
            "。到达轨迹 SHA-256 为 " +
            meta.summary.trace_sha256 +
            "。";
    }
    function render(go) {
        renderBars(go);
        renderCosts();
        renderImplementation();
        renderEvidence(go);
    }
    window.BatchReport = {
        meta,
        cases,
        labels,
        order,
        $,
        fmt,
        ms,
        seconds,
        esc,
        facts,
        stats,
        table,
        picks,
        render,
    };
})();
