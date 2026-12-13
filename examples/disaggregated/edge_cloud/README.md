# 在 Ascend 上运行固定 A→B 推理

本分支是 vLLM-Ascend v0.23.0.post1 的独立实验实现，使用原生 vLLM 0.23.0。下面的命令在目标 Linux 环境中执行。首个数值验收对象是未量化的 Qwen3-0.6B，端侧使用一张 A2/A3，云侧使用一张或同一台主机上的固定 HCCL 张量并行组。四个入口按已完成的层数编号。会话在所有 prefill 块和 decode 步使用同一入口。

统一测试入口支持通过 JSON 配置负载、设备、切点、端侧合批、图策略和对照条件。每次正式回放可导出为独立文件，在同一张离线网页中查看与对比。[测试脚本与时间线使用说明](bench_suite/README.md)

## 环境和文件

在每台参与推理的机器上准备相同内容的 safetensors 模型目录。使用与硬件匹配的 v0.23.0.post1 官方开发镜像或等价工具链。在官方环境内，从本分支安装插件。下面假设项目挂载在 `/workspace/202611_cloud_layered`，模型挂载在 `/models/Qwen3-0.6B`。环境版本和容器设备映射见[官方安装文档](https://docs.vllm.ai/projects/ascend/en/v0.23.0/installation.html)。

```bash
cd /workspace/202611_cloud_layered/vllm-ascend
python -m pip install --no-deps --no-build-isolation -e .
vllm-ascend-edge-cloud --help
export MODEL=/models/Qwen3-0.6B
export EXAMPLE="$PWD/examples/disaggregated/edge_cloud"
export LAYOUT="$EXAMPLE/layout.json"
export TRACE="$EXAMPLE/arrivals.jsonl"
export RUN="$PWD/runs/ascend-01"
mkdir -p "$RUN"
```

各终端使用相同的路径变量，输出文件名使用新名字。远端机器各自写本地日志，最后复制到运行回放的机器即可。多机时，客户端 TTFT 和 ITL 来自同一客户端时钟，入口及设备时间来自云主机时钟。模型握手比较权重、推理配置、精度、切分点、上下文长度和各段 token 预算。Hub 模型可用 `--revision` 固定提交。本地目录在启动时读取权重计算指纹。

## 运行分段端云服务

以下是两张 NPU 的最小部署。卡 0 在一个端进程上承载四个入口，卡 1 用作云。云侧 TP2 时，把云进程的可见卡改成例如 `1,2`，并将 `--tensor-parallel-size` 改成 2。卡号使用运行环境里 `ASCEND_RT_VISIBLE_DEVICES` 接受的编号。容器只挂载部分物理卡时，先用 ACL 的 `acl.rt.get_phy_dev_id_by_logic_dev_id` 核对映射。

云侧终端执行以下命令。

```bash
ASCEND_RT_VISIBLE_DEVICES=1 vllm-ascend-edge-cloud cloud \
  --model "$MODEL" --layout "$LAYOUT" --tensor-parallel-size 1 \
  --dtype bfloat16 --bind 'tcp://*:7000' --events "$RUN/cloud.jsonl"
```

端侧终端执行以下命令。

```bash
ASCEND_RT_VISIBLE_DEVICES=0 vllm-ascend-edge-cloud edge \
  --model "$MODEL" --layout "$LAYOUT" --cuts 2 4 6 8 \
  --cloud tcp://127.0.0.1:7000 --bind 'tcp://*:7100' --events "$RUN/edge.jsonl"
```

客户端回放四入口的示例请求。

```bash
vllm-ascend-edge-cloud replay --backend fixed-ab --trace "$TRACE" \
  --edge edge1=tcp://127.0.0.1:7100 --edge edge2=tcp://127.0.0.1:7100 \
  --edge edge3=tcp://127.0.0.1:7100 --edge edge4=tcp://127.0.0.1:7100 \
  --device-events "$RUN/cloud.jsonl" --output "$RUN/split.json"
```

在四台异构端上部署时，每台运行一个 `edge`，各自指定 `--cuts 2`、`--cuts 4`、`--cuts 6` 或 `--cuts 8`，把 `--cloud` 指向云侧可达地址。回放的四个 `--edge` 地址分别指向对应端。切分点 8 的请求直接排入 B。端进程每十秒发送心跳。云侧租约默认 120 秒，可通过 `--heartbeat-seconds` 和 `--lease-seconds` 调整，租约应长于心跳周期及预期调度抖动。已提交的成员在配对 B 完成后释放页。

### 云段 decode 准备对照

云布局可设置 `trace_prepare: true`，在 `plan`、各 rank 的 `completed` 和 `control_pass` 中记录主机提交、准备流与设备事件。用同样的计时配置对比各组。

| 云布局字段 | 实验行为 |
|---|---|
| `decode_workspace: "standard"` | 默认逐动作构建元数据 |
| `decode_workspace: "reuse"` | 纯 decode 使用按在途动作独占的锁页与 NPU 缓冲区 |
| `decode_workspace: "ahead"` | 上段提交时一起传递下一段的 KV 页号，预填继承行，冻结下一段时追加新成员 |
| `decode_workspace: "direct"` | 在提前准备基础上，将纯 decode A1 末层输出写入 A2 的连续前缀，A2 纯 decode 追加本入口成员 |
| `dispatch_before_egress: true` | B 完成时更新 KV 进度并保留返回帧。本次循环先尝试发射下一段，再由原 ROUTER 线程发送结果。当前没有可发射的段时也会立即排空。在使用合并进度 RPC 且 rank 单线程发射时，有待发结果才将下一段异步提交到原有 FIFO 命令队列。 |
| `compact_continuations: true` | 配合 `concurrent_ingress: true` 和 `decode_workspace: "ahead"` 使用。生产段发射时把继承成员及下一段页表保存在各 rank，消费段在边界按 FCFS 冻结后只补发新增成员和当前段新增页表。下一段预填所需的页表随本次命令发送。 |
| `early_a2: true` | 配合 `compact_continuations: true`，在至少两个 A 段的布局中启用。合并进度 RPC 确认所有 rank 的主机发射完成且有空槽时，若第二入口已有 decode 排队且其上传均已登记，立即通过原调度器提交 A2。云控制器随后排空 B 回包并继续收包。其余边界沿用正常调度。提前提交的动作在 plan 中带有 `early_a2: true`。 |
| `defer_unrelated_uploads: true` | 活跃链先上传当前入口的消息，再于本次调度后提交其余入口消息。收包聚合上限大于 1 时生效 |

混合批与 prefill 使用通用准备路径。运行直写实验需使用 dense Qwen3、eager，并在当前 Ascend 镜像内构建与 torch/CANN 匹配的算子。运行以下命令时以 Ascend 仓库根目录为工作目录。

```bash
python examples/disaggregated/edge_cloud/decode_boundary/build.py ./build/edge_cloud_boundary
cp ./build/edge_cloud_boundary/edge_cloud_norm_out.so ./vllm_ascend/edge_cloud/
```

`skipped_pack_rows` 表示消费段能够直接复用的继承行数。每个 rank 对应的显式复制量为行数 × hidden_size × dtype 字节数 × 2（hidden 和 residual）。每个 workspace 由消费动作持有到完成事件回收。

## 原生连续组批基线

结束本轮端云服务，释放云卡，在同一组云卡上启动完整模型。以下命令对应示例布局的 B 预算，即 7 个 token 和 7 个序列。使用新的日志目录，每个 TP rank 会独立写一个文件。按上面的绝对路径设置 `RUN`，然后在同一个 shell 中启动基线。

```bash
ASCEND_RT_VISIBLE_DEVICES=1 vllm serve "$MODEL" --served-model-name qwen-baseline \
  --tensor-parallel-size 1 --dtype bfloat16 --max-model-len 256 \
  --max-num-batched-tokens 7 --max-num-seqs 7 --no-enable-prefix-caching \
  --gpu-memory-utilization 0.9 --port 8000 \
  --worker-cls vllm_ascend.edge_cloud.native.TimedWorker \
  --additional-config "{\"edge_cloud_native_events\":\"$RUN/native-ranks\"}"
```

保留原生调度、采样和默认图策略。若实验需要 eager 基线，可在命令中加 `--enforce-eager` 并单独命名这组结果。基线的 V1 runner 使用默认的同步指数采样开关。等客户端收完 token、各 rank 日志落盘后关联设备事件。

```bash
vllm-ascend-edge-cloud replay --backend native --trace "$TRACE" \
  --model qwen-baseline --native-url http://127.0.0.1:8000/v1 --output "$RUN/native-client.json"

vllm-ascend-edge-cloud replay --from-result "$RUN/native-client.json" \
  --device-events "$RUN"/native-ranks/rank-*.jsonl --compare "$RUN/split.json" \
  --output "$RUN/comparison.json"
```

## 接纳标定与 ACL Graph

- 示例布局默认 eager。云侧使用 Ascend 原生分页 FIA，页大小为 128 个 token。每层有 17 页，页 0 留作图捕获，16 页可分配。端和云各自持有本地层 KV，跨端传输 hidden 和 residual。
- 例如在布局加入 `"graph_shapes": [[129], [129,130]]`。每项按本段实际请求顺序列出**本步完成后的上下文长度**。纯 decode、每请求一个 token、段容量允许、全部 TP rank 捕获成功时才回放。其他批次走 eager。启动日志的 `graph_keys` 是实际捕获集合，完成事件里有每个 rank 的 `mode`。捕获失败会重建云侧 worker 组并回到 eager。
- 标定占用独立云执行器。先结束使用相同云卡的服务，再运行下面的命令。可选的 `--shapes "$RUN/cloud.jsonl"` 会补充先前实际出现的批形；默认也覆盖可驻留上下文桶内各个单请求 prefill 块长。估时取预热后各次实测的最大值。多请求形状缺测时，该候选合批不能通过已启用的耗时预算。该预算按测量估计，TTFT / ITL 仍须从客户端逐入口评估。

```bash
ASCEND_RT_VISIBLE_DEVICES=1 vllm-ascend-edge-cloud profile \
  --model "$MODEL" --layout "$LAYOUT" --tensor-parallel-size 1 \
  --shapes "$RUN/cloud.jsonl" --warmup 2 --repeat 5 --output "$RUN/costs.json"
```

在布局中设置 `gamma_a_ms` 和/或 `gamma_b_ms`，然后给 `cloud` 加 `--cost-profile "$RUN/costs.json"`。校验包含模型配置、NPU 型号、TP、图集合和 KV 布局。修改这些条件后重新标定。

## 读结果和验收

| 输出 | 含义 |
| --- | --- |
| `by_cut[cut].ttft_ms`、`itl_ms` | 客户端从提交到首 token，以及相邻 token 接收间隔的分布 |
| `device.by_entry[i].queue_ms` | 云侧确认就绪并入队后，到首次冻结选择的时间。索引 i 从 0 开始 |
| `ready_to_first_ms`、`after_pick_ms` | 激活与 KV 同时就绪到本请求首段启动，以及冻结后至启动的时间 |
| `device.by_stage[s].rank_layout_ms`、`rank_graph_staging_ms` | 每 rank 的激活拼接、图输入准备与输出保存时间 |
| `device.cloud_npu_ms` | 全部已完成云段的设备事件区间之和。固定 TP 取同一动作最早启动至最晚完成，每个动作记一次 |
| `comparison.npu_time_reduction` | 1 减去分段云设备时间与同机原生基线设备时间之比 |
| `comparison.all_split_slos_met`、`token_mismatch_requests` | 已知违约为 false，全部有预算且通过为 true，预算覆盖不足为 null。同时给出两边输出 token 不同的请求名 |

分段设备区间覆盖云侧激活拼接、前向和图缓冲操作。H2D/D2H、网络与 CPU 选批另有事件。原生设备区间覆盖输入预处理调用到 logits 和实际采样的两个区间。两者均用 NPU event 量取流上的经过时间，区间内可含设备等待提交下一算子的空闲。日志保留每 rank 的时钟对齐误差。示例轨迹只规定到达时刻和工作量。要判定 SLO，请给每行加入实际的 `ttft_ms` 和 `itl_ms`。

在该分支根目录运行目标机验收。第一张卡给端，后续卡给云。两张卡可运行 TP1 三条链路（eager、图与真实服务）；三张卡可覆盖 TP2。

```bash
python -m pytest -q tests/ut/edge_cloud
python -m pytest -q tests/e2e/edge_cloud \
  --edge-cloud-model "$MODEL" --edge-cloud-devices 0,1,2
```

要在卡 0 上模拟全部端、卡 4–7 上运行同一批请求的云侧 TP4，可显式选择云组规模。此命令在同一组四卡上运行 eager、ACL Graph 数值对照和原生 HTTP 基线，并检查四份 rank 日志。

```bash
python -m pytest -q tests/e2e/edge_cloud --edge-cloud-model "$MODEL" \
  --edge-cloud-devices 0,4,5,6,7 --edge-cloud-tp 4
```

若容器把物理卡 `0,4,5,6,7` 映射为逻辑卡 `0,1,2,3,4`，上述命令使用 `--edge-cloud-devices 0,1,2,3,4`。原生 HTTP 基线复用该组的后四张卡。

数值用例使用独立完整的 Transformers FP32 Qwen3 作为参照，覆盖所有切分点、混合 prefill/decode、跨第 128 个 token 的 KV 读写、图命中和 eager 回退。服务用例通过端云 TCP 和原生 HTTP 发送相同 trace，检查贪心 token 和计时日志的完整性。指定图的数值用例要求在目标环境实际发生回放。

服务用例在每个后端启动后连续回放两次相同轨迹。`first-*.json` 保留首轮观测，`split.json`、`native.json` 和 `comparison.json` 保留第二轮。两轮使用独立的请求 ID，共享同一服务进程。核对每轮的输出 token 和设备事件时按 ID 选取本轮工作量。

验收默认使用 BF16。传入 `--edge-cloud-dtype float16` 可用 FP16 重跑相同测试，两边服务使用相同精度。数值用例的 `accuracy.json` 保留 15 个输出位置的误差、贪心 token 和 B 的各 rank 执行模式。两种精度都对同一份 FP32 参照执行逐元素检查（`rtol=0.04`、`atol=0.35`）。

### 四端均衡负载与模拟网络

四个逻辑端共享一张 NPU，分别执行前 2、4、6、8 层。28 层 Qwen3 模型的 A1、A2、A3 分别执行第 3–4、5–6、7–8 层，B 执行第 9–27 层，第 28 层及采样回端。云侧所有层段复用同一个 TP 组。端与云通过同机 TCP 双向传输 hidden 和 residual。实验在中间启动独立的回环 TCP 转发器，上、下行分别按数据到达转发器的时刻延后发送。原生完整模型使用相同转发器连接客户端和流式 HTTP 服务。原生侧上传一次 prompt，然后连续接收 token。分段侧完成会话握手，每次 prefill 或 decode 都上传激活并等待云返回。0 ms 组也经过转发器。

每条轨迹有 16 波请求，每波四个端各提交一条，波内间隔 2 ms 并轮换先后。波间隔分别为 1000 ms 和 100 ms，对应总到达率约 4、40 请求/秒。每端完成同样的 16 道等差数列续写题，贪心生成 8 个 token，忽略 EOS。网络实验的 A1/A2/A3/B token 上限为 16/32/48/64，序列上限为 4/8/12/16。原生的上限与 B 对齐。两边均使用 eager 并关闭前缀缓存。[实验布局](network-layout.json) · [任务和轨迹生成](network_workload.py)

在仓库根目录执行。以下设备序号对应本项目五卡容器。每个后端先在四个组合各预热一轮，接着每个组合运行三轮。四个组合在每轮中的起点按轮次轮换。各轮独立创建请求 ID，服务在同一后端的所有回放之间持续运行。请给 `--basetemp` 使用新的结果目录，pytest 会清理已经存在的同名目录。

回放器在计时前完成 Python 循环垃圾回收。每轮分别比较客户端计划及实际提交时刻，正式轮要求提交偏差的 P95 至多 10 ms、最大值至多 50 ms。最快负载的两波相距 100 ms。这些阈值用于核对回放器是否送达预定负载，模型的 TTFT 与 ITL 目标由具体任务指定。

```bash
python -m pytest -v -s tests/e2e/edge_cloud/test_network_experiment.py \
  --edge-cloud-model "$MODEL" --edge-cloud-devices 0,1,2,3,4 --edge-cloud-tp 4 \
  --edge-cloud-dtype float16 --edge-cloud-network-experiment \
  --edge-cloud-one-way-ms 10 --edge-cloud-repeats 3 \
  --basetemp "$RUN/network-new"
```

测试目录中的 `summary.json` 按时延和负载列出云侧累计 NPU 时间、客户端 TTFT/ITL、每个切分点的队列和 token 对照。云时间的 `cloud_change_pct` 为分段除以原生再减 1，正值表示分段用时更多。每轮的 `link.json` 记录每个方向的转发字节数与实际等待。每轮的 `result.json` 保留客户端时间戳、token ID、解码文本和数列下一项的评分。两侧都使用 `trace-*.jsonl` 中的同一份 token ID 和到达时刻。测量覆盖应用数据的固定传播时延，TCP 握手与确认、链路容量、丢包和抖动均由本机环境决定。

手工运行同机分段服务时，可让云继续监听 7000，另开终端启动以下转发器，然后在端服务使用 `--cloud tcp://127.0.0.1:7001`。对照原生服务时，将转发目标改成其 HTTP 端口，并把客户端的 `--native-url` 指向转发器。

```bash
python "$EXAMPLE/network_link.py" --listen-port 7001 --target-port 7000 --one-way-ms 10
```

### 910B2 五卡历史四请求对照

2026-11-24 在端侧单卡、云侧固定 TP4 的配置上测试了提交 `976e9f8`，使用 CANN 9.1.0、torch-npu 2.10.0.post4 和 Qwen3-0.6B。FP16 的 eager、ACL Graph 和实际 TCP/HTTP 用例均通过。BF16 的正式服务对照逐 token 一致，纯 decode 步在四个 rank 上实际回放了 B 图，逐元素 FP32 对照仍有超差。

当时的服务轨迹切分点为 4、8、16、24。热态轮每种精度各完成四条请求、20 个输出 token。BF16 的固定 A→B 云侧设备时间为 721.41 ms，原生 TP4 为 633.48 ms。FP16 分别为 673.15 ms 和 638.09 ms。两种精度均出现 43 个分段动作和 8 个原生批次。每个入口只有一个请求，轨迹未设置时延预算。

### 910B2 五卡均衡负载实测

2026-11-24 在同一主机用提交 `c35c856` 完成 FP16 网络实验。四端切分点为 2、4、6、8，每轮 64 个请求、512 个输出 token。下表为排除预热后三轮平均的四卡组累计执行时间，变化率以原生为分母。

| 标称请求/秒 | 单向附加时延（ms） | 固定 A→B（s） | 原生 TP4（s） | 分段增幅 |
| ---: | ---: | ---: | ---: | ---: |
| 4 | 0 | 14.210 | 13.543 | 4.9% |
| 4 | 10 | 14.178 | 13.380 | 6.0% |
| 40 | 0 | 10.638 | 3.544 | 200.2% |
| 40 | 10 | 10.912 | 3.504 | 211.4% |

正式回放的 768 对请求全部逐 token 匹配。40 请求/秒、单向 10 ms 时，纯 decode 的分段 A1 平均 1.10 条、B 平均 3.48 条，原生平均 12.32 条。客户端 ITL P95 为分段 1,528.7 ms、原生 91.1 ms。此负载由 16 波请求在 1.506 秒内提交，随后两种服务分别排空各自的队列。

### 四端 128/128 高负载时间线

在 `devserver-swj-1` 上用 FP16、eager 和同一份 Qwen3-0.6B 权重分别回放固定 A→B、原生 TP4。端卡 0 串行运行四个切分点，云卡 4–7 组成一个 TP4。每端 16 条请求，每条输入 128 个 token，固定生成 128 个 token。每个后端先用独立的四请求轨迹预热，再先后回放单向 10 ms 和 0 ms，每个条件正式测一轮。原生保留连续组批，两边使用相同的到达时刻、token ID 和双向 TCP 转发器。

| 单向时延 | 分段累计云时间 | 原生累计云时间 | 分段 / 原生 | 匹配输出 |
| ---: | ---: | ---: | ---: | ---: |
| 10 ms | 189.898 s | 49.055 s | 3.871× | 8,192 / 8,192 |
| 0 ms | 193.119 s | 47.629 s | 4.055× | 8,192 / 8,192 |

10 ms 时，B 调用 2,777 次，累计 148.282 s，A1–A3 共 41.617 s。原生完整模型处理 562 批。纯 decode 批平均包含 3.10 条和 15.21 条请求。分段从首个设备区间到末个设备区间有 31.220 s 未覆盖，其中 24.093 s 与至少一条已经入队、尚未获选的工作单元重叠。累计云时间按每次动作取四个 rank 的设备时间包络，内部空档按所有动作区间的并集计算。两种网络条件各自只有一轮正式观测。

```bash
python -m pytest -v -s tests/e2e/edge_cloud/test_network_experiment.py \
  --edge-cloud-128-timeline --edge-cloud-one-way-ms 10 \
  --edge-cloud-model "$MODEL" --edge-cloud-devices 0,1,2,3,4 --edge-cloud-tp 4 \
  --edge-cloud-dtype float16 --basetemp "$RUN/new-128"
```

导出时，`MEASURED` 指向本次 pytest 输出中同时含有 `design.json`、`edge.jsonl` 和 `trials/` 的目录，`SHORT` 指向上一次短请求实验的归档目录，内含 `summary.json` 和 `raw-trials.tar.gz`。`REPORT` 用于存放本轮输出。下面的工具仅依赖 Python 标准库。

```bash
EXAMPLE=examples/disaggregated/edge_cloud
python "$EXAMPLE/trace_export.py" "$MEASURED" "$REPORT/traces" \
  --trial 40rps-d10-r1 --trial 40rps-d0-r1
python "$EXAMPLE/trace_analysis/recompute_previous.py" "$SHORT" "$REPORT/previous-analysis.json"
python "$EXAMPLE/trace_analysis/analyze_run.py" "$REPORT/traces" \
  --reference "$REPORT/previous-analysis.json" --design "$MEASURED/design.json" \
  --raw-root "$MEASURED" --output "$REPORT/current-analysis.json"
python "$EXAMPLE/trace_viewer/build.py" "$REPORT/traces" \
  --previous "$REPORT/previous-analysis.json" --comparisons "$MEASURED/comparisons.json" \
  --analysis "$REPORT/current-analysis.json" --output "$REPORT/index.html"
```

用浏览器直接打开 `index.html`。页面可按时延和后端选择回放、展开四个 rank、检查各段继承和补入的批成员，并定位最长 ITL 对应的入口等待和 FCFS 队首。云设备、端侧线程和链路可同时活动，各轨道的持续时间可以重叠。

### 128/128 切块与收包对照

`--edge-cloud-chunk-case` 独立控制端侧 prefill 切块和云侧收包方式。默认四个入口的单块上限依次为 16、32、48、64。选择 24 时实际为 16、24、24、24，选择 16 时均为 16。decode 每步始终处理每请求一个 token。逐条收包每次处理一条消息，批量收包每次最多处理 16 条已经可读的消息，随后执行一次调度。连续的有效上传可共用一次 TP 调用，仍按各自的激活、KV 就绪情况进入 FCFS 队列。

下面的命令使用五卡容器内的逻辑卡号。从仓库根目录执行，`MODEL` 指向本机权重，`RUN` 指向本次单独使用的新目录。每次启动服务后用四个请求预热，再用同一条轨迹做三轮正式回放。末尾重新启动原生服务，核对整场实验前后的基线漂移。

```bash
RUN=$(mktemp -d)
EXAMPLE=examples/disaggregated/edge_cloud
mkdir "$RUN/evidence"
for name in native one-default batch-24 one-16 batch-default one-24 batch-16 native-end; do
  condition="$name"
  if [ "$name" = native-end ]; then condition=native; fi
  python -m pytest -q -s -x tests/e2e/edge_cloud/test_network_experiment.py \
    --edge-cloud-model "$MODEL" --edge-cloud-devices 0,1,2,3,4 --edge-cloud-tp 4 \
    --edge-cloud-dtype float16 --edge-cloud-one-way-ms 10 --edge-cloud-repeats 3 \
    --edge-cloud-chunk-case "$condition" --basetemp "$RUN/$name" || exit 1
  python -m examples.disaggregated.edge_cloud.trace_analysis.chunk_case \
    "$RUN/$name/test_balanced_four_edge_networ0" "$RUN/native/test_balanced_four_edge_networ0" \
    "$RUN/evidence/$name.json" || exit 1
done
python -m examples.disaggregated.edge_cloud.trace_analysis.chunk_matrix \
  "$RUN/evidence" "$RUN/evidence/summary.json"
```

在云侧四卡单独空闲时，可实测 B 的 8、12、16 条纯 decode 或混合批，另有 1、4 条的纯 decode 作为参照。微基准复用分段执行器、分页 KV、激活拼接和真实后缀层。每种形状预热四次，再测十二次，输出每个 rank 的设备事件和组时间。以下可见设备编号对应同一个五卡容器。

```bash
ASCEND_RT_VISIBLE_DEVICES=1,2,3,4 python "$EXAMPLE/benchmark_suffix.py" \
  --model "$MODEL" --layout "$EXAMPLE/network-layout.json" --tp 4 \
  --output "$RUN/evidence/suffix.json"
```

`summary.json` 保留各配置三轮的均值、极值和逐轮数值。云时间比以首组三轮原生的均值为分母，每入口 TTFT 和 ITL 同时给出 P50、P95、P99。各条件 JSON 另有端侧 KV 接纳、上传至云接收的等待、实际 TP 上传调用规模、B 冻结时的入口积压和逐 token 一致性结果。

### 910B2 切块与收包实测

2026-11-24 在五卡容器中运行上述实验。每种分段配置回放三轮，表内为相同四卡组的累计云时间均值。开始时的三轮原生为 46.68 秒，所有分段回放之后的三轮原生为 47.36 秒。

| 云侧收包 | 按入口切块 | prefill 上限 24 | prefill 上限 16 |
| --- | ---: | ---: | ---: |
| 逐条 | 195.87 s | 192.02 s | 173.07 s |
| 非阻塞批量 | 136.73 s | 133.18 s | 134.43 s |

在批量收包、上限 24 的配置中，B 平均每轮执行 1,887 批，每批 53.53 ms，合计 101.00 s。首组原生完整模型每轮 562 批，每批含采样 83.06 ms，合计 46.68 s。两侧每轮都覆盖 8,192 个 prefill 位置及 8,128 个 decode 位置。逐请求复核显示，分段的 8,544 个上传步骤均在 B 执行一次。在双方均含 8 条请求的纯 decode 批上，B 平均 54.06 ms（170 批），完整模型平均 83.47 ms（9 批）。三轮中 4,974 个未满的纯 decode B 冻结后，直接入口队列均已取空。

将每种条件的 `design.json`、`trials/` 和对应日志归档为 `$DATA/raw/<条件>.tar.gz`，逐条件 JSON 放在 `$DATA/<条件>.json`。以下命令从原始记录独立核对上传、实际执行成员、位置连续性、原生四个 rank 的前向与采样区间，并按纯 decode 批大小比较单批成本。

```bash
python -m examples.disaggregated.edge_cloud.trace_analysis.suffix_audit \
  "$DATA" "$DATA/suffix-audit.json" native one-default one-24 one-16 \
  batch-default batch-24 batch-16 native-end
```

### 端卡前缀和末层合批

给每个 `vllm-ascend-edge-cloud edge` 服务传入 `--edge-batching` 可同时开启前缀和末层合批，每类最多 16 个请求。省略该开关时两项上限默认为 1。`--edge-prefix-batch` 和 `--edge-tail-batch` 可分别覆盖对应上限，例如 `--edge-batching --edge-tail-batch 1` 仅启用前缀合批。服务每次选择等待最久的端侧调用。前缀只加入同一切分点的就绪请求，末层可加入该端卡上不同切分点已回传的请求。两类调用共用串行 NPU 执行线程。实际批大小受布局中的 token 和序列上限约束，队列较短时直接执行。各端卡独立组批。

每个成员使用自己的位置与分页 KV 表，prefill 可与 decode 一起执行。前缀按行边界还原每个会话的 hidden、residual。末层只对需要输出的会话取最后一行 logits，按各自的温度和随机数状态采样。`edge_batch` 事件包含本次实际调用的成员和主机起止时间。每请求的前缀或末层事件引用同一时间区间，因此一张端卡的 RPC 时间按区间并集或实际调用记录统计。

以下五卡容器命令测量同一条 128/128 轨迹，每个配置各预热一次、正式回放三轮。云侧批量收包上限固定为 16，端侧 prefill 块上限固定为 24。将结果独立保存在新的 `RUN` 目录中。

```bash
RUN=$(mktemp -d)
mkdir "$RUN/evidence"
for spec in 'native native 1 1' 'serial batch-24 1 1' 'combined batch-24 16 16' \
            'tail batch-24 1 16' 'prefix batch-24 16 1' 'native-end native 1 1'; do
  read -r name condition prefix tail <<< "$spec"
  python -m pytest -q -s tests/e2e/edge_cloud/test_network_experiment.py \
    --edge-cloud-model "$MODEL" --edge-cloud-devices 0,1,2,3,4 --edge-cloud-tp 4 \
    --edge-cloud-dtype float16 --edge-cloud-chunk-case "$condition" \
    --edge-cloud-prefix-batch "$prefix" --edge-cloud-tail-batch "$tail" \
    --edge-cloud-one-way-ms 10 --edge-cloud-repeats 3 --basetemp "$RUN/$name" || exit 1
  python -m examples.disaggregated.edge_cloud.trace_analysis.chunk_case \
    "$RUN/$name/test_balanced_four_edge_networ0" "$RUN/native/test_balanced_four_edge_networ0" \
    "$RUN/evidence/$name.json" || exit 1
done
python -m examples.disaggregated.edge_cloud.trace_analysis.edge_matrix \
  "$RUN/evidence" "$RUN/evidence/summary.json"
```

### 910B2 端侧合批实测

2026-11-24 在一张端卡模拟四个入口、四张云卡组成 TP4 的条件下，回放每端 16 条输入 128、输出 128 的请求。同机 TCP 各方向增加 10 ms。每个条件取实际提交偏差 P95 ≤ 10 ms 且最大值 ≤ 50 ms 的前三轮。表中为三轮均值。

| 前缀上限 | 末层上限 | 累计云时间（秒） | B 批数/轮 | 纯 decode 的 B 条/批 | TTFT P95（秒） | ITL P95（毫秒） |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 1 | 130.73 | 1,821.3 | 4.72 | 88.16 | 659.5 |
| 16 | 1 | 73.14 | 931.7 | 9.88 | 51.88 | 377.0 |
| 1 | 16 | 111.70 | 1,435.0 | 6.05 | 73.54 | 697.7 |
| 16 | 16 | 54.31 | 718.3 | 13.48 | 40.90 | 299.5 |

前缀和末层均合批时，累计云时间比逐条减少 58.5%。同组卡上原生 vLLM 完整模型的参照值为 49.59 秒，独立复测为 49.27 秒。合批后的分段用时为原生参照的 1.10 倍。两种端侧调用分别合并每个切分点的就绪前缀和共享端卡上的就绪末层。四台独立物理端会在各自设备上合并末层，其端到端收益需在相应拓扑下测量。

重做到达筛选时，用同一配置重新启动服务并回放同一条轨迹。把每组附加三轮的 `chunk_case` 输出按采集顺序保存为 `<配置>-extra1.json`、`<配置>-extra2.json` 等，与初始六个 JSON 放在同一目录。以下命令按实际提交偏差选取每个配置最早合格的三轮。

```bash
python -m examples.disaggregated.edge_cloud.trace_analysis.edge_matrix \
  "$RUN/evidence" "$RUN/evidence/qualified-summary.json" --qualified
```

### 端侧合批实验的离线时间线

已归档的五卡 128/128 实验可生成单文件 HTML。每个配置有三条入选回放，补测轮次按实际来源和轮号标示。页面内嵌各次端 RPC、云端 TP4 事件、TCP 数据块、每步排队和客户端 token 到达，另附四个实测端侧模块的原文。

从本仓库根目录运行，`DATA` 指向含有原始归档、`SHA256SUMS`、`source-ids.json`、`runtime-source.tar.gz`、`verification.json` 和 `qualified-summary.json` 的完整实验目录。生成器只依赖 Python 标准库。

```bash
python -m examples.disaggregated.edge_cloud.trace_viewer.build_batching \
  "$DATA" "$DATA/index.html"
```

用支持 gzip DecompressionStream 的浏览器打开 `index.html`。点击云层段可查看同一周期各段冻结后的四个入口队列。点击端侧 RPC 可查看真正共用该调用的成员。原生并列模式在各回放首次提交处对齐。汇总页保留全部正式轮次的到达判定。

将网页连同原始日志、核验摘要和实测源码交给其他设备时，可从同一目录生成 ZIP。解压后打开顶层的 `index.html`。

```bash
python -m examples.disaggregated.edge_cloud.trace_viewer.package_batching \
  "$DATA" "$DATA/index.html" "$DATA/../ascend-edge-batching-20261124-with-logs.zip"
```

### 云侧逐级合批容量对照

`--edge-cloud-stage-tokens` 和 `--edge-cloud-stage-sequences` 按 A1、A2、A3、B 顺序设置云侧聚合上限。端进程继续读取 `network-layout.json`，云进程的 `upload_tokens` 保存相同的单请求上传额度。可在 `design.json` 和实际服务输出的 `configuration` 事件中核对两侧配置。原生参照取当档 B 的 token 与序列上限，保留原生连续组批。

在五卡 Ascend 环境中，从仓库根目录运行下面的 2× 对照。`MODEL` 指向本机 Qwen3-0.6B 权重目录。两组均先预热，再回放同一条 128/128 请求轨迹四次。

```bash
RUN=$(mktemp -d)
caps=(--edge-cloud-stage-tokens 32 64 96 128 --edge-cloud-stage-sequences 8 16 24 32)
for mode in native batch-24; do
  edge=()
  if [[ "$mode" == batch-24 ]]; then
    edge=(--edge-cloud-prefix-batch 16 --edge-cloud-tail-batch 16)
  fi
  python -m pytest -s -q tests/e2e/edge_cloud/test_network_experiment.py \
    --edge-cloud-model "$MODEL" --edge-cloud-devices 0,1,2,3,4 --edge-cloud-tp 4 \
    --edge-cloud-dtype float16 --edge-cloud-chunk-case "$mode" --edge-cloud-repeats 4 \
    "${caps[@]}" "${edge[@]}" --basetemp="$RUN/$mode"
done
```

### 910B2 云侧逐级合批容量实测

2026-11-25 在同一张端卡和同一组 TP4 云卡上比较四档容量。四个入口各提交 16 条输入和输出均为 128 token 的请求，单向链路时延为 10 ms。每档的原生完整模型使用与当档 B 相同的 token 与序列上限。每组预热后正式回放四轮，按到达偏差取最先合格的三轮。

| 上限 | 累计分段云时间 s | 相对 1× 降幅 | 同档原生云时间 s | 纯 decode 的 B 条/批 | 分段 TTFT P95 s | 分段 ITL P95 ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1× | 54.11 | 0.0% | 46.58 | 13.39 | 41.32 | 300.9 |
| 1.5× | 47.78 | 11.7% | 34.59 | 14.71 | 34.67 | 227.6 |
| 2× | 44.66 | 17.5% | 25.37 | 15.13 | 30.81 | 226.1 |
| 3× | 43.19 | 20.2% | 23.42 | 15.42 | 28.93 | 222.2 |

从 2× 再放宽到 3× 只多节省 1.47 秒（3.3%）。B 的纯 decode 批从 1× 的平均 13.39 条增至 3× 的 15.42 条，3× 三轮峰值为 21 条。相同上限下，原生一次纯 decode 前向平均包含 30.05 条。

恢复 1× 后的三轮均值为 54.39 秒。3× 的端侧共享末层最多接纳 32 个该长度的会话。四档用于估计性能的 768 个请求次有 98,304 个输出 token，全部与各自容量匹配的原生输出一致。

### 64 会话低 TTFT 配置

在一张端卡共享四个入口的 64 条 128/128 突发请求上，原布局每层有 65 页。页 0 保留，每个请求的完整增长需要 2 页，端卡共享末层只能同时接纳 32 条。把端和云均调到 129 页后，只扩 KV 就把 TTFT P95 从 29.14 秒降到 4.01 秒。

以下端云配对布局对应本轮 TTFT P95 最低且逐 token 与原生一致的配置。三轮均值为 3.95 秒，ITL P95 为 269.6 毫秒，原布局的 ITL P95 为 220.0 毫秒。四入口 prefill 每块最多 24/24/24/24 个 token，云侧 B 上限为 192 token 和 48 条序列。[端侧布局](ttft-layouts/edge.json) · [云侧布局](ttft-layouts/cloud.json)

在前文的五卡容器中，逻辑卡 0 给端，逻辑卡 1–4 给 TP4 云。按前文设置每个终端的 `MODEL`、`EXAMPLE` 和新的 `RUN` 目录。云和端分别执行对应命令。以下直连服务使用本地 TCP，带单向 10 毫秒中继的测量由后面的回放用例启动。

```bash
ASCEND_RT_VISIBLE_DEVICES=1,2,3,4 VLLM_WORKER_MULTIPROC_METHOD=spawn \
  vllm-ascend-edge-cloud cloud --model "$MODEL" --dtype float16 \
    --layout "$EXAMPLE/ttft-layouts/cloud.json" --kv-resident-sessions 64 \
    --tensor-parallel-size 4 --ingress-batch 16 --device-memory-utilization 0.9 \
    --bind 'tcp://*:7000' --events "$RUN/cloud.jsonl"
```

```bash
ASCEND_RT_VISIBLE_DEVICES=0 VLLM_WORKER_MULTIPROC_METHOD=spawn \
  vllm-ascend-edge-cloud edge --model "$MODEL" --dtype float16 \
    --layout "$EXAMPLE/ttft-layouts/edge.json" --kv-resident-sessions 64 \
    --cuts 2 4 6 8 --prefill-chunk 24 --edge-prefix-batch 16 --edge-tail-batch 16 \
    --device-memory-utilization 0.9 --cloud tcp://127.0.0.1:7000 \
    --bind 'tcp://*:7100' --events "$RUN/edge.jsonl"
```

换用其他上下文长度或设备时，`--kv-resident-sessions N` 取现有布局页数与 `1 + N × ceil(max_model_len / block_size)` 的较大值。每个 rank 在启动时核对内存预算。这里额外占用的 KV 为端卡 288 MiB、每张云卡 200 MiB。启动日志中的 `kv_full_context_capacity` 和 `kv_cache_bytes_by_rank` 分别给出容量及张量实际字节数。四台独立物理端可分别按各自并发指定 N，共用的云端按总并发配置。

复现这条负载时，在本仓库根目录用新的输出目录运行。测试每个入口提交 16 条请求，并为每个新服务先预热。

```bash
python -m pytest -q -s tests/e2e/edge_cloud/test_network_experiment.py \
  --edge-cloud-model "$MODEL" --edge-cloud-devices 0,1,2,3,4 --edge-cloud-tp 4 \
  --edge-cloud-dtype float16 --edge-cloud-one-way-ms 10 --edge-cloud-repeats 4 \
  --edge-cloud-stage-tokens 48 96 144 192 --edge-cloud-stage-sequences 12 24 36 48 \
  --edge-cloud-entry-tokens 24 32 48 64 \
  --edge-cloud-kv-resident-sessions 64 --edge-cloud-prefix-batch 16 \
  --edge-cloud-tail-batch 16 --edge-cloud-chunk-case batch-24 \
  --basetemp="$RUN/ttft-split"
```

### Prefill 批容量与首 token 延迟

在 64 会话五卡部署中，原布局对 128-token prompt 需要 6 次端云往返。将含 prefill 批次的 A1/A2/A3/B 物理容量设为 256/512/768/1,024 个 token，四入口可各自上传最多 128 个 token。原生对照使用相同的 1,024 token 与 48 序列上限。[端侧布局](prefill-layouts/edge.json) · [云侧布局](prefill-layouts/cloud.json)

布局的 `tokens` 决定物理行数预算。可选的 `decode_tokens` 限制纯 decode 批次的行数。端和云逐批按实际成员阶段选择额度，混合批使用物理行数预算，序列数和 KV 接纳仍分别检查。A 的接纳会检查全部剩余段，B 的预算计入预留的最深入口成员。使用耗时标定时，应为这份布局重新运行 `profile`。两个布局的分段聚合额度可以不同，握手要求各自声明的入口单请求上传额度相同。

在前文的五卡容器中设置 `MODEL`、`EXAMPLE` 和新的 `RUN` 目录。在两个终端分别运行云和端。这里通过 TCP 直连，单向 10 毫秒的中继由回放测试启动。

```bash
ASCEND_RT_VISIBLE_DEVICES=1,2,3,4 VLLM_WORKER_MULTIPROC_METHOD=spawn \
  vllm-ascend-edge-cloud cloud --model "$MODEL" --dtype float16 \
    --layout "$EXAMPLE/prefill-layouts/cloud.json" --kv-resident-sessions 64 \
    --tensor-parallel-size 4 --ingress-batch 16 --device-memory-utilization 0.9 \
    --bind 'tcp://*:7000' --events "$RUN/cloud.jsonl"
```

```bash
ASCEND_RT_VISIBLE_DEVICES=0 VLLM_WORKER_MULTIPROC_METHOD=spawn \
  vllm-ascend-edge-cloud edge --model "$MODEL" --dtype float16 \
    --layout "$EXAMPLE/prefill-layouts/edge.json" --kv-resident-sessions 64 \
    --cuts 2 4 6 8 --edge-prefix-batch 16 --edge-tail-batch 16 \
    --device-memory-utilization 0.9 --cloud tcp://127.0.0.1:7000 \
    --bind 'tcp://*:7100' --events "$RUN/edge.jsonl"
```

端进程默认按入口上传额度切块。对于 128-token 输入，上述命令只上传一次 prompt。增加 `--prefill-chunk 64` 时分两次，设为 24 时分六次。输入长于 128 时照常分块，每个请求只有最后一个 prefill 块产生首 token。

在仓库根目录，以相同布局和网络时延回放三种分块与原生基线。测试中原生与分段配置各使用一套新服务。

```bash
PROFILE="$EXAMPLE/prefill-layouts"
for MODE in batch-default batch-64 batch-24 native; do
  EDGE=()
  if [[ "$MODE" != native ]]; then
    EDGE=(--edge-cloud-kv-resident-sessions 64 --edge-cloud-prefix-batch 16 --edge-cloud-tail-batch 16)
  fi
  python -m pytest -q -s tests/e2e/edge_cloud/test_network_experiment.py \
    --edge-cloud-model "$MODEL" --edge-cloud-devices 0,1,2,3,4 --edge-cloud-tp 4 \
    --edge-cloud-dtype float16 --edge-cloud-one-way-ms 10 --edge-cloud-repeats 4 \
    --edge-cloud-layout-dir "$PROFILE" --edge-cloud-chunk-case "$MODE" \
    "${EDGE[@]}" --basetemp="$RUN/$MODE" || exit 1
done
```

#### 910B2 五卡实测结果

在一张端卡、四张 TP4 云卡、单向 TCP 增加 10 毫秒的实验中，以相同轨迹在 1.506 秒内提交四入口共 64 条 128/128 请求。每组先预热，表中各项先对每轮计算，再对最先合格的三轮取均值。到达偏差的入选门槛为 P95 ≤10 毫秒、最大值 ≤50 毫秒。

| 配置与分块上限 | TTFT P95（秒） | ITL P95（毫秒） | 累计云时间（秒） |
| --- | ---: | ---: | ---: |
| 此前配置，24 | 3.976 | 273.5 | 25.26 |
| 原云容量，48 | 3.572 | 268.9 | 24.27 |
| 扩大 prefill 容量，24 | 1.905 | 266.4 | 22.88 |
| 扩大 prefill 容量，64 | 0.819 | 262.5 | 22.10 |
| 扩大 prefill 容量，128 | 0.527 | 271.2 | 22.57 |
| 原生 1,024 token / 48 序列 | 9.960 | 92.1 | 22.25 |
| 原生 1,024 token / 64 序列 | 0.350 | 91.9 | 12.48 |

从每请求 6 个块减少到 1 个块，全轮 prefill 上传单元从 384 降到 64。每轮处于 TTFT P95 的实际请求，其累计入口 FCFS 等待由 2.293 秒降至 0.091 秒。新配置全部正式回放的 32,768 个输出 token 中，有 32,768 个与 1,024 token / 48 序列的原生对照相同。

对齐 64 个会话后，本次原生在 TTFT、ITL 和累计云时间上均优于整块分段。48 序列的原生对照与分段 B 的单批上限相同。64 序列的原生对照另外匹配了这次突发的 64 个驻留会话，可用于识别原生运行会话数带来的等待。分段配置都使用每层 129 个 KV 页，扩大 prefill 行预算增加了激活暂存和可用工作区的要求。

在仓库根目录，将 `DATA` 指向包含 `summary.json`、`verification.json`、逐轮 CSV 和 `raw/` 的归档实验目录，用同一份数据生成离线交互页和静态对照图。

```bash
python -m examples.disaggregated.edge_cloud.trace_viewer.build_prefill \
  "$DATA" "$DATA/index.html" --figure "$DATA/ttft-overview.png"
```

单个 HTML 内嵌十种配置的 40 轮数据，可离线打开。进入 `#trace` 选择配置和实际轮号，默认与同轮号的原生同步缩放，也可切换到 64 序列原生。泳道从客户端实际提交延伸至最后一个输出，包含 CPU 输入 RPC、选批与 KV 表准备，端卡前缀与末层 RPC，四个云 NPU rank、TCP 分块、入口队列与 TP 组内部空档。原生调度器未采集内部 CPU 时间。点区间可查原始边界、批号与成员，在 `#request` 可继续查看单请求首 token 路径。所选轮次由浏览器通过 `DecompressionStream("gzip")` 就地解压。静态 PNG 使用 Matplotlib，单独生成 HTML 时可省略 `--figure`。

### 云端激活上传与独立流

在同机 TP 多进程部署中，vLLM 的 `collective_rpc` 将每个端侧消息的 hidden 和 residual 帧交给所有云 rank。原版由 TP0 执行两次 H2D，再分别广播。云布局的以下选项可切换上传路径，默认值均为 `false`。端布局与客户端协议保持兼容。

| 云布局选项 | 执行行为 |
| --- | --- |
| `overlap_uploads` | 各 rank 用各自已经收到的消息，在上传流上提交 H2D。控制器有序异步提交上传和层段。 |
| 再开启 `pack_decode_uploads` | 对本次已收齐、满足驻留预算的纯 decode 消息合并 hidden 和 residual，每个 rank 只发一次 H2D。恢复同步发射层段，保留发段返回时的收包机会。 |
| 打包并开启 `fuse_upload_progress` | 同一条 TP 命令处理输入、收割本 rank 已完成的段、返回就绪快照。控制器汇齐所有 rank 的完成报告，冻结前复查缺失的就绪项，并在有发段位置时再做一次非阻塞收包。 |
| 合并进度并开启 `concurrent_ingress` | 各云 rank 使用单独的发段线程与显式计算流。MP 线程可在当前段发射期间服务上传。控制器收到所有 rank 主机发射完成的确认才冻结下一批。 |
| 打包并开启 `overlap_b_only` | 仅在最近发出 B、尚未收割且没有进行中的 A 链时允许异步直传。其余收包轮次仍按原版同步广播。与 `fuse_upload_progress` 互斥。 |

每次收包最多读取 `--ingress-batch` 条已到达消息。打包直接使用当前集合，单个组的设备存储必须落在每个共享成员已预留的上限内。服务端沿用固定 A→B 顺序与各入口 FCFS，按激活及所需 KV 真正就绪时间排序。每个加入成员都有上传完成事件，计算流在使用激活前等待该事件。单纯增加命令流水深度也会改变下一次冻结时的可见成员数，评估时应同时记录 B 的实际 decode 批宽和各入口等待。

细分计时需在单独回放中开启 `trace_prepare` 和 `trace_upload`。设置 `trace_upload_device_events=false` 可仅测主机，避免在每次 H2D、广播前后插入设备事件。`control_pass` 和 `ingress_cpu` 给出控制器 poll、收包、解包和请求处理边界。`ingress_batch` 记录普通输入命令，`progress_rpc` 记录带输入的合并进度命令。`upload_ranks` 记录各 rank 的主机提交区间与上传流设备事件。对层段、RPC 和设备流分别取时间区间交集，可区分空档内的阻塞和已与计算重叠的工作。设备事件间隔包含流排队与流内空闲，DMA 与模型算子的实际重叠需在设备 profiler 中用同卡的执行区间核对。

### 整轮规划与单次 ACL Graph 回放

未量化 Qwen3 MoE 的四端四云示例、双缓冲回放、可选端侧图与逐轮计时见[跨轮并行实验](moe-cycles/README.md)。原有布局中未设置的新开关均保持关闭。

在云布局启用 `frozen_cycle_graph: true`，将 `early_a2` 设为 `false` 并将 `graph_shapes` 设为 `[]`。调度器在提交首段前锁定各入口 FCFS 成员、KV 页表和段行号。之后就绪的成员留到下一轮。纯 decode 按起始入口选择一个已捕获的后缀图，每个 TP rank 回放一次。含 prefill 的轮次沿用相同的冻结计划，逐段 eager 执行。

图使用定宽缓冲区。新增成员预先写入保留行，段末在图内将有效的上游结果拷贝进下段前缀。每行的当前位置控制可见 KV，填充行使用保留的第零页。当前单页需容纳最大 decode 批宽。带耗时预算的布局需要另行标定整轮图。

Ascend 910B2 的段边界由 Ascend C 时间戳核测量。源码构建会将其编入内核库。已有 wheel 安装可从仓库根目录执行以下命令，并将生成的共享库放在运行所用的 `vllm_ascend/edge_cloud/cycle_graph.py` 旁。

```sh
cmake -S examples/disaggregated/edge_cloud/cycle_stamp -B build/cycle_stamp -DSOC_VERSION=Ascend910B2
cmake --build build/cycle_stamp
cp build/cycle_stamp/lib/libedge_cloud_cycle_stamp.so vllm_ascend/edge_cloud/
```

单卡长度跨页测试入口为 `tests/e2e/edge_cloud/check_cycle_fia.py`。模型测试入口为 `tests/e2e/edge_cloud/check_cycle_model.py MODEL --tp 4`。日志中的 `graph_serial` 在每个 rank 上逐轮递增，一轮中的各段共享该序号。

在启用整轮图的云布局 JSON 中用 `cycle_boundary` 选择继承激活的交接方式。端侧合批由各端的 `--edge-batching` 单独控制。

| 配置 | 行布局与选图 |
|---|---|
| `"cycle_boundary": "masked"`（默认） | 每个入口一张后缀图，有效行紧凑排列，图内按掩码复制到下一段。 |
| `"cycle_boundary": "exact", "cycle_exact_shapes": [[1,2,3,4],[1,2],[2]]` | 每个数组是从本轮首段到 B 的各段有效行数。命中时按实际形状直写，缺省形状走原紧凑掩码图。列出的形状在启动期捕获。 |
| `"cycle_boundary": "reserved"` | 上游写入下游预留行，新入口从上一段的物理容量之后追加。当前批次超出追加区时选择扩容直写图，保留已冻结的全部成员。 |

两种直写路径使用 dense Qwen3 的无偏置残差算子、矩阵乘指定输出与原地 TP 归约。使用前按本文的 `decode_boundary/build.py` 构建并安装 `edge_cloud_norm_out.so`。固定区方案在主机按有效行号恢复 B 的逻辑输出顺序。扩容图每段最多新增“本段逻辑容量减一”行，物理容量须能放入保留 KV 页和云端 token 工作区。完成日志的 `cycle_boundary` 与 `physical_rows` 是该轮实际选择的图路径和物理行数。输入设备搬运、算子内部工作区、TP 通信和最后的设备到主机回传另行计量。
