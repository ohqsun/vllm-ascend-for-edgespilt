# 端云推理实验与离线时间线

从含有本套脚本的 vllm-ascend 源码根目录运行。实机回放需要 Linux Ascend 环境、与当前分支兼容的 vLLM / vllm-ascend、CANN、torch-npu、pytest 和本地模型。本次验证使用 Qwen3-0.6B。配置检查、重新导出和生成网页只需 Python 3.10+ 标准库。阅读已有结果只需支持 Canvas 的浏览器，读取 gzip 还需要 DecompressionStream，或先解压 JSON。

## 第一次运行

1. 复制本目录的 default.json 为 experiment.json。也可以打开 timeline.html，展开“编辑下一次测试的配置”，修改后下载。设备编号使用服务进程能枚举的编号。
2. 从仓库根目录运行下面的命令。输出位置选一个新目录。两个服务条件依次使用相同的云卡和同一份请求文件。每个条件各自启动、预热，完成全部正式回放后退出。
3. 打开结果目录的 timeline.html，选择一个或多个 .timeline.json.gz。后续可在同一页面继续选择其他实验文件。发给别人时复制网页与所需数据即可。

~~~bash
python -m examples.disaggregated.edge_cloud.bench check experiment.json
python -m examples.disaggregated.edge_cloud.bench run experiment.json runs/experiment-01 --model /path/to/Qwen3-0.6B
~~~

## 如何改实验

| 参数 | 含义 |
|---|---|
| client_cuts | 按逻辑客户端 edge1、edge2 等顺序配置切点，允许多个客户端使用同一切点。 |
| edge_groups | 每项为一个端服务，设置 device 与负责的 cuts。每个已配置的切点归属一个端服务。 |
| cloud_devices | 按 TP rank 的顺序列出云侧可见设备，TP 大小等于数组长度。已知宿主机映射时可另填顶层 physical_cloud 作为展示标签。 |
| layout | 端云共用的 cuts、每段 tokens / sequences、upload_tokens、reserve_tokens、KV blocks、block_size、inflight、max_model_len 等，完整字段由服务的 Layout 校验。 |
| workload | requests_per_client 决定各端请求数，允许为 0。prompt_tokens / output_tokens 为输入与生成长度。wave_interval_ms 是相邻波次间隔，slot_interval_ms 是同波相邻发起槽的间隔。每波在有余量的各端各取一个请求，轮换首发端。两个间隔都为 0 可测突发。 |
| one_way_ms | 可填多个单向延迟，如 [0,5,10]。两个方向各施加一次。异构走端服务到云服务的 TCP 转发，原生走客户端到原生服务的 HTTP 转发；两者的协议与消息数量不同。 |
| warmup_tokens / repeats / timeout_s | 每个活跃客户端取一条预热请求，预热的单向延迟为 0；warmup_tokens 为 0 时跳过。每个正式延迟值都运行 repeats 次。timeout_s 是单次回放超时。 |
| cases | 每个条件有唯一 id。fixed-ab 可配置 cloud_layout、prefix_batch、tail_batch、ingress_batch、prefill_chunk。端侧两个 batch 默认都是 1。native 可选 native_mode 为 eager 或 graph。 |

要比较整轮图的两种回收方式，可复制同一个 fixed-ab 条件，在第二个条件的 `cloud_layout` 中增加 `"retire_cycle_together": true`。该选项默认关闭，适用于 `frozen_cycle_graph=true`、`fuse_upload_progress=false`。开启时，每个纯 decode 图轮使用一次 TP 集合 RPC，等待各 rank 的最终拷回事件并取回有序的逐段记录及 B 输出。含 prefill 的轮次仍走逐段执行和回收。
| model / dtype / memory_fraction | 全部条件共享的模型目录、计算精度和显存比例。原生连续组批使用公共 layout 的最终段 token 与序列上限。单独放大异构上限时请记录这项对照差异。 |

下面的 cases 可在同一个实验中比较逐段、整轮掩码图和原生。精确形状图与预留行图使用现有服务的 cycle_boundary 和 cycle_exact_shapes 配置。

~~~json
[
  {"id":"staged","backend":"fixed-ab","prefix_batch":16,"tail_batch":16},
  {"id":"masked","backend":"fixed-ab","prefix_batch":16,"tail_batch":16,"cloud_layout":{"frozen_cycle_graph":true,"cycle_boundary":"masked"}},
  {"id":"native","backend":"native","native_mode":"eager"}
]
~~~

四端全切 2 时，把 client_cuts 改为 [2,2,2,2]，layout.cuts 改为 [2]，tokens 和 sequences 各保留一个值，edge_groups 中为切点 2 指定一个端执行器。本实现按切点路由，同切点由一个端进程服务。改变异构拓扑可另存配置，再在同一网页载入两套结果。仅改变 cloud_layout.tokens 时，显式设置两侧一致的 upload_tokens，确保同一入口的上传上限匹配。

要自行指定每个请求的输入、输出长度和到达时刻，将整个 workload 替换成下例。相对路径以配置文件所在目录为起点。保留原始 JSONL 字节和 SHA-256，支持混合长度。

~~~json
{"trace_file":"arrivals.jsonl"}
~~~

每行一条请求。edge 与 client_cuts 对应，prompt_ids 使用实际模型的 tokenizer。固定工作量实验使用 ignore_eos=true。可选字段包括 temperature、seed、ttft_ms、itl_ms。

~~~json
{"request":"r1","at_ms":0,"edge":"edge1","cut":2,"prompt_ids":[40,11,41],"max_tokens":16,"ignore_eos":true,"temperature":0,"seed":0}
~~~

## 文件和重建

| 输出 | 内容 |
|---|---|
| config.json、environment.json、trace.jsonl | 本次配置快照、软件环境、完整正式工作负载。 |
| cases/条件/design.json | 实际配置的端云布局、路由、设备、TP、模型和版本信息。 |
| cases/条件/trials/后端/轮次 | 客户端 token 和接收时间、链路分块、设备计量与本轮云 / rank 事件。服务启动日志和端侧事件在条件目录。预热单独保留。 |
| results/*.timeline.json.gz | 一次正式回放一份，可独立打开和配对。包括请求步、实际云批次成员、设备区间、队列、链路与配置。 |
| results/*-metrics.csv | 每个实际回放和逻辑客户端一行。含 TTFT / ITL P95、ITL 样本数和云时间。整轮云时间在同轮的各行重复，汇总时按轮去重。 |
| results/timeline.html | 离线通用查看器，可长期使用同一份。 |

从现有原始目录重建时，可以给出整个 suite，或给出含 design.json 和 trials/ 的单个历史条件目录。重建会替换指定输出目录中的同名派生文件。不同实验用不同的输出目录，保留原始日志。

~~~bash
python -m examples.disaggregated.edge_cloud.bench export runs/experiment-01 shared/experiment-01
python -m examples.disaggregated.edge_cloud.bench viewer shared/timeline.html
~~~

## 网页与指标

- 一条泳道对应实测事件，主回放和对照各自在首次客户端提交时计零。页面支持选任意两个条件、实际重复轮、实际云周期、相位或请求步。可拖选总览、放大、平移、点选批次、定位最大内部空档与首 token 窗。未采集的原生 CPU 调度与网络分块显示为缺测。
- 队列深度按实际入队及首次获选记录构建。端 RPC 记录前缀和末层调用跨度。云端规划与提交采用主机打点。TP 组与各 rank 采用设备事件。链路记录代理读写分块。来源间可能重叠。查看请求步可以看到 KV、就绪、排队、选入、发回、采样等逐步时间戳，以及所属动作索引。
- 云时间按每个实测动作的 TP 组跨度累计，多个 rank 同时执行只计一次。墙钟空档来自区间并集的补集。页面区分前导、轮内、轮间和尾部，原生以批次号作为轮号。端卡 RPC 跨度包含主机和设备等待，不能直接解释为 NPU 核心忙时。
- 默认对原生按请求轨迹、单向延迟、重复序号、TP、模型路径、精度和已知 checkpoint 标识配对。手动指定对照时会显示已知差异，并核对各请求完整输出 token 是否相同。设备内核模式、缓存和每段容量可从“实验配置与计时来源”核查。早期日志可能缺少部分元数据。
- 交换格式沿用 trace_export 的 schema 1。单位为 ms，origin_ns 以十进制字符串保留。requests[].steps、actions[].ranks、link_chunks 分别按 step_columns、rank_columns、link_chunk_columns 解释。actions[].members 为 [请求索引, 工作步]，inherited 为继承的前缀成员数量。trace_sha256 比较完整输入文件，workload_sha256 在能取得原始轨迹时比较去除切点字段的规范化工作负载。仅有均值或不带起止时间的旧测试无法重建该时间线。
