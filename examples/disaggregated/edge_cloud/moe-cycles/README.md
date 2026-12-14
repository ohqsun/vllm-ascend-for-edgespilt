# Qwen3-30B-A3B 的跨轮调度实验

[实验结果与逐项对照](RESULTS.md) 汇总了 30 种配置的 41 次完整回放。可以从 [逐场记录](runs.csv) 查找实际源码提交和各入口 ITL，从 [开关前后对照](changes.csv) 查找每项改动使用的对照组、直接指标及整场效果。

本例面向 vLLM 0.23.0、配套的 vLLM-Ascend、未量化 BF16 权重和支持片段计时的 Ascend 910B2。先按[主说明](../README.md)安装插件并构建 cycle_stamp。端与云需要相同权重、模型版本和带有 cycle_kv_mask 的注意力实现。四个入口为 2、4、6、8，前缀和第 48 层由端侧负责。云端 A1、A2、A3、B 覆盖 3–4、5–6、7–8、9–47 层。

## 在两个主机上启动

每台主机在进程可见的 4 张卡中编号 0–3。先为当前作业分配空闲卡。两份布局的 KV 页数按每端 16 会话、云端 64 会话、2,048 token 上下文配置，零号页供掩码填充使用。模型位置和可达的云端地址通过环境变量 MODEL 和 CLOUD_IP 传入。以下命令从仓库根目录执行。

云主机运行一个 TP4 服务。层段均复用该执行器。

```bash
export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3
python3 -m vllm_ascend.edge_cloud cloud --model "$MODEL" --dtype bfloat16 \
    --layout examples/disaggregated/edge_cloud/moe-cycles/cloud.json \
    --bind "tcp://$CLOUD_IP:28420" --tensor-parallel-size 4 \
    --device-memory-utilization 0.9 --ingress-batch 16 --events cloud.jsonl
```

端主机在四个 TP1 进程上分别运行一个切点。以下示例直连服务。若用跨主机计时代理，改用代理给出的云地址。回放工具对四个端的本地地址依次传入 edge1 至 edge4。

```bash
for i in 0 1 2 3; do
    ASCEND_RT_VISIBLE_DEVICES=$i VLLM_PORT=$((28500+20*i)) \
    python3 -m vllm_ascend.edge_cloud edge --model "$MODEL" --dtype bfloat16 \
        --layout examples/disaggregated/edge_cloud/moe-cycles/edge.json \
        --cuts $((2*i+2)) --cloud "tcp://$CLOUD_IP:28420" \
        --bind "tcp://127.0.0.1:$((28425+i))" --device-memory-utilization 0.9 \
        --edge-prefix-batch 16 --edge-tail-batch 16 --events "edge$i.jsonl" &
done
wait
```

## 逐项对比

上面两份示例布局打开下表的八个选项。复核指定实验时，请按 [配置目录](profiles.json) 的父子关系生成完整布局。目录也收录了尚未完成端云回放的配置。运行下列命令可查看全部配置并生成 B00 和 B10，输出目录须尚不存在。

```bash
P=examples/disaggregated/edge_cloud/moe-cycles
python3 "$P/profiles.py"
python3 "$P/profiles.py" b00 --output layouts/b00
python3 "$P/profiles.py" b10 --output layouts/b10
```

将两台主机的 `--layout` 分别指向对应编号的 `cloud.json` 和 `edge.json`。B00 保留冻结掩码图和端侧合批。B10 在下表基础上还启用了端侧多行预热、图内时间戳复用和完成通知。实际跨机实验除 B24 外均经过端机计时代理，代理由回放工具提供。每次更换配置都重启相应服务、重新捕获并独立预热。

|位置|开关|改变的行为|
|---|---|---|
|云|retire_cycle_together|同步版用一条 RPC 等最后一个栅栏并取回整轮记录与 B 输出|
|云|overlap_uploads|本机 MP 已把相同输入发给各 rank，各卡独立上传，跳过额外广播|
|云|pack_decode_uploads|同一接收批内纯 decode 满足存储预算时，共用一次上传和事件|
|云|async_cycle|提交后不阻塞到图结束。下载流等待事件，各 rank 分别报告完成，控制器收齐全部结果才发出|
|云|cycle_lookahead|允许另一个独立纯 decode 计划在途，最多占用两个槽|
|云|compact_cycle_inputs|共享两块按数据类型分组的元数据传输，合并同一存储中连续的激活行|
|端|edge_prefix_graph|同切分点的纯 decode 使用可容纳活跃行的最小图|
|端|edge_tail_graph|贪心纯 decode 末层和 argmax 一起回放，随机采样沿用 eager|

## 地址和完成条件

每个 TP rank 按 A1、A2、A3、B 起点各捕获一张后缀图。双槽模式为每个起点再捕获一张地址独立的图，轮序号决定槽号。每张图保留各段的 hidden、residual、位置、块表、槽映射和输出，host 侧固定页内存也按槽隔离。压缩选项只合并传输，各层段的逻辑页表仍独立。分段 KV 按会话和层常驻原设备。B10 在一条计算流上顺序回放两轮，准备流只写空闲槽。实验性 `cycle_device_handoff` 通过两条计算流之间的图内事件保证顺序，需要图外校时。

只对已就绪且已保留 KV 的请求做计划。当前轮中的请求必须等自己的结果采样和下一次上传，不能同时进入提前规划的下一轮。B10 遇到 prefill 时排空已提交图，交回逐段路径。B12 起还可通过 `eager_cycle` 在一条 TP 命令中下发整轮预填或混合批。异步完成允许 rank 先后抵达，部分完成不能触发全组发布或提前覆盖地址。槽内输入引用保持至下载事件完成。取消后仍要保证已提交的 KV 和输出在设备消费完前有效。

MoE 每段按检查点层名找到对应专家。直接输出到下段缓冲区的 dense 专用模式对 MoE 不可用。掩码图仍包含图内的有效行交接。端侧各图使用 1、4、8、16 行的容量，按布局自动限制。超限、混合批和 prefill 退回通用路径。

## 逐轮复核

在 cloud.jsonl 中按 cycle、stage、rank 关联 plan 与 completed。相邻两轮都要求纯 decode，预热单独剔除。取上一轮 B 的 tick_end 到下一轮首个真实层段的 tick_start。对每张卡分别做差，910B2 的计数周期为 20 ns。每对先求四卡均值再汇总。跨 rank 时间映射可辅助查看主机位置，跨卡最早开始和最晚结束的间隔在时钟漂移时可能被截成零。

检查同一轮各 rank 的 graph_serial、graph_slot、继承成员及每请求工作步。ready、enq、freeze、v、rank_enter、staged、replay_issued 描述与前轮 B 的相对先后。主机调用跨度包含等待，不能与设备轨迹简单累加。

在独占测试环境运行以下命令。history 检查使用回放工具保存的 trace 和客户端 result，要求前四个请求依次属于四个切点，每个输入、输出各 1,024 token。它在完整 TP4 参考模型上重放真实 KV，分别核对变长 eager、定宽 eager、双槽和重放的贪心结果。连续预置输入的双图微测只用来评估提交之间的设备时间。

```bash
python3 -m pytest -q tests/ut/edge_cloud
python3 -m pytest -q tests/e2e/edge_cloud/test_upload_stream.py \
    tests/e2e/edge_cloud/test_edge_graph.py --edge-cloud-model "$MODEL" --edge-cloud-devices 0
HCCL_DETERMINISTIC=strict LCCL_DETERMINISTIC=1 \
python3 -m tests.e2e.edge_cloud.check_cycle_history "$MODEL" trace.jsonl result.json history.json \
    --kernel-report kernels.json --pair-report pairs.json
```
