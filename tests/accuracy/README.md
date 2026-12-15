# Qwen4 精度回归

从仓库根目录执行，依赖 Python 3.10+ 标准库。框架不启动或停止服务、不拉取镜像或权重、不修改推理配置。**共享设备上只运行离线命令。**

## 离线 CI

```bash
python3 -B -m unittest discover -s tests/accuracy -t . -v
python3 -B -m tests.accuracy plan isolation
python3 -B -m tests.accuracy plan p40
```

单测阻断 HTTP 客户端，使用模拟的分词和生成结果覆盖报告生成、损坏响应、容限和分歧定位。`reference.py` 提供 QSA 同分选组、单行 GDN、四路 HC 和 PLE 单头哈希的标量参考。使用 Python 浮点和显式 FP16 检查点，未模拟设备全部舍入细节。这些单测只验证参考计算和框架。实际 QSA 的 PyTorch CPU 用例仍走 [check_cpu.sh](../../scripts/check_cpu.sh)，该命令需要 Docker，单独运行。GDN、HC、PLE 真机差分尚未接入。

## 计划与判据

| 套件 | 依次发出的请求 | 主要检查 |
|---|---|---|
| basic | 算术、中文抽取、Python 表达式 | 严格短答案，不执行模型输出 |
| boundary | 2048、4096、81920 前后以及 49152 输入 | 不同配置的首个分歧。单次运行只检查响应结构与重复，未验证开放式回答语义 |
| retrieval | 4K、16K、32K、64K、128K、192K、256K 各做单针、三针和跨段加法 | 21 次请求。窗口包含 256 个输出预算，允许提前 EOS |
| isolation | 短 A → 256K 三针 → 短 A → 128K 三针 → 短 A | 同一服务内比较三次 A，需独占服务且不重启，不能混入其他流量 |
| p40 | 240+16 → 16128+16 → 261888+256 → 240+16 → 4096+4096 | 复用 P40 fast 输入构造，强制输出长度，核对历史输入与生成 ID 哈希及检索首行 |

`p40.json` 来自原工程 P40 fast 五条请求，哈希为紧凑 JSON 整数数组的 SHA-256。历史回归用相同站点记录、位置和输出预算。为获取概率，当前使用非流式接口并请求 Top-5，不能据此复现旧计时。历史结果仅用于发现行为变化。固定数字样例也无法代替通用质量评测。

## 有设备时手动运行

仅在确认服务空闲、有测试授权和资源监控后使用。客户端只连本机 8000 端口，拒绝重定向且禁用代理。接口需要支持 `/tokenize`、`/v1/completions`、返回 token ID 和以 `token_id:N` 为键的 Top-5 logprobs。每次 HTTP 操作超时 1800 秒。长测可能占用双芯数十分钟。先用 basic 检查接口。

```bash
python3 -m tests.accuracy run basic --profile D --allow-inference
```

更换套件名称可单独运行其他计划。每个套件都需要显式授权参数。报告放在 `results/accuracy/`，仅本地保存。含生成 token ID 和概率，可还原部分内容，不要作为公共 CI 工件上传。异常中断不生成完整报告。不要仅依据旧报告判断本次是否通过。

| 标签 | 事先部署的服务 | 比较目标 |
|---|---|---|
| A | 同一 W8A8 权重的独立参考，Eager、关闭 MTP | A 与 B 检查适配差异 |
| B | 当前优化实现，Eager、关闭 MTP | B 与 C 检查图模式 |
| C | ACLGraph、关闭 MTP | C 与 D 检查 MTP |
| D | 当前公开 TP2 配置 | 重复 D 与 D 检查确定性 |
| FP16 | 对应浮点参考 | 与 A 对比量化差异，生成分歧本身不能量化质量损失 |

标签由操作者声明，不会切换或证明服务配置。目前公开脚本只提供 D，其他配置需另行准备。对比时保持模型、分词器、请求顺序和采样参数一致，每组使用新进程。比较窗口容量时可对两个实例分别运行 boundary。该套件在 49152 输入后只生成至多 32 个 token，覆盖历史第 9 个 token 分歧位置，未复现 P27 的 16384 长生成。

## 离线比较两份报告

```bash
python3 -m tests.accuracy compare "$BASELINE_JSON" "$CANDIDATE_JSON" --atol 0.001
```

输入哈希不同或缺少概率时拒绝比较。输出从第 1 个 token 开始编号，比较候选 ID 集合和同 ID 的 logprob 绝对差，检查到首个生成分歧位置为止。默认容限 0.001 是初始筛查策略，需结合重复运行校准。接口不提供全词表原始 logits。非 P40 请求中同一 32-gram 出现至少 4 次会提示复查。P40 强制忽略 EOS，单独记录重复次数并按历史哈希验收。

退出码 0 表示当前计划的检查通过，1 表示行为差异或答案未通过，2 表示命令、数据或接口不可用。对比结果还需结合近似同分、截断和量化差异分析。普通 CI 只接入离线单测，硬件任务需独占资源并独立授权。

## 离线算子对照

[reference.py](reference.py) 接收小规模 CPU 样本。运行离线单测可以验证判定逻辑，当前没有从设备采集张量。HTTP 返回的候选 logprob 无法替代算子输出。

- **HC 和 GDN** 用相同输入分别产生旧内核、独立参考和待测输出。承诺逐值复现的路径先严格对比旧内核，再用 `check_values` 对照独立参考。逐元素检查 `|实际值 - 参考值| ≤ atol + rtol × |参考值|`，默认不允许超差。即使显式允许少量超差，最大绝对误差仍受 `max_abs` 限制。非有限误差直接失败。按算子、数据类型和输出分别校准阈值，单测参数只用于构造边界。
- **缓存隔离** 在调用前后分别复制物理行，按小端 FP16 保存为不可变 bytes。用独立页表推导允许写入的行号，不能根据实际变化反推。向 `check_cache` 传入两份快照和预期写入的行号到参考向量的映射。每个目标行单独判断，其他行逐字节保持原样。快照可发现残留变化，无法发现写入后又恢复原值的操作。只适用于等宽 FP16 行。
- **QSA 和 PLE** 对确定的索引、位置、掩码与编码要求精确相等。`check_selection` 仅检查无序 Top-K 成员，允许同分替换。要求有序的路径还需单独比较顺序，不能用成员通过代替有序 ID 验收。

设计参考了 PyPTO-Lib 的 [逐输出比较器](https://github.com/hw-native-sys/pypto-lib/blob/c9e13c9a489d78d937b6b530480ee29f86d51b51/golden/validation.py) 和 [原地缓存检查](https://github.com/hw-native-sys/pypto-lib/blob/c9e13c9a489d78d937b6b530480ee29f86d51b51/models/qwen3_8_27b/utils.py)，以及 vLLM-Ascend 的 [HC 双重对照](https://github.com/vllm-project/vllm-ascend/blob/7cb14fdbae7449748fa7023c9074bc6b2cf5ac9a/tests/e2e/nightly/single_node/ops/singlecard_ops/triton/test_qwen4_exp_hc.py) 和 [误差上限](https://github.com/vllm-project/vllm-ascend/blob/7cb14fdbae7449748fa7023c9074bc6b2cf5ac9a/tests/e2e/nightly/single_node/ops/singlecard_ops/triton/dcp_test_utils.py)。这些项目的默认容差不代表 310P 上的验收标准。
