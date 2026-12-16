# Qwen4 精度回归

从仓库根目录执行，依赖 Python 3.10+ 标准库。框架不启动或停止服务、不拉取镜像或权重、不修改推理配置。**共享设备上只运行离线命令。**

## 离线 CI

```bash
python3 -B -m unittest discover -s tests/accuracy -t . -v
python3 -B -m tests.accuracy plan isolation
python3 -B -m tests.accuracy plan p40
```

单测阻断 HTTP 客户端，使用模拟的分词和生成结果覆盖报告生成、损坏响应、容限和分歧定位。`reference.py` 提供 QSA 同分选组、单行 GDN、四路 HC 和 PLE 单头哈希的标量参考。使用 Python 浮点和显式 FP16 检查点，未模拟设备全部舍入细节。这些单测只验证参考计算和框架。QSA 和 GDN 的分片测试通过 [check_cpu.sh](../../scripts/check_cpu.sh) 在本地 Docker 镜像内用 CPU 单独运行。GDN、HC、PLE 真机差分尚未接入。

### GDN 多芯分片检查

在仓库根目录执行 `scripts/check_cpu.sh`，使用 release 时执行 `QWEN4_IMAGE=release scripts/check_cpu.sh`。测试调用当前实现的 `_bounded_prefill`，不占用 NPU。

- 按 TP2、TP4、TP8、TP16 的本地头数构造输入，覆盖 1、63、64、65、127、128、129、255、256 个 Token。检查完整块长度、尾部每个 Token 的调用顺序、临时槽形状和调用前后原状态是否一致。另测图捕获、多序列、头数或类型不匹配时的回退。
- 对同一组随机输入，使用 CPU 递推逐步写回 FP16 状态。将各分片的输出和末状态拼回后，与不分片的 32 头参考逐元素比较。该检查只验证分片和状态传递，不覆盖真实 310P 算子或跨芯通信。

## 计划与判据

| 套件 | 依次发出的请求 | 主要检查 |
|---|---|---|
| basic | 算术、中文抽取、Python 表达式 | 严格短答案，不执行模型输出 |
| parallel | 3 道基础题、255/256/257、2047/2048/2049、4097、8K 聊天检索、重复算术题 | 比较 TP2 专用与通用路径。边界题检查生成一致性，检索题检查整段答案和自然停止，最后一题比较首尾输出和概率 |
| continuation | 原版 7,936 个输入 Token 的裸文本补全，最多生成 256 个 Token | 独立复现续写行为。检查整段答案和重复，保留失败退出码 |
| concurrent | 算术题 → 串行复述四组不同的数字 → 同时复述相同四组数字 → 算术题 | 单引擎、独占服务，须从 `/metrics` 观察到四个运行中的请求。逐条比较输入哈希及输出 ID，首尾检查算术题概率 |
| long256 | 短 A → 8K → 短 A → 256K → 短 A | 从中文长文的开头、中间和结尾找出三个校验码，核对短请求状态 |
| boundary | 2048、4096、81920 前后以及 49152 输入 | 不同配置的首个分歧。单次运行只检查响应结构与重复，未验证开放式回答语义 |
| retrieval | 4K、16K、32K、64K、128K、192K、256K 各做单针、三针和跨段加法 | 21 次请求。窗口包含 256 个输出预算，允许提前 EOS |
| isolation | 短 A → 256K 三针 → 短 A → 128K 三针 → 短 A | 同一服务内比较三次 A，需独占服务且不重启，不能混入其他流量 |
| p40 | 240+16 → 16128+16 → 261888+256 → 240+16 → 4096+4096 | 复用 P40 fast 输入构造，强制输出长度，核对历史输入与生成 ID 哈希及检索首行 |

### 聊天问答与原始续写

- `basic`、`parallel`、`concurrent`、`long256`、`retrieval` 和 `isolation` 中的问答都使用当前服务的单轮聊天模板，设置 `enable_thinking=False`。长题用 `/tokenize` 提取用户消息前后的模板 Token，填充气象记录时为它们留出位置。档案的绝对 Token 偏移、输入总长度和输出预算不变。模板缺失或消息边界无法唯一定位时直接报错。仍通过 `/v1/completions` 提交 Token ID，未添加换行停止词。边界题的开放式续写、`continuation` 和 `p40` 不加模板。
- 问答要求 `finish=stop`，并检查完整输出。去掉首尾空白后，`format_ok` 记录与标准字符串是否完全一致。`answer_ok` 对三个校验码允许中英文逗号、逗号两侧的空格或制表符。漏项、错序、额外解释、重复整行和数字内部空格均不通过。仅分隔符格式不同不会导致验收失败。开放式续写无标准答案，`format_ok=null`。
- 需要复查历史过度生成时，在各自的 `parallel` 请求结束后、停服前另跑 `python3 -B -m tests.accuracy run continuation --profile D --allow-inference`，通用路径改用 `--profile generic`。这份报告单独比较。即使第一行正确，后续重复也会返回 1。只有历史 `p40` 验收沿用首行判分及完整输出哈希。

`p40.json` 来自原工程 P40 fast 五条请求，哈希为紧凑 JSON 整数数组的 SHA-256。历史回归用相同站点记录、位置和输出预算。为获取概率，当前使用非流式接口并请求 Top-5，不能据此复现旧计时。历史结果仅用于发现行为变化。固定数字样例也无法代替通用质量评测。

## 有设备时手动运行

仅在确认服务空闲、有测试授权和资源监控后使用。客户端只连本机 8000 端口，拒绝重定向且禁用代理。接口需要支持 `/tokenize`、`/v1/completions`、返回 token ID 和以 `token_id:N` 为键的 Top-5 logprobs。HTTP 请求超时默认为 1,800 秒，输入达到 128K 的生成请求为 5,000 秒。长测可能占用双芯数十分钟。先用 basic 检查接口。

```bash
python3 -m tests.accuracy run basic --profile D --allow-inference
```

更换套件名称可单独运行其他计划。每个套件都需要显式授权参数。报告放在 `results/accuracy/`，仅本地保存。含生成 token ID 和概率，可还原部分内容，不要作为公共 CI 工件上传。异常中断不生成完整报告。不要仅依据旧报告判断本次是否通过。

| 标签 | 事先部署的服务 | 比较目标 |
|---|---|---|
| A | 同一 W8A8 权重的独立参考，Eager、关闭 MTP | A 与 B 检查适配差异 |
| B | 当前优化实现，Eager、关闭 MTP | B 与 C 检查图模式 |
| C | ACLGraph、关闭 MTP | C 与 D 检查 MTP |
| generic | 强制通用路径的 TP2，目标图回放和 MTP K=1 | 与 D 对比通用实现 |
| D | 默认 TP2 专用配置 | 重复 D 与 D 检查确定性 |
| FP16 | 对应浮点参考 | 与 A 对比量化差异，生成分歧本身不能量化质量损失 |

标签由操作者声明，不会切换或证明服务配置。通用路径还可用 `QWEN4_MODE=eager`、`graph` 和 `eager-mtp` 进行消融。对比时保持模型、分词器、请求顺序和采样参数一致，每组使用新进程。比较窗口容量时可对两个实例分别运行 boundary。该套件在 49152 输入后只生成至多 32 个 token，覆盖历史第 9 个 token 分歧位置，未复现 P27 的 16384 长生成。

## 双芯模拟通用路径

使用同一套镜像、已核验权重和代码。若用 release 镜像，两次启动均需先设置 `export QWEN4_IMAGE=release`。对照用例是确定性贪心生成，最大请求预算 8192 tokens。两种配置的 Prefill 分块、缓存和算子也有差异，比较结果反映整条路径的差异。两芯无法检验四芯以上的实际分片和通信。

1. 确认资源充足、双芯空闲、端口没有其他服务。在服务终端执行 `unset QWEN4_MODE QWEN4_PREFILL QWEN4_DEVICES`，再执行 `QWEN4_TP=2 QWEN4_PATH=tp2 scripts/serve.sh "$MODEL_DIR"`。
2. 服务就绪后，在测试终端运行 `python3 -B -m tests.accuracy run parallel --profile D --allow-inference`。保存报告文件名。停止服务并确认两芯释放。
3. 在相同条件下执行 `QWEN4_TP=2 QWEN4_PATH=generic QWEN4_MODE=graph-mtp scripts/serve.sh "$MODEL_DIR"`，再运行 `python3 -B -m tests.accuracy run parallel --profile generic --allow-inference`。确认日志中有 `QWEN4_GENERIC_MTP`、`QWEN4_GENERIC_REPLAY`、目标模型图回放以及非零草稿计数。停止服务并确认释放。
4. 用下方命令对比两份报告。如有独立续写报告，另作一组比较。不要将边界样例中内容一致当成任务语义正确。

## 分别验证并发与长上下文

先在[启动时配置调度参数](../../docs/deployment.md#scheduling)。运行 `concurrent` 需要至少四条序列。四条请求同时发出后，客户端还会轮询引擎的 `vllm:num_requests_running` 指标，未观察到四条同时运行则不通过。`long256` 使用单条长请求，需容纳 261,888 个输入 token 和 256 个生成额度。两个套件可以分开运行。

```bash
python3 -B -m tests.accuracy run concurrent --profile generic --allow-inference
python3 -B -m tests.accuracy run long256 --profile generic --allow-inference
```

## 离线比较两份报告

```bash
python3 -m tests.accuracy compare "$BASELINE_JSON" "$CANDIDATE_JSON" --atol 0.001
```

当前报告为 schema 2，旧版 schema 1 仍可同版本比较。跨版本、不同套件、输入哈希不同或缺少概率时拒绝比较。命令先打印生成 ID 和 Top-5 对数概率完全一致的请求数，再分别列出基线和候选的验收告警。两份报告完全一致时，若两组都答错，退出码仍为 1。输出从第 1 个 token 开始编号，比较候选 ID 集合和同 ID 的 logprob 绝对差，检查到首个生成分歧位置为止。默认容限 0.001 是初始筛查策略，需结合重复运行校准。接口不提供全词表原始 logits。非 P40 请求中同一 32-gram 出现至少 4 次会提示复查。P40 强制忽略 EOS，单独记录重复次数并按历史哈希验收。

退出码 0 表示当前计划的检查通过，1 表示行为差异或答案未通过，2 表示命令、数据或接口不可用。对比结果还需结合近似同分、截断和量化差异分析。普通 CI 只接入离线单测，硬件任务需独占资源并独立授权。

## 离线算子对照

[reference.py](reference.py) 接收小规模 CPU 样本。运行离线单测可以验证判定逻辑，当前没有从设备采集张量。HTTP 返回的候选 logprob 无法替代算子输出。

- **HC 和 GDN** 用相同输入分别产生旧内核、独立参考和待测输出。承诺逐值复现的路径先严格对比旧内核，再用 `check_values` 对照独立参考。逐元素检查 `|实际值 - 参考值| ≤ atol + rtol × |参考值|`，默认不允许超差。即使显式允许少量超差，最大绝对误差仍受 `max_abs` 限制。非有限误差直接失败。按算子、数据类型和输出分别校准阈值，单测参数只用于构造边界。
- **缓存隔离** 在调用前后分别复制物理行，按小端 FP16 保存为不可变 bytes。用独立页表推导允许写入的行号，不能根据实际变化反推。向 `check_cache` 传入两份快照和预期写入的行号到参考向量的映射。每个目标行单独判断，其他行逐字节保持原样。快照可发现残留变化，无法发现写入后又恢复原值的操作。只适用于等宽 FP16 行。
- **QSA 和 PLE** 对确定的索引、位置、掩码与编码要求精确相等。`check_selection` 仅检查无序 Top-K 成员，允许同分替换。要求有序的路径还需单独比较顺序，不能用成员通过代替有序 ID 验收。

设计参考了 PyPTO-Lib 的 [逐输出比较器](https://github.com/hw-native-sys/pypto-lib/blob/c9e13c9a489d78d937b6b530480ee29f86d51b51/golden/validation.py) 和 [原地缓存检查](https://github.com/hw-native-sys/pypto-lib/blob/c9e13c9a489d78d937b6b530480ee29f86d51b51/models/qwen3_8_27b/utils.py)，以及 vLLM-Ascend 的 [HC 双重对照](https://github.com/vllm-project/vllm-ascend/blob/7cb14fdbae7449748fa7023c9074bc6b2cf5ac9a/tests/e2e/nightly/single_node/ops/singlecard_ops/triton/test_qwen4_exp_hc.py) 和 [误差上限](https://github.com/vllm-project/vllm-ascend/blob/7cb14fdbae7449748fa7023c9074bc6b2cf5ac9a/tests/e2e/nightly/single_node/ops/singlecard_ops/triton/dcp_test_utils.py)。这些项目的默认容差不代表 310P 上的验收标准。
