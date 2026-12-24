# Qwen4 精度回归

从仓库根目录执行，依赖 Python 3.10+ 标准库。框架不启动或停止服务、不拉取镜像或权重、不修改推理配置。**共享设备上只运行离线命令。**

## 离线 CI

```bash
python3 -B -m unittest discover -s tests/accuracy -t . -v
python3 -B -m tests.accuracy plan isolation
python3 -B -m tests.accuracy plan p40
```

单测阻断 HTTP 客户端，使用模拟的分词和生成结果覆盖报告生成、损坏响应、容限和分歧定位。`reference.py` 提供 QSA 同分选组、单行 GDN、四路 HC 和 PLE 单头哈希的标量参考。使用 Python 浮点和显式 FP16 检查点，未模拟设备全部舍入细节。这些单测只验证参考计算和框架。QSA 和 GDN 的分片测试通过 [check_cpu.sh](../../scripts/check_cpu.sh) 在本地 Docker 镜像内用 CPU 单独运行。GDN、HC、PLE 真机差分尚未接入。

### 多进程通信检查

本地已有对应镜像时执行下面的命令。容器断网，不挂载 NPU 和权重。

```bash
./scripts/check_cpu.sh
for tp in 2 4 8 16; do ./scripts/check_cpu.sh --tp "$tp" || break; done
```

第一条命令检查单进程参考结果，包括 W8A8 主模型和浮点草稿的专家编号。后面四组用 Gloo 启动多个进程，检查 QSA、PLE、EP 的分片与归约，并调用镜像中 vLLM 的选词代码。每个进程每行只交换一个分数和一个全局词表编号，核对结果是否与全词表选词一致。用例包括同分、跨分片和词表补齐。实际跨芯延迟需用 [HCCL 测试](../../scripts/bench_hccl.sh)单独测量。

### GDN 多芯分片检查

在仓库根目录执行 `scripts/check_cpu.sh`，使用 release 时执行 `QWEN4_IMAGE=release scripts/check_cpu.sh`。测试调用当前实现的 `_bounded_prefill`，不占用 NPU。

- 按 TP2、TP4、TP8、TP16 的本地头数构造输入，覆盖 1、63、64、65、127、128、129、255、256 个 Token。检查完整块长度、尾部每个 Token 的调用顺序、临时槽形状和调用前后原状态是否一致。另测图捕获、多序列、头数或类型不匹配时的回退。
- 对同一组随机输入，使用 CPU 递推逐步写回 FP16 状态。将各分片的输出和末状态拼回后，与不分片的 32 头参考逐元素比较。该检查只验证分片和状态传递，不覆盖真实 310P 算子或跨芯通信。

<a id="gdn-tail-device"></a>
### GDN 尾段融合逐位对照

先用对应镜像运行 `./scripts/build.sh` 或完成部署准备，停掉服务，确认设备空闲。以下命令按指定设备依次测试，不读取模型权重。两套镜像各自使用对应的已编译产物。

```bash
./tests/accuracy/run_gdn_tail.sh 0,1
QWEN4_IMAGE=release ./tests/accuracy/run_gdn_tail.sh 0,1
```

每芯分别模拟 16、8、4 个本地 V 头。原生算子逐 token 计算基准输出和状态，用非零初始状态模拟完整块的输出。每种头数覆盖 1～63 个 token、11 个续算切点和一组总长对齐但请求边界不对齐的拼接输入，检查初态未被修改、融合实际触发、整块及禁用条件正确回退。非有限值或 FP16 位模式不一致即报错。每种头数显示 `OK`，每芯打印一次 `PROBE_DONE`，最终退出码应为 0。

这个检查不启动分布式通信。按[部署说明](../../docs/deployment.md#gdn-tail)另做整模开关对照，尤其是长文、并发和连续请求。

## 计划与判据

| 套件 | 依次发出的请求 | 主要检查 |
|---|---|---|
| basic | 算术、中文抽取、Python 表达式 | 严格短答案，不执行模型输出 |
| objective | 72 次整数问答，含 66 道不同题。客车人数、Python 求和、查表、时长比较、英文排序和列表索引各 12 次 | 严格核对完整答案与自然停止。另计只出现正确整数的次数。6 道索引题在其他问题之后重测，核对 ID、结束原因和 Top5。用于相同权重不同执行方式的回归，不代表通用能力得分 |
| objective-extra | 192 道独立的合成整数题，六类各 32 道，固定随机种子 | 改变操作数、步长、索引和数据顺序。所有题都按首次作答计分，不与原 66 道题合并 |
| parallel | 3 道基础题、255/256/257、2047/2048/2049、4097、8K 聊天检索、重复算术题 | 比较 TP2 专用与通用路径。边界题检查生成一致性，检索题检查整段答案和自然停止，最后一题比较首尾输出和概率 |
| continuation | 原版 7,936 个输入 Token 的裸文本补全，最多生成 256 个 Token | 独立复现续写行为。检查整段答案和重复，保留失败退出码 |
| concurrent | 算术题 → 串行复述四组不同的数字 → 同时复述相同四组数字 → 算术题 | 单引擎、独占服务，须从 `/metrics` 观察到四个运行中的请求。逐条比较输入哈希、输出 ID、结束原因和每一步 Top5 对数概率，首尾检查算术题概率 |
| mixed | 串行和并行检索 4353、4735、5137、6015 token 的四段长文，每段校验码不同 | 至少两条请求重叠。检查数字、严格格式、串并行输出 ID 和首尾算术题状态，保留每步前十候选的对数概率 |
| mtp-tail | 9 次续写，分别生成 40 至 48 个 token，每条输入与输出合计 3072 | 检查上下文即将耗尽时，缩短的验证步骤能否正确读取上一轮接受的状态。提前停止会报告覆盖不足 |
| mtp-overlap | 同一段 3025 token 的气象记录串行续写 4 次，再同时续写 4 次，每次生成 47 个 token | 要求实测并发达到 4。比较串行重复、串行与并发的生成 ID、结束原因及每步 Top5 对数概率，首尾另测算术题 |
| long256 | 短 A → 8K → 短 A → 256K → 短 A | 从中文长文的开头、中间和结尾找出三个校验码，核对短请求状态 |
| boundary | 2048、4096、81920 前后以及 49152 输入 | 不同配置的首个分歧。单次运行只检查响应结构与重复，未验证开放式回答语义 |
| retrieval | 4K、16K、32K、64K、128K、192K、256K 各做单针、三针和跨段加法 | 21 次请求。窗口包含 256 个输出预算，允许提前 EOS |
| isolation | 短 A → 256K 三针 → 短 A → 128K 三针 → 短 A | 同一服务内比较三次 A，需独占服务且不重启，不能混入其他流量 |
| p40 | 240+16 → 16128+16 → 261888+256 → 240+16 → 4096+4096 | 复用 P40 fast 输入构造，强制输出长度，核对历史输入与生成 ID 哈希及检索首行 |

### 聊天问答与原始续写

- `basic`、`parallel`、`concurrent`、`long256`、`retrieval` 和 `isolation` 中的问答都使用当前服务的单轮聊天模板，设置 `enable_thinking=False`。长题用 `/tokenize` 提取用户消息前后的模板 Token，填充气象记录时为它们留出位置。档案的绝对 Token 偏移、输入总长度和输出预算不变。模板缺失或消息边界无法唯一定位时直接报错。仍通过 `/v1/completions` 提交 Token ID，未添加换行停止词。边界题的开放式续写、`continuation` 和 `p40` 不加模板。
- 问答要求 `finish=stop`，并检查完整输出。去掉首尾空白后，`format_ok` 记录与标准字符串是否完全一致。`answer_ok` 对三个校验码允许中英文逗号、逗号两侧的空格或制表符。漏项、错序、额外解释、重复整行和数字内部空格均不通过。仅分隔符格式不同不会导致验收失败。开放式续写无标准答案，`format_ok=null`。
- 需要复查历史过度生成时，在各自的 `parallel` 请求结束后、停服前另跑 `python3 -B -m tests.accuracy run continuation --profile D --allow-inference`，通用路径改用 `--profile generic`。这份报告单独比较。即使第一行正确，后续重复也会返回 1。只有历史 `p40` 验收沿用首行判分及完整输出哈希。

`p40.json` 来自原工程 P40 fast 五条请求，哈希为紧凑 JSON 整数数组的 SHA-256。复现这些历史 ID 需要在启动服务时使用 `QWEN4_PLE_INDICES=checkpoint`。当前默认的 `exact` 会改变查表行号，请单独保存参考报告。历史回归用相同站点记录、位置和输出预算。为获取概率，当前使用非流式接口并请求 Top-5，不能据此复现旧计时。历史结果仅用于发现行为变化。固定数字样例也无法代替通用质量评测。

## 有设备时手动运行

仅在确认服务空闲、有测试授权和资源监控后使用。客户端只连本机 8000 端口，拒绝重定向且禁用代理。接口需要支持 `/tokenize`、`/v1/completions`、返回 token ID 和以 `token_id:N` 为键的 Top-5 logprobs。HTTP 请求超时默认为 1,800 秒，输入达到 128K 的生成请求为 5,000 秒。长测可能占用双芯数十分钟。先用 basic 检查接口。

```bash
python3 -m tests.accuracy run basic --profile D --allow-inference
```

用同一批有标准答案的短题对照两次部署时，先运行下面的命令，记下报告文件名。只改一个服务选项，重启后再跑一次。可按下方的离线比较方法核对每题的生成 ID 和候选概率。

```bash
python3 -B -m tests.accuracy run objective --profile generic --allow-inference
python3 -B -m tests.accuracy run objective-extra --profile generic --allow-inference
```

两套题默认关闭思考，每次最多生成 40 个 token。看结果时请区分四项指标。

| 指标 | 统计方式 |
|---|---|
| Exact answer | 去掉首尾空白后，完整回答与标准整数完全一致。自然停止另行检查。 |
| Correct integer | 保留历史口径，全文用正则只能提取到一个整数，且与答案相同。带算式时通常不计分。 |
| Final integer | 只统计自然停止的回答。先独立提取最终整数，再和标准答案比较。接受单个整数、有限的标签和加减算式。算式必须算对，多行答案必须一致。不执行模型输出，不猜测无法解析的回答。 |
| Integer only | 只检查是否自然停止并仅输出一个整数，不检查数值是否正确。 |

例如标准答案为 20 时，`11 + 9 = 20` 仅计入 Final integer，`21` 仅计入 Integer only。截断、算式矛盾、无法解析会分别计数。严格验收仍要求完整答案正确、自然停止、重复请求一致。任一条件失败都会保留报告并返回 1。

要单独检查思考模式，可在同一服务上运行下面的命令。两套整数题都支持这个参数。它设置 `chat_template_kwargs.reasoning_effort=low` 并将生成上限提高到 512 个 token，只对 `</think>` 后的最终回答判分，生成 ID 和候选概率仍覆盖整段输出。报告可能包含可还原的模型输出，仅供本地使用。

```bash
python3 -B -m tests.accuracy run objective --reasoning-effort low --profile generic --allow-inference
```

思考模式和生成预算同时变化，不能将差异单独归因于某一个设置。比较 PLE 索引时，两边必须使用相同的思考模式和预算。

复查 MTP 在上下文末尾的输出时，固定镜像、K、分块和图配置。第一次用 `QWEN4_PATH=generic QWEN4_MAX_MODEL_LEN=4096` 启动，第二次只将上限改为 `3072`。每次服务就绪后运行 `python3 -B -m tests.accuracy run mtp-tail --profile generic --allow-inference`，停服后再换配置。用下方的 `compare` 比较两份报告。重点看最后几个生成 ID 和候选概率。单次报告只检查工作负载是否完整执行，无法证明两次结果一致。

复查并发续写时，使用独占服务，关闭前缀缓存。下面的参数可复现通用路径中长输入和正在生成的请求同批执行的场景。实际排程会受请求到达时间影响。测试保留首个差异，即使最后生成的文字相同也会报告概率差异。

```bash
QWEN4_PATH=generic QWEN4_MODE=graph-mtp QWEN4_MTP_K=2 \
QWEN4_MTP_PREPARE=npu QWEN4_MTP_ROUTER=rowwise QWEN4_MTP_QSA=batch \
QWEN4_GDN_ALIGN=tail QWEN4_MAX_NUM_SEQS=4 QWEN4_MAX_MODEL_LEN=3072 \
QWEN4_MAX_NUM_BATCHED_TOKENS=1024 ./scripts/serve.sh "$MODEL_DIR"
# 在另一个终端运行
python3 -B -m tests.accuracy run mtp-overlap --profile generic --allow-inference
```

保留其他参数，额外设置 `QWEN4_BATCH_MODE=stable` 重启服务，再跑 `concurrent` 和 `mtp-overlap`。前者检查短题在图回放与混合批次之间的候选概率，后者让四条相同长文同时进入验证，覆盖 W8A8 专家投影行数变化。单次通过仅代表本次请求和排程。

跨 K 比较请增加一组 `QWEN4_MODE=graph`，清除所有 `QWEN4_MTP_*` 环境变量。保持批处理模式、上下文、并发和 Prefill 预算相同，分别保存无草稿与有草稿的 `mtp-tail` 报告并进行离线比较。重点看 3030 个输入加 42 个输出这一条。即使生成 ID 相同，PLE 点积随验证行数改变也可能让 Top5 概率不同。

排查 MTP 在混合批次中的差异时，用同一镜像和调度配置分别运行 K=1、K=2 服务。每次只启动一个服务，在空闲时执行以下命令。

```bash
python3 -B -m tests.accuracy run mixed --profile generic --allow-inference
python3 -B -m tests.accuracy run mixed-digits --profile generic --allow-inference
```

`mixed-digits` 保留相同的输入长度、数字、记录位置和发送方式，问题结尾明确要求只输出六位阿拉伯数字。两组都严格检查格式。可以用它排查回答中多出的前缀，比较时请分别使用同一套件的两次结果。

`mixed` 在并行阶段按长度递增顺序间隔 60 ms 发送请求。它检查请求是否重叠，实际分块仍取决于调度器。即使输出 token ID 相同，串行与并发的 Top10 候选集合不同或逐项对数概率差值超过容差时，检查仍会失败，并标明首次差异的位置。报告中的 `value_ok` 单独检查是否只提取到目标数字。`答案：934251` 会记录为数字正确、格式不符，仍以失败退出并保存报告。请用下方的 `compare` 对比同一套件的两份报告。Top10 是接口返回的对数概率，不能当作模型原始 logits。

服务主动停止后，可另行核验单次服务的完整日志。使用 vLLM 进程的实际退出码，容器有包装脚本时需单独记录子进程的返回值。

```bash
python3 -B -m tests.accuracy.shutdown "$SERVER_LOG" --exit-code "$SERVER_EXIT_CODE"
```

只有所有请求处理完毕、引擎管理器停止、出现已知的输出任务取消堆栈、应用关闭完成且进程正常退出时，检查器才将该异常降为警告。运行中发生的错误、未知错误和不完整停机均返回非零。该检查不修改日志，也不替代精度报告。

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

## PLE 自然文本回归

独占本机服务、关闭前缀缓存，确认模型、调度、镜像和思考模式一致。保持 `QWEN4_PLE_INDICES=exact`。先用 `QWEN4_PLE_LOOKUP=legacy` 启动，再换成默认的 `prefetch` 重启。每次都从仓库根目录运行同一条命令。下例对应 MTP K=1，关闭 MTP 时传 `--k 0`。

```bash
python3 -B -m tests.accuracy.ple --allow-inference --k 1
```

客户端用短题预热，依次让模型续写六段中英文问答、写作和代码题，关闭思考，每题生成 128 个 token，再按相同次序复问一次。第二轮必须和第一轮的输出 ID、Top-5 对数概率及停止原因一致。命中前缀缓存、输出不足、明显重复或预热题前后有变化都算失败。这里不评判开放题答案的质量。

终端 JSON 中，`passes` 分别给出首次和重复请求的记录。跨配置按顺序核对每个请求的 `prompt_sha256`、`output_sha256`、`top_sha256`。总 `decode_tps` 用全部请求扣掉首包的输出 token 数除以对应生成秒数之和。先看首次请求，再看重复请求，操作系统已缓存的文件页会影响测量。脚本不会清理系统缓存。若还要比较长文本，请在两组中按相同顺序先跑下方 8K 续写。

## 逐位置草稿接受率与单流速度

在独占、空闲的服务上运行。关闭前缀缓存，保持模型、镜像、调度和分块一致。只修改要比较的选项并重启服务。下面的 `--k` 用于核对服务指标，不能切换正在运行的模型。关闭 MTP 时传 `--k 0`。

```bash
python3 -B -m tests.accuracy.stream --allow-inference --k 2 --prompt 7936 --output 256 --repeat 3
```

这组输入要求服务上下文至少为 8192。客户端先做一道算术题预热，再用同一段中文气象记录续写。每次打印一行 JSON，最后给出各项时间和速度的中位数。终端日志只保留输入和输出的哈希、计数和耗时。客户端请求每步 Top5，和不返回概率的线上请求有开销差异。

- `ttft_s` 从发送请求前计到首个含 token ID 的流式包。`input_tps` 为输入长度除以首包时间的折算值。`decode_tps` 排除首包内的全部 token，从首个含 ID 的包计到最后一个含 ID 的包。
- `last_token_s` 从发送请求前计到最后一个含 token ID 的包。`elapsed_s` 从同一起点计到收到 `[DONE]`，包括末尾的用量统计等数据包。两项都不含预热和查询指标的时间。比较相同输入、输出和停止条件下的总耗时，可以看出 Decode 加速能否抵消额外的首包等待。
- `drafts` 为草稿轮数，`offered` 为实际提出的草稿数，`accepted` 为接受数。两者相除时用 `accepted / offered` 计算整体接受率。`accepted_per_round` 的第 i 项等于第 i 个位置的接受次数除以总轮数，靠后位置也按总轮数作分母。
- 检查服务计数是否与返回结果相符、是否出现缓存命中、每次续写是否达到输出预算，以及重复运行的生成 ID 和 Top5 是否完全相同。
- 如需逐步比较两个配置，在两次命令中都加上 `--save`。客户端在所有重复测试通过后，才会将一份生成 ID、每步 Top5、各次计时和接受率保存在 `results/accuracy/`，并在最后一行的 `report` 字段打印文件名。保留相同输入长度和输出预算，按下方命令离线比较。默认不写文件。

<a id="prefix-cache"></a>
## 检查前缀缓存命中和不同问题的回答

先按[前缀缓存部署步骤](../../docs/deployment.md#generic-prefix)准备服务。无卡时可以单独执行 `./scripts/check_cpu.sh --cache`。它在隔离容器中使用镜像里的 vLLM 缓存管理器、真实调度循环和合成数据，检查整页命中、不同缓存命名空间、私有环形缓冲区、草稿前瞻、仅剩一个输入 token 的请求和缓存释放。

该测试还会按 K=0 至 7 构建原始键缓存，覆盖 256、384、640、768、1,152、1,536 和 2,304 个 token 的页长。K=0 表示关闭 MTP。检查项包含拒绝全部草稿时所需的最小容量，以及容量是否能整除当前页长。多芯页长的无卡检查不能替代真机验证。

下面的命令会请求本机独占服务。示例使用 Eager、无草稿、上下文至少 7,968。若启用 MTP，把两组 `--k` 改成服务实际设置的 K。每组先预热一次。

```bash
# 服务开启前缀缓存。同一输入先冷后热，再验证公共前缀和两个不同答案
python3 -B -m tests.accuracy.stream --allow-inference --k 0 \
  --prompt 7936 --output 32 --repeat 3 --prefix-cache --prefix-branches --save

# 停服并在同一配置下关闭缓存，重启后再运行
python3 -B -m tests.accuracy.stream --allow-inference --k 0 \
  --prompt 7936 --output 32 --repeat 3 --save
```

`--prefix-cache` 给整组请求使用新的随机缓存标识，第一次要求零命中，之后每次必须在服务计数器里观察到正命中。首包时间用 `cold_ttft_s`、`warm_median_ttft_s` 和 `ttft_reduction_pct` 表示冷请求、热请求中位数和耗时降幅。最后一个 token 和整个请求使用相同的统计方式，字段中的 `ttft` 分别换为 `last_token` 和 `elapsed`。降幅为负值表示热请求更慢。热请求的输入长度除以首包时间包含被直接复用的 token，不能作为新输入的 Prefill 吞吐。

`--prefix-branches` 额外发送六次检索和两次只生成一个 token 的预热。两段长文开头相同，校验码不同。第一组依次问 A、A、B。第二组换一个随机缓存标识，依次问 B、B、A。每组首次应零命中，再问同一题应命中超过公共部分的内容，换题后只允许命中公共部分且须有实际命中。

若已确认服务实际页长，可加 `--prefix-page-size` 做严格检查。它要求同一输入重复请求时命中所有可复用的完整页，至少留下一个 token 计算下一个词的概率。不同问题共用的部分也只能命中整页。下面以本次 TP2 实测的 1,152 为例。请按服务实际配置替换，尤其是更换 TP 时。

```bash
# 开启缓存后，分别检查整页边界前一位、整页、后一位。
page=1152
for n in "$((2 * page - 1))" "$((2 * page))" "$((2 * page + 1))"; do
  python3 -B -m tests.accuracy.stream --allow-inference --k 0 \
    --prompt "$n" --output 16 --repeat 2 --prefix-cache --prefix-page-size "$page" --save || break
done
```

预期第二次请求分别命中 1,152、1,152、2,304 个 token。随后保留同样的 `QWEN4_GDN_ALIGN=tail` 和其他设置，关闭缓存重启，删去 `--prefix-cache --prefix-page-size "$page"` 再运行一遍。按同一输入长度配对，用 `compare` 和 `--atol 0` 比较。仅比较同一次启动的前后两次回答，可能漏掉首次请求分块不同带来的偏差。

换题前会单独发送一次公共前缀，让服务有机会在分叉前保存递归状态，即使 Prefill 分块大于公共部分也能测。这两次预热不计入首包时间或六次检索的命中统计。每道检索都严格核对六位答案、停止原因、生成 ID 和候选概率。报告只保存公共长度和命中计数，不保存随机标识。用下节命令比较开关缓存的两份续写报告。

<a id="stream-retrieval"></a>
### 长文找编号，同时测首包时间

先确认服务独占、上下文总预算至少 65,536、单请求能放下 65,280 个输入 token。下面用两芯、关闭 MTP、已开启前缀缓存、页长 1,152 的服务。只开 MTP K=1 时把 `--k 0` 改为 `--k 1`。不确定页长可以去掉 `--prefix-page-size 1152`，此时仍会检查第一次零命中、重复请求确实有命中。

```bash
python3 -B -m tests.accuracy.stream --allow-inference --k 0 --retrieval \
  --prompt 65280 --output 256 --repeat 2 --prefix-cache --prefix-page-size 1152 --save
```

`--retrieval` 将固定长度续写换成带聊天模板的检索题。模型要按顺序返回开头、中间、末尾附近的三个六位编号，答错、没有自然停止或复问的逐 token 结果不同都会失败。允许逗号两侧有空格或使用中文逗号，`format_ok` 单独记录是否完全符合指定格式。输出预算为上限，Decode 按实际输出量去掉首包后计算。命中缓存时 `input_tps` 包含复用的输入，不能用它估算芯片实际计算吞吐。

两次生成使用同一随机缓存标识。对照无缓存服务时，同时去掉 `--prefix-cache --prefix-page-size 1152`。用下节的 `compare` 检查输出与候选概率，只有缓存模式和测量次数也相同时才能加 `--timings`。

## 离线比较两份报告

```bash
python3 -m tests.accuracy compare "$BASELINE_JSON" "$CANDIDATE_JSON" --atol 0.001
```

两套整数题的比较按题名首次出现计分。`gained` 和 `lost` 分别统计新增命中和失去的命中。原题组的 6 次复问只用于检查稳定性。即使总分提高，答错、重复回答不一致、生成 ID 或候选概率超出容差仍会让比较返回非零。

两份报告如果都来自当前流式客户端的 `--save`，可加 `--timings`。先确认两次使用相同的镜像、权重、机器、上下文上限、分块、采样和并发设置，只调整要测试的一项。把两次输出的 `report` 文件名分别填到下面的路径里。

```bash
BASELINE_JSON=results/accuracy/stream-k1-BASELINE.json
CANDIDATE_JSON=results/accuracy/stream-k2-CANDIDATE.json
python3 -B -m tests.accuracy compare "$BASELINE_JSON" "$CANDIDATE_JSON" --atol 0 --timings
```

通过精度检查后才打印计时表。每行按逐次记录重算中位数。`delta` 为候选减基线，`improvement` 正数表示更快。耗时按下降比例、吞吐按增加比例计算。特别留意 `elapsed_s`，Decode 提速有时会被首包等待抵消。`input_tps` 由输入长度除以首包时间折算，含前缀命中时不能当作完整 Prefill 的速度。表格下方列出首包 token 数范围、缓存命中 token 数范围和整组草稿接受率。开启 MTP 后，另逐位置列出接受数占总轮数的比例。各次测量的轮数可能不同，脚本先汇总原始计数，再计算比例。例如 K=2 时的第二个比例能看出有多少轮用上了第二个草稿。

两份报告需要相同的重复次数。前缀缓存测试按首次未命中和后续命中分开比较，不能把混在一起的命中与未命中数据当作同一组。工具不读取运行机器的配置，请自行记录测试条件。旧流式报告如果没有记录末 token 和流结束的时间，去掉 `--timings` 仍可比对精度。

整数题报告使用 schema 3，其他套件使用 schema 2。旧报告仍可同版本比较。跨版本、不同思考模式、不同套件、输入哈希不同或缺少概率时拒绝比较。命令先打印生成 ID 和 Top-5 对数概率完全一致的请求数，再分别列出基线和候选的验收告警。两份报告完全一致时，若两组都答错，退出码仍为 1。输出从第 1 个 token 开始编号，比较候选 ID 集合和同 ID 的 logprob 绝对差，检查到首个生成分歧位置为止。默认容限 0.001 是初始筛查策略，需结合重复运行校准。接口不提供全词表原始 logits。非 P40 请求中同一 32-gram 出现至少 4 次会提示复查。P40 强制忽略 EOS，单独记录重复次数并按历史哈希验收。

退出码 0 表示当前计划的检查通过，1 表示行为差异或答案未通过，2 表示命令、数据或接口不可用。对比结果还需结合近似同分、截断和量化差异分析。普通 CI 只接入离线单测，硬件任务需独占资源并独立授权。

## 离线算子对照

[reference.py](reference.py) 接收小规模 CPU 样本。运行离线单测可以验证判定逻辑，当前没有从设备采集张量。HTTP 返回的候选 logprob 无法替代算子输出。

- **HC 和 GDN** 用相同输入分别产生旧内核、独立参考和待测输出。承诺逐值复现的路径先严格对比旧内核，再用 `check_values` 对照独立参考。逐元素检查 `|实际值 - 参考值| ≤ atol + rtol × |参考值|`，默认不允许超差。即使显式允许少量超差，最大绝对误差仍受 `max_abs` 限制。非有限误差直接失败。按算子、数据类型和输出分别校准阈值，单测参数只用于构造边界。
- **缓存隔离** 在调用前后分别复制物理行，按小端 FP16 保存为不可变 bytes。用独立页表推导允许写入的行号，不能根据实际变化反推。向 `check_cache` 传入两份快照和预期写入的行号到参考向量的映射。每个目标行单独判断，其他行逐字节保持原样。快照可发现残留变化，无法发现写入后又恢复原值的操作。只适用于等宽 FP16 行。
- **QSA 和 PLE** 对确定的索引、位置、掩码与编码要求精确相等。`check_selection` 仅检查无序 Top-K 成员，允许同分替换。要求有序的路径还需单独比较顺序，不能用成员通过代替有序 ID 验收。

设计参考了 PyPTO-Lib 的 [逐输出比较器](https://github.com/hw-native-sys/pypto-lib/blob/c9e13c9a489d78d937b6b530480ee29f86d51b51/golden/validation.py) 和 [原地缓存检查](https://github.com/hw-native-sys/pypto-lib/blob/c9e13c9a489d78d937b6b530480ee29f86d51b51/models/qwen3_8_27b/utils.py)，以及 vLLM-Ascend 的 [HC 双重对照](https://github.com/vllm-project/vllm-ascend/blob/7cb14fdbae7449748fa7023c9074bc6b2cf5ac9a/tests/e2e/nightly/single_node/ops/singlecard_ops/triton/test_qwen4_exp_hc.py) 和 [误差上限](https://github.com/vllm-project/vllm-ascend/blob/7cb14fdbae7449748fa7023c9074bc6b2cf5ac9a/tests/e2e/nightly/single_node/ops/singlecard_ops/triton/dcp_test_utils.py)。这些项目的默认容差不代表 310P 上的验收标准。
