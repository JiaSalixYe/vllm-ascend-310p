# 310P · Qwen4 源码导航与来源对照

[部署指南](deployment.md) · [实测与限制](performance.md) · [第三方声明](../THIRD_PARTY_NOTICES.md)

运行入口位于 [scripts](../scripts/)。先用 `prepare.sh` 检查权重、构建及运行 CPU 测试，再用 `serve.sh` 启动，最后从宿主机执行 `python3 scripts/smoke.py`。需要测吞吐时运行 `benchmark.py`。这些入口使用固定镜像，只读挂载维护中的源码与本地构建产物。

[精度回归框架](../tests/accuracy/README.md)提供离线自测、历史 P40 回归、长文本检索和跨请求状态检查。

## 上游版本和增量文件

[versions.toml](../versions.toml) 固定两个上游提交和镜像摘要。[覆盖清单](../configs/overlay.sha256)列出运行时用到的 Python 适配文件和[挂载表](../configs/mounts.txt)。仓库还包含修改过的 GDN 头文件、HC、Prefill 和可选的 MoE 实现、vLLM 补丁和部署脚本。Python 文件和 GDN 头文件沿用上游相对路径。默认镜像提供其余模块、算子构建模板和编译工具。

- [镜像探测](../scripts/internal/layout.py)按 Python 实际导入位置和 Git 版本定位源码与算子。x86-64 保留固定产物摘要。[ARM64 校验](../scripts/internal/artifacts.py)按仓库清单限定文件名，保留 Python 和 GDN 接口校验，比较两次独立构建的设备二进制。详见[主机架构](deployment.md#主机架构)。
- 使用 [release 镜像](deployment.md#release)时，[source.py](../scripts/internal/source.py) 复用本地源码，或在首次准备时直连获取固定提交的归档，按路径和内容校验 Python 和 YAML 文件。[release.py](../scripts/internal/release.py) 在构建容器内重新校验后，合并镜像自带的扩展、算子与构建信息。发布前从宿主机和原始镜像分别检查解包结果。启动时先只读挂载这个包，再覆盖适配文件和 GDN 内核，并用镜像内的插件元数据加载五个注册入口。入口文件丢失或为空时，启动脚本会尝试在新目录重建一次。
- [执行路径](../vllm_ascend/_310p/models/qwen4_exp/execution.py)统一决定是否使用 TP2 的专用 HC、紧凑状态页、QSA 和草稿输出层。默认 TP2 的图、MTP K=1 和 P96/P101 参数保持原样。[自定义调度](deployment.md#scheduling)自动使用通用路径。
- [通用多芯路径](deployment.md#multi-chip)默认使用普通状态页、Torch HC、原生草稿词表投影和[通用分页 QSA](../vllm_ascend/_310p/models/qwen4_exp/qsa_generic.py)。[模型状态](../vllm_ascend/_310p/models/qwen4_exp/model_state.py)按实际页表更新图输入，保留缓存地址并屏蔽未来位置。单请求 MTP 完整验证时回放 K+1 行，默认按因果顺序逐行写入和计算。选择[批量验证](../vllm_ascend/_310p/models/qwen4_exp/qsa_fallback.py)时，每次最多处理四个连续位置，最多补全一个四行组。原始键环形缓存至少需要 K+4 行，用于保留前面三个位置。先写入本批次的原始键，再更新已经完成的组，共用一次压缩键读取。超过四行时先完成前一批，后续位置才可以访问新发布的组。每行使用自己的可见组数和尾部掩码，避免提前读到后续草稿。原始键环形缓存为草稿预留空间，拒绝后在下次验证覆盖相同位置。清理新分配的块时，主 K/V 和压缩键都按物理页索引。
- [调度器](../vllm_ascend/_310p/worker/v2/model_runner.py)只对单请求解码使用通用图回放，多请求批次切换到 eager。QSA 根据每个请求的物理页表分别读写，GDN 也按请求边界分别计算尾块，避免把两条请求拼成一个完整块。
- 可选[前缀缓存](deployment.md#generic-prefix)仅允许完整的 QSA 页和相同边界的 Mamba 状态。主 K/V 和已完成组的压缩键可以复用。未完成组的原始键由每个请求独立保存。图回放时先屏蔽这些槽里无效的旋转位置编号，再查询位置编码。压缩键按最后一个完整组限制读取范围，写入地址从当前 token 的主 K/V 槽推导，避免新页开头的不足一组数据写回共享页。这要求主 K/V 和压缩键使用同一组物理页。草稿启用时，上游对完整页的哈希还包含下一枚 token，避免把不同后续输入误认成同一页。
- [Prefill 调度](../vllm_ascend/_310p/models/qwen4_exp/scheduler.py)优先保留完整的递归状态检查点。新入队或被抢占后恢复的请求如果只剩一个输入 token，调度器会取消临时填充的草稿，按一行运行，已有真实草稿的请求仍按实际宽度验证。读取输入前再核对可用长度，防止越过输入末尾读到旧值。
- 通用 `QWEN4_MODE=graph` 关闭 MTP，单行解码保留 `FULL_DECODE_ONLY`。启动脚本在此模式下显式设置 `compilation_config.mode=0`，防止 `torch.compile` 把捕获时的单行形状套用到长短不同的 Prefill 请求。ACLGraph 的捕获和回放仍由模型执行器负责。

升级时先对照新旧上游检查覆盖文件，合并需要保留的上游改动，核对补丁上下文和镜像内构建目录。同步更新版本、构建脚本中的源文件校验值和产物清单。重新构建并验证 CPU 用例、双芯推理和性能后再发布。

## 从哪里读代码

| 目的 | 入口 |
|---|---|
| 检查容器实际加载哪些模块 | [挂载清单](../configs/mounts.txt)和[启动脚本](../scripts/serve.sh)。校验表位于同一 configs 目录 |
| 查编译过程与本地校验 | [internal](../scripts/internal/) 存放构建实现和 CPU 用例，[hc](../csrc/hc/) 存放 HC 内核及运行时封装。Decode 的 split.cpp 和批量版本分别编译 |
| 跟踪 QSA Prefill | [qsa_long.py](../vllm_ascend/_310p/models/qwen4_exp/qsa_long.py) 调用 [page_select.py](../vllm_ascend/_310p/models/qwen4_exp/page_select.py) 和 [prefill_slots.py](../vllm_ascend/_310p/models/qwen4_exp/prefill_slots.py)，布局不匹配时回退到 [qsa_fallback.py](../vllm_ascend/_310p/models/qwen4_exp/qsa_fallback.py) |
| 跟踪 MTP 校验和缓存访问 | [verify.py](../vllm_ascend/_310p/models/qwen4_exp/verify.py)、[contiguous_kv.py](../vllm_ascend/_310p/models/qwen4_exp/contiguous_kv.py)、[replay_index.py](../vllm_ascend/_310p/models/qwen4_exp/replay_index.py) |
| 查单序列约束、状态池和外部依赖 | [310P runner](../vllm_ascend/_310p/worker/v2/model_runner.py)、[模型状态](../vllm_ascend/_310p/models/qwen4_exp/model_state.py)、[vLLM 本体的 MTP 和 Prefill 补丁](../patches/qwen4-mtp.patch) |

## P96 共用的精度修复

- [PLE 索引加载](../vllm_ascend/models/qwen4_exp/model.py)在权重进入主模型时恢复整数乘数、每头表长和起始偏移。指定的 W8A8 文件把三个乘数都舍入成了 65,536 的倍数。乘以 token ID 再按位异或仍保留 16 个零低位，而 16 个表长都变成了 153 × 65,536。取余后每头最多只剩 153 种行号。直接转回 int64 无法恢复这些低位。
- 默认使用固定版本 vLLM 的整数构造函数，验证原值符合预期舍入结果，再交给上游加载器。每个进程在加载结束时读回并核对整数值。两条路径继续使用同一套[行号计算](../vllm_ascend/_310p/models/qwen4_exp/ple.py)，无需新增逐 token 的校验或模型副本。[CPU 测试](../scripts/internal/check_cpu.py)用原始模型中 35 个整数的摘要校验构造结果，再逐行对照标量实现。参见[启动和回退方式](deployment.md#ple-indices)。
- [GDN](../vllm_ascend/_310p/attention/gdn_310.py) 对匹配布局的单请求 Prefill 保留完整 64 行 WY 块。通用路径可以启用[分块对齐](../vllm_ascend/_310p/models/qwen4_exp/scheduler.py)，在调度时将未完成的 Prefill 向下截到最近一个可到达的 64 行边界，保留不足一块时的调度进度。可选的 `QWEN4_GDN_ALIGN=tail` 在预算允许时把最后一个中间边界向前移，尽量保留至少 129 个 token。原本可走 Decode 的单 token 尾块例外。启用前缀缓存时，调度器还会在完整页内检查剩余长度。例如页长 1,152、每步预算 1,024 时，尽量按 960 + 192 处理，避开反复出现的 128 行小批量。页长由运行时提供。只有前后两段均能保留至少 129 行、下一步能容纳余下部分时才缩短当前段。已经到达整页、最后一步或草稿验证时保留原分配。每个 token 选出 8 个专家，128 个 token 展开为 1024 行。这样可以减少串行与并发请求跨过 W8A8 投影行数分界的情况，也能避开共享专家门控的小批量分支。每个分块尾部 1 到 63 行用独立状态槽按 Decode 顺序逐行更新 FP16 状态，减少相同前缀重算与增量生成的舍入差异。状态形状按本地 V 头数校验，临时槽继承输入状态的形状。模型共 32 个 V 头，TP2、TP4、TP8 和 TP16 分别使用 16、8、4 和 2 个本地头。图捕获期间保留原路径。同步调度避免结束后多出验证行。
- [MoE 路由](../vllm_ascend/_310p/fused_moe/grouped_topk_router.py) 对 256 专家、Top-8 的多行分数按 256 行补齐。先做 FP32 softmax，再转回 FP16 选出专家，裁去补行后归一化。单行和双行继续独立调用原算子。通用路径的 K≥2 验证图可以通过 `QWEN4_MTP_ROUTER=rowwise` 对 K+1 行 FP16 分数分别调用单行原生算子。只有图捕获时才会录制该分支，Eager 的三行输入仍按原方式补齐。[模型补丁](../patches/qwen4-mtp.patch)让未对齐的 1,024 至 4,095 行 TP2 大块直接执行 forward，避免编译绕过路由修复。
- 通用路径可选[按请求长度分开执行专家投影](../vllm_ascend/_310p/quantization/methods/w8a8_dynamic.py)。W8A8 的两次分组矩阵乘在不同批量下可能采用不同的舍入方式。每个 token 选 8 个专家，`QWEN4_BATCH_MODE=stable` 先把相邻长提示词（至少 128 个 token）的 Prefill 分块放在一起。例如两篇长文在同一步各占 960 和 64 行时，仍按 1024 行做投影。若后者本身只有 64 个 token，就单独处理。随后按 1 至 8、9 至 127、128 及以上三个区间分组，保持合并前后的区间相同。每组使用原来的专家 ID 和权重，恢复请求顺序后再与共享专家合并，整批只做一次原有的跨芯归约。单请求保持原有投影形状。
- 可选[专家并行](deployment.md#generic-ep)使用 310P 的 AllGather 策略。每个 token 仍从全局选 8 个专家，保留原来的归一化分数。当前仅允许无 MTP 的 EP 推理。离线检查覆盖主模型 W8A8 专家和浮点草稿专家共用的[分发入口](../vllm_ascend/_310p/fused_moe/token_dispatcher.py)。它在 NPU 上把全局专家号换成本地编号，将其他芯片负责的分数置零，用合法编号填充空位。这样即使某芯片没有命中专家，张量形状也不变。占位行仍有计算开销。共享专家的合并和归约沿用上游逻辑。开启 EP 和 stable 时，9 至 127 行的不同短请求各自投影，避免合并后改变整专家的量化舍入。关闭 EP 时不挂载这份分发实现。
- [共享专家的标量门控](../vllm_ascend/models/qwen4_exp/model.py)默认在至多 128 行、宽 2,048、FP16 无偏置时以 FP32 累加再回写 FP16。通用路径的 `QWEN4_BATCH_MODE=stable` 复用 QSA 已有的请求起止位置，只给不超过 128 行的片段做相同累加，保留较长片段的原生投影。合并后的短片段每次最多转换 1024 行。保留 Eager 的图缓存初始化检查。
- [PLE 门控](../vllm_ascend/_310p/models/qwen4_exp/ple.py)对每个 token 的四路特征分别求长度 2,048 的点积。310P 的 FP32 求和顺序会随批量变化。通用路径的 `stable` 模式每次最多处理两个验证 token，保留完整的特征维和原有 FP16 转换位置。混合请求按调度器已有的长度切分，超过 8 行的单个 Prefill 片段整体求和。计算和拼接都在 NPU 上完成。
- [短序列注意力](../vllm_ascend/_310p/models/qwen4_exp/qsa.py)在通用稳定模式下，让验证时参与 Softmax 的列数与单请求图一致。稠密注意力按索引预算补齐，长上下文图还要预留一个未完成组的尾部。额外列用负无穷屏蔽，归一化后立即裁去，不读取额外的 KV。所有分组都可见时，有效列在图中连续排列。超过预算后仍按原 TopK 选择，专用路径保持原实现。
- [后续草稿](../vllm_ascend/_310p/worker/v2/spec_decode/mtp_speculator.py)的通用 K≥2 路径默认在 NPU 上扣除拒绝数、推进采样位置并写回单行查询边界。目标模型已经把页表整理成当前批次顺序，直接按行读取，避免重复按请求 ID 排序。单请求且页布局兼容时，按页预先计算各组物理槽号与逻辑位置的差值，在设备上一次查出各组偏移。页表重新聚合、请求重排或页表版本变化都会使旧偏移失效。其他布局及多请求按缓存组分别寻址。禁用的组与填充行保留无效槽号。此选项只用于通用路径的多步草稿。草稿前向默认用 Eager。
- [独立草稿图](../vllm_ascend/_310p/models/qwen4_exp/draft_graph.py)仅在通用路径显式启用。每次完整验证只接受单请求的真实行，首步复用目标模型算好的位置和物理槽，后续单行草稿根据拒绝后的设备序列长度刷新页表和槽号。每种宽度先预热两次，然后捕获模型前向。采样和接受判断由 vLLM 执行。草稿输入和缓存地址变化会中止回放，请求结束后不保留其页表引用。
- [GDN 短验证](../vllm_ascend/_310p/attention/gdn_310.py)处理当前验证长度小于上轮接受长度的情况。例如上轮接受 3 行、当前只有 2 行，递归算子不能从本次的两行索引直接取第 3 个状态。通用路径先在 NPU 上把上轮确认的状态复制到本轮首槽，单独为递归算子重排索引，保留卷积和 PLE 所需的原始计数。只剩 1 行普通解码时由[模型状态](../vllm_ascend/_310p/models/qwen4_exp/model_state.py)移动已接受的状态和历史窗口。可用 [mtp-tail](../tests/accuracy/README.md) 复查。
- [通用草稿选词](../vllm_ascend/_310p/worker/v2/spec_decode/mtp_speculator.py)默认汇集所有词表分片。选择 `QWEN4_MTP_ARGMAX=local` 后只在独立草稿实例上接入固定版 vLLM 的 [get_top_tokens](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/model_executor/layers/logits_processor.py#L216-L263)。每芯对完整本地分片计算投影并屏蔽填充位置，交换最高分与全局 ID 两个 FP32 值，同分取最靠前的词。TP8 每行汇集结果共 64 字节，实际通信仍有协议、对齐与同步开销。仅适用于贪心草稿。目标模型、共享权重和拒绝采样保持原样。可以[单独测量通信](deployment.md#hccl-bench)。
- TP2 专用[草稿投影](../vllm_ascend/_310p/models/qwen4_exp/draft.py)仅对 K=1 单行草稿从每芯 INT8 词表取 32 个候选，用原 FP16 权重复排。候选召回没有普遍保证，目标模型仍做完整投影。

## 通用分页 Prefill

[原始键缓存](../vllm_ascend/_310p/models/qwen4_exp/qsa_cache.py)需要留出完整压缩组和 K 个草稿的位置，才能在拒绝草稿后恢复。环容量需要整除当前页长。通用路径优先沿用上游的容量。如果不能整除，就按完整压缩组逐步扩大，选第一个可用的容量。例如 K=5 至 7 时，1,152 和 384 的页长保留 12 槽，640 和 256 的页长改用 16 槽。不改变主 K/V 和 GDN 的页长。TP2 专用路径沿用上游实现。

[通用路径](../vllm_ascend/_310p/models/qwen4_exp/qsa_generic.py)沿用[参考实现](../vllm_ascend/_310p/models/qwen4_exp/qsa_fallback.py)的缓存写入和稠密注意力。稀疏部分按每个请求实际分配的页表和 K/V 步长计算地址，每层每个调度块只收集一次压缩索引。地址和索引仅在当前请求的这次调用中有效。不同请求的物理页可以交错排列。

默认 `QWEN4_QSA=auto`。Qwen4 的索引投影在各芯复制。单个请求有至少 256 行稀疏查询且每芯能分到完整的 32 行时，按实际 TP 组大小均分连续查询。各芯用自己的页表读取历史，计算负责的 Top512，通过一次 AllGather 交换 int32 逻辑组号。每轮交换最多覆盖 4,096 行，不能均分的尾部在各芯本地完成。物理地址、K/V 和注意力输出不参与这次交换。

分摊打分时，历史不超过 16,384 个压缩组就每次最多处理 128 行，更长时每次最多处理 32 行。两种情况都按每行的绝对位置屏蔽未来列，并按参考实现每 8 行的实际列数选 Top512。即使未来列的分数已被屏蔽，多出的列也可能改变同分项的选择。各芯直接比较位置生成掩码，每次只取 4 行 K/V 以限制临时显存。这些分块仅控制内部计算。

短请求单独运行时，图回放为完整组预留 2,048 个位置，未完成的一组放在最后三个位置。合批时会切换到 Eager。直接把有效位置排到一起会改变 FP16 的累加顺序。`QWEN4_BATCH_MODE=replay` 沿用 `stable` 的专家分组、门控和 PLE 处理，在短验证段保留原始图回放的掩码空位与尾组位置。它只从当前请求已读出的 KV 中构造索引。普通长 Prefill 保持原来的计算宽度。`stable` 则会将图中有效位置前移，单请求输出也可能随之改变。

通用路径的 `QWEN4_HC=fused` 复用编译清单内的 [HC 算子](../csrc/hc/model_hc.py)。每芯本地 2 行时用已有的解码算子。批量门控和归一化要求本地 128 至 4,096 行、行数为 128 的倍数、连续且对齐的 FP16 张量，满足条件时按整块交给 [row80](../csrc/prefill/row.cpp)。不匹配时保留 Torch。该开关独立于 TP2 的紧凑缓存、WY 和 MoE 内核。

设置 `QWEN4_QSA=local` 可让每芯独立选组，沿用第一轮的 32 行打分、8 行选组。该设置仅影响通用路径，不能切换部署路径。

`QWEN4_QSA=pipe` 保留默认的可见范围、Top512 顺序和跨芯选组。目标模型按请求的逻辑页序收集有效 K/V，打包成每组 4 个 token。每次处理 32 行查询，复用已有的 QK 和 `pipe53` PV 内核。每芯 1、2、4、8 个查询头时只补齐独立的头，返回前去掉补位。Softmax 仍覆盖 2,048 个完整组内位置和最多 3 个尾部位置。无效位置在归一化前屏蔽，传给内核的尾组地址始终落在本次有效数据中。

这条分支仅处理 FP16、256 维、单本地 KV 头、稀疏查询至少 128 行且能整分成 32 行块的连续片段。每次调用按当前历史长度判断，超过 65,536、非整块、草稿、Decode、图捕获等情况保留通用读法。额外开销包括 K/V 打包和不足 8 头时的补齐。多芯上的实际收益需要分 TP 实测。

通用路径还可以单独设置 `QWEN4_QSA_METADATA=device`。此时 [QSA 元数据构建](../vllm_ascend/_310p/models/qwen4_exp/patch_metadata.py)直接用设备端的请求起点计算每行归属，跳过把起点传回主机的步骤。未填充的同步目标批次还可复用调度器已知的请求长度和设备上的逻辑位置，避免每层重复取回位置。

在同一次目标模型前向中，[写入位置](../vllm_ascend/_310p/models/qwen4_exp/qsa_fallback.py)只为使用同一组位置张量、页表和缓存规格的层计算一次。各层仍独立计算并写入自己的 K/V、原始键和压缩键。每轮调度重新建立索引，草稿即使共用元数据对象也会独立取位置。填充、虚拟批次和验证长度动态变化时不复用。原始键的环形缓存每条请求只需一页。它的页表按调度器需要的列数分配，减少换页或请求重排时主机向设备复制的空列。主 K/V 和压缩键的页表宽度、缓存内容与选组方式保持不变。服务仍有主机开销。默认 `native`。设备选项已经在双芯通用路径上同主机元数据对照，见[实测结果](performance.md#generic-pipe)。

不足 8 行、逻辑位置不连续或不支持的 K/V 布局继续走参考实现。单请求解码图不使用上面的分摊打分。

同一个 `device` 选项还会改变通用路径单请求解码图的行号准备。举例来说，容量 65,536、页长 1,152 时，主缓存只需按 57 个逻辑页查询物理页号，再用页内位置展开连续的行号。每次重放都读取当次的物理页表，只复用逻辑页号和列号。草稿被拒绝、换页或最后一页没满时，先把越界页号限制在已分配的范围，再把多余位置指向最后一个有效行。压缩键按自己的页大小和已完成的组数计算。默认 `native` 仍逐行查表，TP2 专用路径不使用这些通用选项。

## TP2 专用 Prefill 加速与对照

[目标模型作用域](../vllm_ascend/_310p/models/qwen4_exp/prefill.py)按单次调用建立，正常返回或异常退出时恢复。服务启动时选定模式，无需运行期编辑源码。下面的约束解释了为何不同长度的收益不同。

- **三种模式**　[QSA](../vllm_ascend/_310p/models/qwen4_exp/qsa_long.py) 对连续且对齐的目标块在 65,536 tokens 以内使用 [PV](../csrc/prefill/pv.cpp)。从 4,096 起，按 4,096 对齐的 3,840 或 4,096 行块在两芯间分摊选组，只交换组号。[双缓冲 QK/PV](../csrc/prefill/pipe.cpp)保留 2,064 列，额外 13 列在 FP32 softmax 前屏蔽。超过 65,536 后保留分摊选组，回到分页注意力。[WY](../csrc/prefill/wy.cpp)求解按当前块形状单独判断。
- **P96 和 P101**　每次最多 128 行选组，在一个目标调用内复用可见性掩码。草稿仅对符合条件的 4,096 行中间块，在更新完整 KV 和索引缓存后计算最后 32 个查询。首块、末块和 Decode 保留原路径。
- **P96 和 P101**　[PLE](../csrc/prefill/conv.cpp)卷积用于 1,024、3,840、4,096 行。[HC](../csrc/prefill/row.cpp)仅对每芯 1,920 或 2,048 行整块提交。[WY 融合分数](../csrc/prefill/score.cpp)用于 3,840 和 4,096 行，随后仍执行 FP32 递推。
- **仅 P101**　[投影入口](../vllm_ascend/_310p/quantization/methods/w8a8_dynamic.py)只在目标作用域中对 30,720 或 32,768 行的 per-token W8A8 投影分派到[独立内核](../csrc/moe/prefill)。检查形状、类型、设备、对齐和格式。其他行数及编译路径继续使用镜像算子。原实验在运行时替换函数，本仓库在两个调用点显式分派。

## PR #25587 和后续优化

[zheng9976 的初始适配](https://github.com/vllm-project/vllm-ascend/pull/25587)提供了 Qwen4 在 310P 上运行的基础。这里按 [原七个补丁的末次提交](https://github.com/zheng9976/vllm-ascend/commit/8ac01b9c44c84dd53dac65223ef7297e6d7e7f05)核对，不随 PR 后续更新而变化。实测上游基线为 [7cb14fdba](https://github.com/vllm-project/vllm-ascend/commit/7cb14fdbae7449748fa7023c9074bc6b2cf5ac9a)。

以下比较的是目录整理前的 P40 fast 源码，采用当时的路径。以运行时最终挂载文件、内核编译输入和打到 vLLM 本体的补丁结果为准。已排除打包时加的说明行、文档、构建脚本、日志、二进制和测试。源码存在于挂载目录中不代表每次请求都执行该分支。

- PR 变更的 23 个路径中，初始适配副本有 22 个与 PR 逐字节相同。唯一不同的 `vllm_ascend/models/qwen4_exp/model.py` 含实测上游基线已有的变更，比较前先对齐该文件。
- 去掉未挂载的 3 个测试，20 个实现路径中有 14 个与 PR 完全相同，包括配置注册、input_adapter、ple_embedding、mtp_speculator 等。其余 6 个见下表。
- 在 PR 路径之外，另有 6 个已有文件发生变化，涉及路由、缓存清零、WY、两处 GDN 头文件和 vLLM 本体。还有 15 个新增路径，涉及 QSA、索引、缓存及 HC。单列的第 16 个新增路径是 PR 版 qsa_long.py 的完整回退副本。

| 发生变化的位置 | 相对对齐后的初始适配增加 / 删除行数 | 主要差异 |
|---|---:|---|
| `_310p/models/qwen4_exp/qsa_long.py` | +163 / −54 | 分页、连续布局、Prefill 选组和长历史 Top-K |
| `_310p/worker/v2/model_runner.py` | +83 / 0 | 状态池、页表和调度约束 |
| `_310p/models/qwen4_exp/model_state.py` | +41 / −16 | 图重放、索引和状态管理 |
| `models/qwen4_exp/model.py` | +20 / −1 | HC 接入和标量门控 |
| `models/qwen4_exp/qsa.py` | +3 / −3 | 上下文及 MTP 准入 |
| `csrc/attention/…/recurrent_gated_delta_rule_v310.h` | +6 / −4 | 状态舍入条件和同步。由上游头文件单独构建，表中只比较最终文本 |

Python 路径省略 `vllm_ascend/`。按 Git Myers 行差异、关闭缩进启发式、保留空行和注释统计。在 20 个实现路径中，初始适配相对实测上游引入 1,429 行，P40 在原路径保留其中 1,351 行（94.5%）。移动、重复行和改写都影响匹配。把回退副本另存的 215 行剔除后，42 个路径合计增加 1,213 行、删除 119 行。新增行可能包含搬移、复用和生成代码，不能作为原创行数、版权份额或性能贡献比例。

本次整理将 p26_stage、p39_linear 和 qsa_p4_reference 分别改名为 replay_index、contiguous_kv 和 qsa_fallback。去除了生成阶段的自复制代码以及已被导入覆盖的旧选组函数。回退实现保留原始版权。当前版本增加了可选的通用 Prefill 入口。
