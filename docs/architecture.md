# 310P · Qwen4 源码导航与来源对照

[部署指南](deployment.md) · [实测与限制](performance.md) · [第三方声明](../THIRD_PARTY_NOTICES.md)

运行入口位于 [scripts](../scripts/)。先用 `prepare.sh` 检查权重、构建及运行 CPU 测试，再用 `serve.sh` 启动，最后从宿主机执行 `python3 scripts/smoke.py`。需要测吞吐时运行 `benchmark.py`。这些入口使用固定镜像，只读挂载维护中的源码与本地构建产物。

[精度回归框架](../tests/accuracy/README.md)提供离线自测、历史 P40 回归、长文本检索和跨请求状态检查。

## 上游版本和增量文件

[versions.toml](../versions.toml) 固定两个上游提交和镜像摘要。仓库只保留 35 个 Python 适配文件、3 个修改过的 GDN 头文件、HC、Prefill 和可选的 MoE 实现、vLLM 补丁和部署所需的脚本与资料。Python 文件和 GDN 头文件沿用上游相对路径。默认配置的其余模块、算子构建模板与编译工具来自镜像。

- [镜像探测](../scripts/internal/layout.py)按 Python 实际导入位置和 Git 版本定位源码与算子。x86-64 保留固定产物摘要。[ARM64 校验](../scripts/internal/artifacts.py)按仓库清单限定文件名，保留 Python 和 GDN 接口校验，比较两次独立构建的设备二进制。详见[主机架构](deployment.md#主机架构)。
- 使用 [release 镜像](deployment.md#release)时，[source.py](../scripts/internal/source.py) 复用本地源码，或在首次准备时直连获取固定提交的归档，按路径和内容校验 Python 和 YAML 文件。[release.py](../scripts/internal/release.py) 在构建容器内重新校验后，合并镜像自带的扩展、算子与构建信息。发布前从宿主机和原始镜像分别检查解包结果。启动时先只读挂载这个包，再覆盖适配文件和 GDN 内核，并用镜像内的插件元数据加载五个注册入口。入口文件丢失或为空时，启动脚本会尝试在新目录重建一次。
- [执行路径](../vllm_ascend/_310p/models/qwen4_exp/execution.py)统一决定是否使用 TP2 的专用 HC、紧凑状态页、QSA 和草稿输出层。默认 TP2 的图、MTP K=1 和 P96/P101 参数保持原样。[自定义调度](deployment.md#scheduling)自动使用通用路径。
- [通用多芯路径](deployment.md#multi-chip)使用普通状态页、Torch HC、原生草稿词表投影和[通用分页 QSA](../vllm_ascend/_310p/models/qwen4_exp/qsa_generic.py)。[模型状态](../vllm_ascend/_310p/models/qwen4_exp/model_state.py)按实际页表更新图输入，保留缓存地址并屏蔽未来位置。K=1 时按因果顺序逐行写入和计算，草稿被拒绝后在下次验证覆盖相同位置。
- [调度器](../vllm_ascend/_310p/worker/v2/model_runner.py)只对单请求解码使用通用图回放，多请求批次切换到 eager。QSA 根据每个请求的物理页表分别读写，GDN 也按请求边界分别计算尾块，避免把两条请求拼成一个完整块。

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

- [GDN](../vllm_ascend/_310p/attention/gdn_310.py) 对匹配布局的单请求 Prefill 保留完整 64 行 WY 块。尾部 1 到 63 行用独立状态槽按 Decode 顺序逐行更新 FP16 状态，减少相同前缀重算与增量生成的舍入差异。状态形状按本地 V 头数校验，临时槽继承输入状态的形状。模型共 32 个 V 头，TP2、TP4、TP8 和 TP16 分别使用 16、8、4 和 2 个本地头。图捕获期间保留原路径。同步调度避免结束后多出验证行。
- [MoE 路由](../vllm_ascend/_310p/fused_moe/grouped_topk_router.py) 对 256 专家、Top-8 的多行分数按 256 行补齐。先做 FP32 softmax，再转回 FP16 选出专家，裁去补行后归一化。单行和双行继续独立调用原算子。[模型补丁](../patches/qwen4-mtp.patch)让未对齐的 1,024 至 4,095 行 TP2 大块直接执行 forward，避免编译绕过路由修复。
- 短输入共享专家标量门控在至多 128 行、宽 2,048、FP16 无偏置时以 FP32 累加再回写 FP16。保留 Eager 的图缓存初始化检查。
- [草稿投影](../vllm_ascend/_310p/models/qwen4_exp/draft.py)仅对 K=1 单行草稿从每芯 INT8 词表取 32 个候选，用原 FP16 权重复排。候选召回没有普遍保证，目标模型仍做完整投影。

## 通用分页 Prefill

[通用路径](../vllm_ascend/_310p/models/qwen4_exp/qsa_generic.py)沿用[参考实现](../vllm_ascend/_310p/models/qwen4_exp/qsa_fallback.py)的缓存写入和稠密注意力。稀疏部分按每个请求实际分配的页表和 K/V 步长计算地址，每层每个调度块只收集一次压缩索引。地址和索引仅在当前请求的这次调用中有效。不同请求的物理页可以交错排列。

默认 `QWEN4_QSA=auto`。Qwen4 的索引投影在各芯复制。单个请求有至少 256 行稀疏查询且每芯能分到完整的 32 行时，按实际 TP 组大小均分连续查询。各芯用自己的页表读取历史，计算负责的 Top512，通过一次 AllGather 交换 int32 逻辑组号。每轮交换最多覆盖 4,096 行，不能均分的尾部在各芯本地完成。物理地址、K/V 和注意力输出不参与这次交换。

分摊打分时，历史不超过 16,384 个压缩组就每次最多处理 128 行，更长时每次最多处理 32 行。两种情况都按每行的绝对位置屏蔽未来列，并按参考实现每 8 行的实际列数选 Top512。即使未来列的分数已被屏蔽，多出的列也可能改变同分项的选择。各芯直接比较位置生成掩码，每次只取 4 行 K/V 以限制临时显存。这些分块仅控制内部计算。

设置 `QWEN4_QSA=local` 可让每芯独立选组，沿用第一轮的 32 行打分、8 行选组。该设置仅影响通用路径，不能切换部署路径。

不足 8 行、逻辑位置不连续或不支持的 K/V 布局继续走参考实现。单请求解码图和 TP2 专用入口均不调用这段优化。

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
