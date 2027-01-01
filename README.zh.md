# vLLM Ascend for 310P

[English](README.md) · **简体中文**

面向昇腾 310P 的 vLLM-Ascend 社区增强版，专注于模型适配、极致性能优化与实际部署。

本仓库只提供增量适配。默认 Docker 镜像提供上游 vLLM-Ascend 和 vLLM 源码。[versions.toml](versions.toml) 记录镜像摘要和两个项目的完整提交号，默认镜像无需另行克隆或安装上游。改用 [release 镜像](docs/deployment.md#release)时，`prepare.sh` 优先复用校验通过的本地源码，缺少时自动直连 GitHub 获取固定版本。离线部署请参照[手动下载 vLLM-Ascend 和目录检查](docs/deployment.md#release-source)。

## Qwen4-35B-A3B W8A8 演示版

默认在一张 Atlas 300I Duo 上使用两颗 310P3，一次处理一个文本请求。默认开启目标模型 Decode 阶段的 ACLGraph 和 MTP K=1，关闭前缀缓存。

[Docker 部署与模型下载](docs/deployment.md) · [性能与已知问题](docs/performance.md) · [源码导航](docs/architecture.md) · [第三方声明](THIRD_PARTY_NOTICES.md)

| 部署选择 | 如何选择 | 验证情况 |
|---|---|---|
| x86-64 双芯 | 默认 TP2 专用路径，P96 | 默认镜像已实测推理与性能 |
| [通用多芯](docs/deployment.md#multi-chip) | 设 `QWEN4_TP=4`、`8` 或 `16`，按芯片数计算 | 两套镜像均通过离线预检。实机仅测过 `QWEN4_PATH=generic` 强制通用 TP2 |
| [ARM64](docs/deployment.md#主机架构) | 自动选择原生镜像，在目标机串行编译两次并比对产物 | [华为 TaiShan 2280、双 310P3 实测](docs/taishan-2280-arm64.md)。离线 release 快照下原版 TP2 输入 46、输出 256 个 token，解码中位数 27.60 tok/s。 |
| [nightly-releases-v0.34.0-310p](docs/deployment.md#release) | 准备前执行 `export QWEN4_IMAGE=release`，脚本自动准备源码 | x86-64 通用 TP2 的 K=1 分别实测 64K 和四并发，早期版本另测过 K=3 |

### 快速开始

在 Linux 主机上进入仓库根目录，选好镜像与 TP 后，在同一个终端操作。执行 `./scripts/prepare.sh --image-ref` 只会打印对应架构的镜像引用。按[部署指南](docs/deployment.md)取得镜像和模型后执行

```bash
export MODEL_DIR="$HOME/models/Qwen4-35B-A3B-w8a8"
./scripts/prepare.sh "$MODEL_DIR"
```

准备阶段不占用 NPU。看到 `Preparation passed` 后，确认所选芯片全部空闲、内存充足，再启动服务。

```bash
./scripts/serve.sh "$MODEL_DIR"
```

在另一个终端从仓库根目录执行 `python3 scripts/smoke.py`，预期显示 `OK: qwen4 answered 42`。服务监听 `http://127.0.0.1:8000`。参见 [API 示例与停止步骤](docs/deployment.md#验证接口与停止)。

升级后重新执行准备步骤。通用路径默认每条请求 9,216 tokens、每轮调度 256 tokens、单序列。[上下文、Prefill 分块和并发数](docs/deployment.md#scheduling)均可配置。多请求合批时自动使用 eager。可选的 [P101](docs/deployment.md#选择运行模式) 仅适用于默认镜像的专用 TP2，需要额外的 CANN 源码。

专用和通用路径现在都默认[恢复 PLE 查表索引并预读小批量数据](docs/deployment.md#ple-indices)。指定的 W8A8 权重中，35 个整数有 34 个丢失了精度。启动时每个进程都会根据模型配置重建并核对这些值，无需另下权重。生成内容和首次请求的读盘量可能变化。用 `QWEN4_PLE_LOOKUP=window` 也可以为长文 Prefill 预读。设置 `QWEN4_PLE_LOOKUP=mapped` 可以关闭预读并保留正确索引。仅在复现历史查表行为时设置 `QWEN4_PLE_INDICES=checkpoint QWEN4_PLE_LOOKUP=legacy`。

通用路径可[设置 MTP 草稿数](docs/deployment.md#解码模式)，默认 K=1。想试 K=2，可以在启动命令前加 `QWEN4_PATH=generic QWEN4_MODE=graph-mtp QWEN4_MTP_K=2`。K=2～7 是实验选项。请用自己的输入比较速度，更多草稿也会增加计算量。多芯部署前可以[单独测试芯片间通信](docs/deployment.md#单独检查多芯通信)。

通用路径还提供[专家并行](docs/deployment.md#generic-ep)和[前缀缓存](docs/deployment.md#generic-prefix)两个实验选项，默认都关闭。复现原有精度时请保持 EP 关闭。已用双 310P3 验证 Eager、ACLGraph 和 ACLGraph + MTP K=1 的[前缀复用](docs/performance.md#prefix-validation)。开启 EP 时默认使用 `graph`，当前禁止同时开启 MTP。

要试[通用路径加速](docs/deployment.md#generic-fast)，启动时可用 `QWEN4_GENERIC_FAST=1 ./scripts/serve.sh "$MODEL_DIR"`。它会选择通用路径，保留 9,216 的默认总长度。分块默认改为 2,048，已指定的选项优先。双芯默认仍走专用路径。

### 实测与限制

#### 12 月 25 日 · 可选的 GDN 尾段融合

HC 内核接口已更新，升级后请重新运行 `./scripts/prepare.sh "$MODEL_DIR"`。专用 TP2 和通用路径均可用 [`QWEN4_GDN_TAIL=1`](docs/deployment.md#gdn-tail) 开启融合，默认关闭。另见后续 [ARM64 常规算子对照](docs/taishan-2280-arm64.md#常规算子对照)。

双 310P3 在 [`750a5cd57`](https://github.com/JiaSalixYe/vllm-ascend-310p/commit/750a5cd5791ce5bd3f659d9a90a6af472f003266) 上对比开关，103 token 单请求首包从 0.435 秒降至 0.349 秒，四条 52 token 请求的平均首包从 0.862 秒降至 0.463 秒。两条路径共 103 对请求的输出一致。专用 TP2 的 Decode 比上一公开版低 0.57%～1.82%。[完整对照与已知精度问题](docs/performance.md#gdn-tail)

#### 历史结果

[12 月 23 日同配置对照](docs/performance.md#generic-pipe) · [`7a86bc360`](https://github.com/JiaSalixYe/vllm-ascend-310p/commit/7a86bc3605fd46c2f2a3122aed3ba73bbab13b7c) · [公开基线](https://github.com/JiaSalixYe/vllm-ascend-310p/commit/33df518625b80134be935a2998449b7623ea6ca5)

一张 Atlas 300I Duo，双 310P3，x86-64，主镜像，目标模型 ACLGraph、MTP K=1、单流，未开前缀缓存。通用两组都用 2,048 分块、单序列、64K 总长度。专用组保留默认 P96。

| 路径 | 自然文本 Decode | 8K 固定续写 Decode | 64K 检索首包 |
|---|---:|---:|---:|
| 专用 TP2，本地复测 | 27.66 tokens/s | 29.96 tokens/s | 50.90 秒 |
| 通用 TP2，公开基线 | 24.91 tokens/s | 27.29 tokens/s | 111.53 秒 |
| 通用 TP2，开启加速 | 29.10 tokens/s | 32.27 tokens/s | 79.06 秒 |

开启通用加速后，8K Decode 提高 18.25%，64K 首包耗时减少 29.12%。92 次请求的生成 ID、Top-5 对数概率和停止原因与基线一致。16K、64K 长文中的三个编号都答对了，回复比指定格式多两个空格。[256K 记录](docs/performance.md#generic-256k)来自较早版本。本次未在 ARM 实机或四芯以上测推理。

建议问答使用聊天模板。8K 裸文本续写曾重复答案。主动停服时仍可能出现 `EngineDeadError`，请核对设备是否释放。

### 致谢

Thanks to [zheng9976](https://github.com/zheng9976) for the initial Qwen4 adaptation for Ascend 310P in [PR #25587](https://github.com/vllm-project/vllm-ascend/pull/25587), which provided the starting point for our subsequent development and optimization.

We also thank [vLLM](https://github.com/vllm-project/vllm) and [vLLM Ascend](https://github.com/vllm-project/vllm-ascend) contributors, [OpenSensor](https://github.com/opensensor/vllm-ascend) for 310P operator research, the original GDN kernel authors at Tianjin University, Qwen and neusemi.
