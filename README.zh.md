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
| [ARM64](docs/deployment.md#主机架构) | 自动选择原生镜像，在目标机串行编译两次并比对产物 | 已在 ARM64 虚拟机验证 release 无卡部署，未验证 ARM 实机推理 |
| [nightly-releases-v0.34.0-310p](docs/deployment.md#release) | 准备前执行 `export QWEN4_IMAGE=release`，脚本自动准备源码 | x86-64 已构建并通过预检，双芯推理回归在最近一次 GDN 修复前完成 |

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

### 实测与限制

在一张 Atlas 300I Duo 上用默认镜像强制走[通用 TP2](docs/deployment.md#generic-tp2-test)，[e5d2686b8](https://github.com/JiaSalixYe/vllm-ascend-310p/commit/e5d2686b88549ae41466dab495e03ad9831f670a) 的 64K 中文检索（65,280 输入、21 输出）首包为 **115.48 秒**，折算 Prefill **565.29 tokens/s**，比第一轮同配置高 6.01%。另测 7,936 输入、256 输出的续写，Decode 为 **29.40 tokens/s**。四条短请求同时运行时，输出与串行逐 token 一致。

[两轮优化对照](docs/performance.md#generic-results)分别列出了相同配置下的结果。第一轮 [dad7b336e](https://github.com/JiaSalixYe/vllm-ascend-310p/commit/dad7b336e952c5e6c05c9da82c341f4b0d3c79f2) 的 256K 检索耗时 10 分 29 秒，找对了三处数字。当前版测到 64K。

[5f5f355a3](https://github.com/JiaSalixYe/vllm-ascend-310p/commit/5f5f355a344a1aff9170f05e544b822b69da0d83) 在默认镜像上使用专用 TP2，输入 16,128、输出 128 tokens，三次中位数为首包 11.924 秒、折算 Prefill 1,352.56 tokens/s、Decode 33.974 tokens/s。相对当时的基线版本，吞吐分别下降 0.25% 和 0.18%。两档负载共 1,920 个输出 Token ID 逐一相同。[查看受测版本、完整对照和精度记录](docs/performance.md)。

建议问答使用聊天模板。8K 裸文本续写曾重复答案。主动停服时仍可能出现 `EngineDeadError`，请核对设备是否释放。

### 致谢

Thanks to [zheng9976](https://github.com/zheng9976) for the initial Qwen4 adaptation for Ascend 310P in [PR #25587](https://github.com/vllm-project/vllm-ascend/pull/25587), which provided the starting point for our subsequent development and optimization.

We also thank [vLLM](https://github.com/vllm-project/vllm) and [vLLM Ascend](https://github.com/vllm-project/vllm-ascend) contributors, [OpenSensor](https://github.com/opensensor/vllm-ascend) for 310P operator research, the original GDN kernel authors at Tianjin University, Qwen and neusemi.
