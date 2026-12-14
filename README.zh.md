# vLLM Ascend for 310P

[English](README.md) · **简体中文**

面向昇腾 310P 的 vLLM-Ascend 社区增强版，专注于模型适配、极致性能优化与实际部署。

本仓库只提供增量适配。上游 vLLM-Ascend 和 vLLM 源码由固定 Docker 镜像提供。[versions.toml](versions.toml) 记录镜像摘要和两个项目的完整提交号，无需另行克隆或安装上游。

## Qwen4-35B-A3B W8A8 演示版

在一张 Atlas 300I Duo 上用两颗 310P3 运行单请求文本推理。当前分支固定使用 TP2、MTP K=1 和独立缓存页，关闭前缀缓存。

[Docker 部署与模型下载](docs/deployment.md) · [性能与已知问题](docs/performance.md) · [源码导航](docs/architecture.md) · [第三方声明](THIRD_PARTY_NOTICES.md)

### 快速开始

先按[部署指南](docs/deployment.md)准备固定镜像和模型权重。进入仓库根目录后运行

```bash
export MODEL_DIR="$HOME/models/Qwen4-35B-A3B-w8a8"
./scripts/prepare.sh "$MODEL_DIR"
```

准备阶段不占用 NPU。仅在看到 `Preparation passed`、确认两芯空闲且内存充足后，单独运行以下命令。

```bash
./scripts/serve.sh "$MODEL_DIR"
```

在另一个终端从仓库根目录执行 `python3 scripts/smoke.py`，预期显示 `OK: qwen4 answered 42`。服务监听 `http://127.0.0.1:8000`。使用 [API 示例](docs/deployment.md#验证接口与停止)验证，使用 `python3 scripts/benchmark.py` 测量单请求性能。

**验证范围**　初版已通过一次双芯短请求，停服时出现清理错误。长上下文数据来自早期开发环境。目录整理后做了离线验证，尚未重新上卡。

### 致谢

Thanks to [zheng9976](https://github.com/zheng9976) for the initial Qwen4 adaptation for Ascend 310P in [PR #25587](https://github.com/vllm-project/vllm-ascend/pull/25587), which provided the starting point for our subsequent development and optimization.

We also thank [vLLM](https://github.com/vllm-project/vllm) and [vLLM Ascend](https://github.com/vllm-project/vllm-ascend) contributors, [OpenSensor](https://github.com/opensensor/vllm-ascend) for 310P operator research, the original GDN kernel authors at Tianjin University, Qwen and neusemi.
