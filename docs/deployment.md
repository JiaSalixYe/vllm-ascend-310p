# 在 Atlas 300I Duo 上部署 Qwen4-35B-A3B W8A8

本指南对应社区分支 `demo-qwen4-35b-a3b-w8a8` 的 Docker 候选版。使用一张双芯 310P3 卡，两芯共同处理一个文本请求。只验证指定的专家 W8A8 权重、FP16 计算和 TP2 配置。不要混用原始 FP16 权重、其他 4-bit 权重或其他架构的启动参数。

[版本](#版本和容量) · [下载](#获取基础镜像) · [编译](#编译与离线检查) · [运行](#启动服务) · [实测](performance.md) · [许可](../THIRD_PARTY_NOTICES.md)

## 版本和容量

| 组件 | 复现环境 |
|---|---|
| 主机 | Linux x86_64，Atlas 300I Duo，两颗 310P3，设备各约 43 GiB，独占运行 |
| 主机资源 | 实测约 30 GiB RAM。启动前至少 22 GiB 可用，建议独立机器、64 GiB 内存和本地 SSD。建议预留 150 GiB 可用磁盘，保留镜像归档需额外空间 |
| 宿主驱动与固件 | 26.1.1 / 9.0.0.9.220，按卡型号核对配套关系 |
| 容器 | Docker Engine，已注册 ascend 和 runc。编译使用 runc，推理使用 ascend |
| 镜像内 | CANN 9.3.0.P253，Python 3.12.13，torch 2.13.0+cpu，torch_npu 2.13.0.post1，transformers 5.19.0 |
| vLLM | 0.34.0+empty，提交 [62d4bc3c](https://github.com/vllm-project/vllm/commit/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca)，另应用 [MTP 补丁](../patches/qwen4-mtp.patch) |
| vLLM Ascend | 0.30.0.post2.dev288+g7cb14fdba，基线 [7cb14fdba](https://github.com/vllm-project/vllm-ascend/commit/7cb14fdbae7449748fa7023c9074bc6b2cf5ac9a) |

从[昇腾软件下载中心](https://www.hiascend.com/hardware/firmware-drivers/community)选择实际卡型和系统，按厂商说明安装配套驱动、固件及 Ascend Docker Runtime。已有正常环境无需为本指南覆盖驱动。容器内 torch 的 CPU 后缀符合此镜像，由 torch_npu 接入设备。不要在运行中的容器里升级这些包。

```bash
uname -m
docker version
docker info --format '{{json .Runtimes}}'
npu-smi info
cat /usr/local/Ascend/driver/version.info
free -h
df -h . "$(docker info --format '{{.DockerRootDir}}')"
docker ps
```

两芯 Health 均应为 OK，确认芯片映射为 0、1 且无设备进程。若其他服务占卡，请协调停服窗口。宿主机接近内存或交换空间上限时先排查，避免在已有服务容器中启动第二个进程。

## 获取基础镜像

从 [Quay](https://quay.io/repository/ascend/vllm-ascend?tab=tags) 按摘要拉取。下面的 RepoDigest 来自实测机器的 Docker 元数据，未重新从公网验证留存状态。浮动标签 `nightly-main-310p` 会更新，不能用它替代版本核验。

```bash
IMAGE=quay.io/ascend/vllm-ascend@sha256:702a046d85ed440673618a066f8c4eb5b13d1d1ea5be586cb91d2b11e76106a2
docker pull "$IMAGE"
docker image inspect "$IMAGE" --format '{{.Id}} {{json .RepoDigests}}'
```

脚本按本机镜像 ID `sha256:702a046d85ed440673618a066f8c4eb5b13d1d1ea5be586cb91d2b11e76106a2` 运行。如果返回 manifest unknown，先找保留该 ID 的主机。国内暂未确认相同摘要的公开镜像，可以在有权使用的机器之间离线转运或走内部镜像仓库。

```bash
# 源机器
ID=sha256:702a046d85ed440673618a066f8c4eb5b13d1d1ea5be586cb91d2b11e76106a2
docker image save -o ascend-310p.tar "$ID"
sha256sum ascend-310p.tar > ascend-310p.tar.sha256
# 将两个文件传至目标机器后执行
sha256sum -c ascend-310p.tar.sha256
docker image load -i ascend-310p.tar
docker image inspect sha256:702a046d85ed440673618a066f8c4eb5b13d1d1ea5be586cb91d2b11e76106a2 --format '{{.Id}}'
```

## 下载模型和代码

模型由 neusemi 发布，受其模型页和原模型许可约束。任选一个来源，下载完整目录到仓库之外。确认来源可信，本配置启用了 `--trust-remote-code`。下载前检查实际出口和剩余空间，大文件请直连。CLI 只安装在独立下载环境中。

```bash
git clone --single-branch --branch demo-qwen4-35b-a3b-w8a8 https://github.com/JiaSalixYe/vllm-ascend-310p.git
cd vllm-ascend-310p
export MODEL_DIR="$HOME/models/Qwen4-35B-A3B-w8a8"
mkdir -p "$MODEL_DIR"
python3 -m venv "$HOME/.venvs/qwen4-download"
source "$HOME/.venvs/qwen4-download/bin/activate"
```

国内 [ModelScope](https://www.modelscope.cn/models/neusemi/Qwen4-35B-A3B-w8a8)，原始实测来源。

```bash
python -m pip install modelscope
modelscope download --model neusemi/Qwen4-35B-A3B-w8a8 --local_dir "$MODEL_DIR"
```

国际 [Hugging Face](https://huggingface.co/neusemi/Qwen4-35B-A3B-w8a8)，使用前核验文件版本，未独立复测此来源。

```bash
python -m pip install huggingface_hub
hf download neusemi/Qwen4-35B-A3B-w8a8 --local-dir "$MODEL_DIR"
```

```bash
deactivate
SUMS="$PWD/configs/model.sha256"
(cd "$MODEL_DIR" && sha256sum -c "$SUMS")
du -sh "$MODEL_DIR"
```

完整权重约 79 GiB，21 个 safetensors 分片。仓库校验表覆盖配置、模型代码、分词器与分片索引。权重内容另按发布方 SHA-256 核对。不要在同一目录合并两个来源的不同修订。

## 编译与离线检查

以下命令都从仓库根目录运行。三个入口均通过 [版本检查脚本](../scripts/internal/pins.sh) 读取 [versions.toml](../versions.toml)，按镜像 ID 启动离线容器，逐一检查两个项目的 Git HEAD。镜像缺失或提交不匹配时会中止。请核对本地镜像 ID 并恢复对应镜像，无需下载上游源码。

构建在断网、只读、无设备的临时容器里完成，宿主机不需要安装 CANN 编译器。

```bash
scripts/build.sh
scripts/check_cpu.sh
scripts/serve.sh "$MODEL_DIR" --check
```

脚本在临时目录中校验 vLLM 原文件，应用 MTP 隐藏状态补丁，编译 6 个 HC 内核、2 个 GDN 内核并核对二进制及元数据。只有校验全部通过才会切换 `build/qwen4-current`。不改镜像，不向宿主机安装算子。修改内核、切换分支或换机器后重新构建。执行期间请勿修改工作树。

启动脚本只接受模型目录和可选的第二个参数 `--check`。拼写错误或多余参数会以状态码 2 退出。仅提供模型目录会启动双芯服务。

构建和启动前均按 [overlay.sha256](../configs/overlay.sha256) 校验挂载清单和 31 个 Python 文件。构建输出按 [artifacts.sha256](../configs/artifacts.sha256) 核对 8 个内核、2 份元数据、打补丁后的 `model.py` 和 4 个 HC Python 文件。校验失败时先检查源码版本和文件差异，再重新构建。

如需回归测试，可在构建后执行 `python3 scripts/internal/test_serve.py "$MODEL_DIR"`。测试在临时副本中模拟文件缺失和内容损坏，使用模拟的 Docker 命令，不占用设备。

## 启动服务

```bash
scripts/serve.sh "$MODEL_DIR"
```

前台运行。第二个终端可用 `docker logs -f qwen4-310p` 查看加载和图捕获进度。宿主端口只发布到 127.0.0.1，接口默认无认证。脚本不提供生产级鉴权、资源监控或自动重启。限制容器内存 18 GiB，禁用容器交换，设置共享内存上限 16 GiB。加载时同时观察 `docker stats qwen4-310p`、`vmstat 1`、`npu-smi info`。出现持续换页、设备异常或宿主可用内存低于 2 GiB 时立即停止。

| 固定参数 | 用途 |
|---|---|
| TP2、单序列、关闭前缀缓存 | 压缩状态池与连续逻辑页依赖这些条件 |
| 262145 最大长度、240 块、4096 分块 | 262144 的输入输出总预算，额外 1 个内部调度槽保留给采样 |
| FULL_DECODE_ONLY、捕获大小 2、MTP 1 | 主模型验证一对 token，草稿权重常驻 |
| 语言模型模式、FP16、ascend 量化 | 本配置只面向文本和指定 W8A8 权重 |

服务用[挂载清单](../configs/mounts.txt)将当前分支文件只读挂到固定镜像中的对应模块，另挂载补丁结果和已核验内核。单独安装 Python 包无法复现这条路径。

## 验证接口与停止

```bash
curl -fsS http://127.0.0.1:8000/health
curl -fsS http://127.0.0.1:8000/v1/models
curl -fsS http://127.0.0.1:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"qwen4","messages":[{"role":"user","content":"只回答数字，17 加 25 等于多少？"}],"temperature":0,"max_tokens":32,"chat_template_kwargs":{"enable_thinking":false}}'
```

若已安装 OpenAI Python SDK，也可从客户端调用。

```python
from openai import OpenAI
client = OpenAI(base_url="http://127.0.0.1:8000/v1", api_key="local")
reply = client.chat.completions.create(
    model="qwen4", temperature=0, max_tokens=32,
    messages=[{"role": "user", "content": "只回答数字，17 加 25 等于多少？"}],
    extra_body={"chat_template_kwargs": {"enable_thinking": False}},
)
print(reply.choices[0].message.content)
```

```bash
docker stop -t 60 qwen4-310p
npu-smi info
```

## 常见问题

- **镜像无法找到或缺少 ccec、算子生成脚本**。检查镜像 ID 和架构。需要包含编译树的指定镜像。不要跳过摘要校验。
- **模型 SHA 不同**。核对 revision、索引、分词器和模型文件来源。先取得相同版本，避免覆盖已验证目录。
- **找不到 /hc 或设备算子**。重新构建并从仓库根目录运行启动脚本，核对容器只读挂载。不要直接执行裸 `vllm serve`。
- **OOM、HCCL 或设备占用错误**。先确认服务退出、两芯独占、容器 runtime 和 cgroup 限制生效。不要并行启动第二份实例。
- **输出异常或退出超时**。记录提交、模型校验、请求体及脱敏日志。停止容器并核对两芯恢复空闲，再决定是否重启。不要将仅一次正确回答视为长上下文质量证明。
