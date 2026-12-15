# 在 Atlas 300I Duo 上部署 Qwen4-35B-A3B W8A8

本指南对应社区分支 `demo-qwen4-35b-a3b-w8a8` 的 Docker 候选版。使用一张双芯 310P3 卡，两芯共同处理一个文本请求。只验证指定的专家 W8A8 权重、FP16 计算和 TP2 配置。不要混用原始 FP16 权重、其他 4-bit 权重或其他架构的启动参数。

[1 环境](#版本和容量) · [2 代码](#获取代码) · [3 镜像](#获取基础镜像) · [4 权重](#下载模型) · [5 准备](#编译与离线检查) · [6 启动](#启动服务) · [7 验收](#验证接口与停止)

**先确认能拿到指定镜像，再下载约 79 GiB 权重。** 已有代码、镜像和模型的用户可从[准备步骤](#编译与离线检查)开始。首次双芯短请求在整理前的隔离容器内通过。当前版本的宿主端口转发仍需在目标机验收，详见[验证记录](performance.md)。

## 版本和容量

| 组件 | 复现环境 |
|---|---|
| 加速卡 | 一张 Atlas 300I Duo，2 × 310P3。实测 Device 0、1 的 Memory-Usage 总量分别为 44229、43741 MB。脚本固定使用这两个设备 |
| CPU 与系统 | AMD Ryzen 7 9700X，8 核 16 线程，x86_64，Ubuntu 22.04.5 LTS，内核 6.8.0-149-generic |
| 宿主资源 | 系统可见约 30 GiB RAM。启动前建议至少 22 GiB 可用，优先使用 64 GiB 主机和本地 SSD。建议为镜像、权重和临时文件预留 150 GiB，离线归档另算 |
| 驱动与固件 | 驱动和 npu-smi 26.1.1，固件 9.0.0.9.220 |
| Docker | 客户端与服务端 29.1.3，overlayfs，containerd 镜像存储。实测已注册 runc 和 ascend。部署记录使用 Ascend Docker Runtime 26.2.0 安装包，未独立读取运行时二进制版本 |
| 宿主工具 | Bash、Git、GNU coreutils、tar、Python 3.10.12。使用下载 CLI 还需要 venv 和 pip |
| 容器 | Linux amd64，Ubuntu 22.04.5 LTS，CANN 9.3.0.P253，Python 3.12.13 |
| 容器内 Python 包 | torch 2.13.0+cpu，torch-npu 2.13.0.post1，transformers 5.19.0 |
| vLLM | 0.34.0+empty，提交 [62d4bc3c](https://github.com/vllm-project/vllm/commit/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca)，另应用 [MTP 补丁](../patches/qwen4-mtp.patch) |
| vLLM Ascend | 0.30.0.post2.dev288+g7cb14fdba，基线 [7cb14fdba](https://github.com/vllm-project/vllm-ascend/commit/7cb14fdbae7449748fa7023c9074bc6b2cf5ac9a) |

这是复现记录。其他 CPU、系统、驱动组合没有逐一验证。宿主机需要本地 Docker Engine 及访问权限，远程 Docker 上下文无法直接读取本地挂载目录。容器内的 torch 通过 torch-npu 使用设备，不要单独升级。

1. 在 Ubuntu 上准备命令行工具。若缺少工具，可执行 `sudo apt-get install git python3 python3-venv python3-pip coreutils tar`。按 [Docker Engine 安装指南](https://docs.docker.com/engine/install/ubuntu/)准备 Docker。
2. 在[昇腾软件下载中心](https://www.hiascend.com/hardware/firmware-drivers/community)按实际板卡和系统选择配套驱动、固件。按厂商说明安装并完成所需重启。已正常运行的机器先核对版本。
3. 驱动就绪后安装 [Ascend Docker Runtime](https://gitcode.com/Ascend/mind-cluster/releases/tag/v26.2.0)，在本机 Docker 中注册 `ascend`。用同一个有 Docker 权限的用户完成后续步骤。

```bash
uname -rm
docker version
docker info --format '{{range $name, $_ := .Runtimes}}{{println $name}}{{end}}'
npu-smi info
cat /usr/local/Ascend/driver/version.info
free -h
df -h .
docker ps
```

确认输出含 `x86_64`、Docker 服务端版本、`runc` 和 `ascend`。识别芯片时看 **Device** 列，两芯 Health 均应为 OK。检查 Docker 数据盘和模型目标盘各自余量。若设备映射不同，请先确认环境，不要照搬启动命令。

## 获取代码

在宿主机同一个 Bash 终端依次操作。每一步失败后先排查，避免使用之前构建的文件。所有下载均需确认实际出口直连，尤其是 Docker 守护进程和模型下载工具。

```bash
git clone --single-branch --branch demo-qwen4-35b-a3b-w8a8 https://github.com/JiaSalixYe/vllm-ascend-310p.git
cd vllm-ascend-310p
export MODEL_DIR="$HOME/models/Qwen4-35B-A3B-w8a8"
```

按需修改 `MODEL_DIR` 指向仓库外的独立模型盘。路径中不要含冒号。后续命令均从仓库根目录运行。

## 获取基础镜像

从 [Quay](https://quay.io/repository/ascend/vllm-ascend?tab=tags) 按摘要拉取。下面的 RepoDigest 来自实测机器的 Docker 元数据，未重新从公网验证留存状态。浮动标签 `nightly-main-310p` 会更新，不能用它替代版本核验。

```bash
IMAGE=quay.io/ascend/vllm-ascend@sha256:702a046d85ed440673618a066f8c4eb5b13d1d1ea5be586cb91d2b11e76106a2
docker pull "$IMAGE" &&
docker image inspect "$IMAGE" --format '{{.Id}} {{json .RepoDigests}}'
```

镜像仓库摘要对应多架构清单，实测 Docker 本地 ID 与它相同，其他存储后端可能不同。脚本优先按仓库摘要解析，也接受 [versions.toml](../versions.toml) 中固定的 amd64 子清单。若总清单不可用，可尝试拉取该子清单。

```bash
docker pull quay.io/ascend/vllm-ascend@sha256:b44fddb6f4aa6ccd567cf82e7639e459cfe4ea5fa421d95bad1467b514d9dfd9
```

**离线备选**　国内暂未确认相同摘要的公共镜像。可从有授权且保留实测镜像的机器导出，归档和校验表放在仓库外。不同存储后端导入时可能丢失摘要，导入后必须通过预检。

```bash
# 源机器
ID=sha256:702a046d85ed440673618a066f8c4eb5b13d1d1ea5be586cb91d2b11e76106a2
docker image save -o ascend-310p.tar "$ID" &&
sha256sum ascend-310p.tar > ascend-310p.tar.sha256
# 将两个文件传至目标机器后执行
sha256sum -c ascend-310p.tar.sha256 &&
docker image load -i ascend-310p.tar

```

**获取后必做**　回到仓库根目录，验证本地镜像和两份源码。

```bash
./scripts/prepare.sh --image-only
```

看到 `Image and upstream revisions OK` 再继续。脚本不会拉取镜像或上游代码。若只有浮动标签、摘要丢失或两个来源均不可用，当前部署路线在此中止。请取得保留对应摘要的镜像，不能跳过校验。

## 下载模型

已有实测权重可直接跳到准备步骤。首次使用时从下列来源任选一处获取完整快照，遵守模型许可。服务使用 `--trust-remote-code`，仅从可信来源下载，禁止混合不同版本。原始 ModelScope 下载记录仅保留 `master`，没有不可变修订号。以[模型元数据](../configs/model.sha256)和[分片清单](../configs/weights.tsv)核对实测内容。

```bash
mkdir -p "$MODEL_DIR" &&
python3 -m venv "$HOME/.venvs/qwen4-download" &&
source "$HOME/.venvs/qwen4-download/bin/activate"
```

国内 [ModelScope](https://www.modelscope.cn/models/neusemi/Qwen4-35B-A3B-w8a8)，原始实测来源。

```bash
python -m pip install modelscope &&
modelscope download --model neusemi/Qwen4-35B-A3B-w8a8 --local_dir "$MODEL_DIR"
```

国际 [Hugging Face](https://huggingface.co/neusemi/Qwen4-35B-A3B-w8a8)，使用前核验文件版本，未独立复测此来源。

```bash
python -m pip install huggingface_hub &&
hf download neusemi/Qwen4-35B-A3B-w8a8 --local-dir "$MODEL_DIR"
```

```bash
deactivate
du -sh "$MODEL_DIR"
```

## 编译与离线检查

已有模型时先设置 `MODEL_DIR`。完整准备只需要一条命令，不会启动 NPU 服务。

```bash
./scripts/prepare.sh "$MODEL_DIR"
```

**通过标准**　看到 `Verified shard 21/21`、17 个 CPU 测试通过和最后一行 `Preparation passed`。首次及重新准备时逐字节读取约 79 GiB，耗时取决于磁盘和 CPU。失败会中止，请勿直接启动。

### 部署原理

1. [预检](../scripts/internal/pins.sh)在隔离容器里用 Git 核对镜像内两份源码的完整提交号。基础镜像提供框架、编译器和算子模板。
2. 宿主机校验模型配置、分词器、模型代码、索引及 21 个分片的大小和 SHA-256。日常启动仅复查元数据和分片字节数，重新下载或移动模型后再执行完整准备。
3. [构建脚本](../scripts/build.sh)用断网、只读、无 NPU 的容器生成增量文件。随后 [CPU 测试](../scripts/check_cpu.sh)验证选组、分页和缓存逻辑，最后 `scripts/serve.sh "$MODEL_DIR" --check` 检查挂载输入。
4. 手动启动时，Docker 将适配文件只读覆盖到镜像的上游路径。停止并删除临时容器后，基础镜像和宿主模型目录都保持原样。

脚本在临时目录中校验 vLLM 原文件，应用 MTP 隐藏状态补丁，编译 6 个 HC 内核、2 个 GDN 内核和 6 个 Prefill 内核并核对二进制及元数据。只有校验全部通过才会切换 `build/qwen4-current`。不改镜像，不向宿主机安装算子。修改内核、切换分支或换机器后重新构建。执行期间请勿修改工作树。

启动脚本只接受模型目录和可选的第二个参数 `--check`。拼写错误或多余参数会以状态码 2 退出。仅提供模型目录会启动双芯服务。

构建和启动前均按 [overlay.sha256](../configs/overlay.sha256) 校验挂载清单和 34 个 Python 文件。构建输出按 [artifacts.sha256](../configs/artifacts.sha256) 核对 14 个内核、2 份元数据、打补丁后的 `model.py` 和 4 个 HC Python 文件。校验失败时先检查源码版本和文件差异，再重新构建。

如需回归测试，可在构建后执行 `python3 scripts/internal/test_serve.py "$MODEL_DIR"`。测试在临时副本中模拟文件缺失和内容损坏，使用模拟的 Docker 命令，不占用设备。

## 启动服务

确认本次准备成功，`npu-smi info` 中两芯无其他进程，主机可用内存充足，8000 端口空闲，没有同名容器。推理阶段会同时占用两芯。

```bash
scripts/serve.sh "$MODEL_DIR"
```

### 选择运行模式

升级后重新运行准备步骤。默认使用 `p96`，如曾导出环境变量，先执行 `unset QWEN4_PREFILL`。三种模式都使用同步调度、GDN 尾块修复、多行 MoE 路由修复和草稿 Top-32 复排。仅按贪心生成验证，建议 `temperature=0`。每芯需为草稿投影额外预留约 728 MiB 的 INT8 和 FP16 权重空间，以及量化参数和临时空间。旧的模式名会被拒绝。

| QWEN4_PREFILL | 用途 |
|---|---|
| `p96` | 默认。启用选组掩码复用、中间草稿块尾部查询、PLE、HC 与 WY 优化。 |
| `p96-base` | 同修复的对照组，保留基本的分片选组、稀疏 QK/PV 和 WY 求解。可用同一份构建切换。 |
| `p101` | 在 P96 上增加两个 W8A8 MoE 投影内核。需要下方的可选构建，原实验只覆盖到 64K。 |

切换模式前停止已有服务，检查两芯空闲。对照组启动命令为 `QWEN4_PREFILL=p96-base scripts/serve.sh "$MODEL_DIR"`。复测后重启默认服务即可恢复。三种模式都没有在本次打包后重新上卡，详见[验证范围](performance.md)。

#### 可选的 P101 构建

默认路线可跳过本节。先阅读 [CANN 许可](../csrc/moe/prefill/LICENSE)。在本地准备 [ops-transformer 固定版本](https://atomgit.com/cann/ops-transformer/tree/026e530aebf4d77a41bf2eeb8d0dfff32d9ee6ce)，将下方路径换成源码根目录。准备命令只读挂载其中的 `gmm/quant_grouped_matmul_dequant/op_kernel`，校验八个头文件，在容器临时目录修改副本，编译并核对[两个额外内核](../configs/moe.sha256)。不会下载源码或修改已安装的 CANN。

```bash
CANN_OPS_TRANSFORMER="$HOME/src/ops-transformer" QWEN4_PREFILL=p101 scripts/prepare.sh "$MODEL_DIR"
```

核验通过且两芯空闲后，单独运行 `QWEN4_PREFILL=p101 scripts/serve.sh "$MODEL_DIR"`。该构建也支持 P96。重新执行默认准备步骤会切回仅含基础内核的构建，缺少可选内核时启动 P101 会报错。

前台运行。第二个终端可用 `docker logs -f qwen4-310p` 查看加载和图捕获进度。宿主端口只发布到 127.0.0.1，接口默认无认证。脚本不提供生产级鉴权、资源监控或自动重启。限制容器内存 18 GiB，禁用容器交换，设置共享内存上限 16 GiB。加载时同时观察 `docker stats qwen4-310p`、`vmstat 1`、`npu-smi info`。出现持续换页、设备异常或宿主可用内存低于 2 GiB 时立即停止。

| 固定参数 | 用途 |
|---|---|
| TP2、单序列、关闭前缀缓存 | 压缩状态池与连续逻辑页依赖这些条件 |
| 262145 最大长度、240 块、4096 分块 | 262144 的输入输出总预算，额外 1 个内部调度槽保留给采样 |
| 同步调度 | 避免 EOS 后多发起一轮草稿验证 |
| FULL_DECODE_ONLY、捕获大小 2、MTP 1 | 主模型验证一对 token，草稿权重常驻 |
| 语言模型模式、FP16、ascend 量化 | 本配置只面向文本和指定 W8A8 权重 |

服务用[挂载清单](../configs/mounts.txt)将当前分支文件只读挂到固定镜像中的对应模块，另挂载补丁结果和已核验内核。单独安装 Python 包无法复现这条路径。

## 验证接口与停止

在第二个终端进入同一仓库根目录执行以下命令。脚本只连接本机，最长等待 30 分钟就绪，再检查模型 ID 和短请求，生成超时为 180 秒。

```bash
python3 scripts/smoke.py
```

出现 `OK: qwen4 answered 42` 才算本机短请求验收通过。若容器已退出，无需等待超时，直接检查第一个终端。健康检查成功但回答异常时，保留脱敏日志并核实权重和推理参数。下列手动请求可选。

```bash
curl --noproxy 127.0.0.1 --max-time 180 -fsS http://127.0.0.1:8000/health
curl --noproxy 127.0.0.1 --max-time 180 -fsS http://127.0.0.1:8000/v1/models
curl --noproxy 127.0.0.1 --max-time 180 -fsS http://127.0.0.1:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"qwen4","messages":[{"role":"user","content":"只回答数字，17 加 25 等于多少？"}],"temperature":0,"max_tokens":32,"chat_template_kwargs":{"enable_thinking":false}}'
```

若已配置本机回环地址绕过代理并安装 OpenAI Python SDK，也可从客户端调用。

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

测试结束后停止服务并确认两芯恢复空闲。初版退出时曾出现清理警告，详见[已知问题](performance.md)。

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
