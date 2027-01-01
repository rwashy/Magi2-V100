# Magi2 V100 0.1

[下载 Windows 节点包](https://github.com/rwashy/Magi2-V100/releases/download/v0.1/Magi2-V100-0.1.zip) · [发布说明](https://github.com/rwashy/Magi2-V100/releases/tag/v0.1) · [安装](#安装) · [模型清单](#模型文件) · [示例工作流](example_workflows/Magi2%20V100.json)

面向 Windows 和 NVIDIA Tesla V100 的 ComfyUI 文生视频节点。可在单张或两张 16 GB V100 上运行 MAGI-2 482B int4 模型，通过一段提示词同时生成画面、对白和环境音。

> **项目仍处于早期开发阶段**　目前仅支持文生视频，暂不支持图生视频或参考图输入。主模型仅支持 **MAGI-2 INT4 ConvRot**，不支持其他量化格式。
>
> **画质提示**　INT4 量化和三档稀疏加速均有损，可能影响纹理、动作等细节。关闭稀疏后仍使用 INT4 量化权重。
>
> **内存要求**　理论上建议至少配备 **64 GB 系统内存**。目前仅在 **128 GB** 内存的机器上测试过，尚未针对低内存环境优化，64 GB 配置能否稳定运行仍待验证。
>
> 为减少重复读盘，节点会占用较多内存缓存专家权重。采样期间只读模型文件，**专家缓存零写盘**，中间计算结果也不换出到硬盘。成片仍会写入磁盘。

> **许可**　原创部分采用 [BSD-3-Clause](LICENSE)。MAGI 材料及生成内容受 [MAGI 社区许可](_runtime/model/wrapper/LICENSE) 约束，须遵守附件 1、第三节的商用限制和第五节第 2 款的训练限制。商用须事先取得 Sand AI 书面授权。详见 [署名与修改说明](NOTICE) 和 [第三方许可](_runtime/model/wrapper/THIRD_PARTY_LICENSES.md)。

## 主要功能

- 在同一工作流中切换单卡或双卡，自定义分辨率、时长和帧率。
- 支持固定种子（`fixed`）和每次生成后随机更换种子（`randomize`）。
- 提供快速、均衡、精细三档，也可关闭稀疏，恢复完整注意力和原生 Top-8 专家路由。
- 每次生成一条带音轨的视频，可直接连接 ComfyUI 原生 Save Video 保存。

将 [示例工作流](example_workflows/Magi2%20V100.json) 拖入 ComfyUI，在原生多行文本节点中输入提示词即可。Qwen3.5 文本编码由节点完成，无需另接 CLIP 或 GGUF 加载器。生成节点显示为 `Magi2 V100`。

## 安装

已验证 Windows x64、CPython 3.12.10、PyTorch 2.8.0+cu128、V100 16 GB。原生扩展适配 Python 3.12，CPU 需支持 AVX2 和 F16C。建议使用 NVMe SSD。请先确认 ComfyUI 的 Python 和 PyTorch 版本，保留现有 GPU 启动方式。

将节点包解压到 `ComfyUI/custom_nodes/`，确认 `ComfyUI_MAGI2_V100/__init__.py` 位于该目录下。也可以在 Windows 便携版根目录用 Git 安装。

```powershell
git clone https://github.com/rwashy/Magi2-V100.git .\ComfyUI\custom_nodes\ComfyUI_MAGI2_V100
```

两种方式都需要安装依赖。在便携版根目录的 PowerShell 运行以下命令。其他安装方式请换成运行 ComfyUI 的 Python 和实际节点目录。

```powershell
$node = ".\ComfyUI\custom_nodes\ComfyUI_MAGI2_V100"
.\python_embeded\python.exe -s -m pip install -r "$node\requirements.txt"
.\python_embeded\python.exe -s -m pip install --no-deps --target "$node\_runtime\av\deps" -r "$node\text-requirements.txt"
```

第二条命令将 Qwen 依赖安装到节点内，避免替换 ComfyUI 自带的 Transformers。放好下列模型后正常启动或重启 ComfyUI，导入示例工作流。只有一张显卡时将运行模式改为单卡。

宽高取 16 的倍数，帧率支持 25 和 12.5，时长乘帧率须为整数。可用分辨率和时长还受序列长度、内存及显存限制。

## 模型文件

常规位置以 `ComfyUI/models/` 为起点。

| 组件 | 常规位置 | 文件 |
| --- | --- | --- |
| [482B int4 主模型](https://huggingface.co/mesmertech/MAGI-2-INT4-ConvRot) | `diffusion_models/MAGI-2-INT4-ConvRot/` | `model-00001-of-00041.safetensors` 至 `model-00041-of-00041.safetensors` 共 41 个分片、`model.safetensors.index.json`、`audio_latent_stats.safetensors` |
| [文本编码器](https://huggingface.co/unsloth/Qwen3.5-27B-GGUF) | `text_encoders/` | `Qwen3.5-27B-Q4_K_M.gguf` |
| [分词器](https://huggingface.co/Qwen/Qwen3.5-27B) | `text_encoders/qwen35-tokenizer/` | `config.json`、`tokenizer.json`、`tokenizer_config.json`、`chat_template.jinja` |
| [6步lora](https://huggingface.co/Alissonerdx/MAGI-2-ComfyUI) | `loras/` | `magi2_dmd2_v3_4-6step_WIP_g0042.safetensors` |
| [视频 VAE](https://huggingface.co/sand-ai/MAGI-2-TurboVAED) | `vae/turbo_vae/` | `config.json`、`model.safetensors` |
| [音频 VAE](https://huggingface.co/earlab/EAR_VAE) | `vae/` | `ear_vae.pyt` |

节点优先从 ComfyUI 常规目录加载。缺少的组件会在 `models/magi2/` 下查找。主模型分片、索引和音频统计文件须放在同一文件夹内。

## 实现原理

- **权重按需加载**　整套权重约 263 GB。节点从 NVMe 分批读取所需专家，利用内存和显存缓存 INT4 权重，计算时分块解量化为 FP16，交给 V100 的 Tensor Core 执行。
- **稀疏加速**　按层和注意力头分配视频注意力预算，优先计算关联度高的区域。另根据路由得分筛选视频专家。15%、30%、60% 仅指注意力目标保留率。
- **双卡协作**　两张卡分担注意力、前馈和专家计算。调度器根据两卡进度安排权重预取，让下一批权重的读取和传输与当前计算重叠。

## 720p 文生视频实测

双 Tesla V100-SXM2 16 GB、128 GB 内存、NVMe SSD。使用 INT4 ConvRot 和 6步lora，生成 1280 × 720、5 秒、25 fps 的有声视频，共 125 帧。

**均衡档连续生成**　在 ComfyUI 中用 4 条不同的提示词连续生成短片，从提交到保存每条用时 20 分 37 秒至 21 分 20 秒，平均 **20 分 55 秒**。

**482B int4 三档耗时对比**

双卡（2 × Tesla V100-SXM2 16 GB） · 1280 × 720 · 25 fps · 5 秒（125 帧）

| 质量档位 | 注意力保留率 | 6步lora 采样耗时 | 整片耗时 |
| --- | ---: | ---: | ---: |
| 快速 | 15% | 13 分 06 秒 | 16 分 49 秒 |
| 均衡 | 30% | 16 分 18 秒 | 20 分 15 秒 |
| 精细 | 60% | 23 分 02 秒 | 24 分 40 秒 |

三档使用同一提示词，各测一次。精细档复用了文本编码结果，整片耗时受缓存状态影响。
