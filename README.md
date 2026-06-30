# 批量抠图（RMBG-2.0）

本仓库提供一个基于 **BRIA RMBG-2.0** 的批量抠图脚本：输入文件夹 → 自动识别前景并抠图 → 输出透明背景 PNG。

## 1. 环境与依赖

- Windows + NVIDIA 显卡（可选，用于加速）
- Python 3.10+
- 建议使用 CUDA 版 PyTorch（GPU 推理更快）

说明：脚本依赖 `torch` / `torchvision`，建议按官方方式安装（GPU 用 CUDA 版，CPU 用默认版）。

安装依赖（如未安装）：

```powershell
pip install --upgrade -r .\\requirements.txt
```

安装 CUDA 版 PyTorch（示例为 cu124；若你使用其他 CUDA 版本请按官方指引调整）：

```powershell
pip install --upgrade --force-reinstall torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu124
```

验证 CUDA 是否可用：

```powershell
python -c "import torch; print(torch.__version__, torch.version.cuda, torch.cuda.is_available())"
```

## 1.1 关于模型访问（重要）

`briaai/RMBG-2.0` 在 HuggingFace 上是 **gated 模型**：需要在网页上同意条款/申请访问，并在本机登录 HuggingFace 才能下载权重。

登录命令：

```powershell
huggingface-cli login
```

## 2. 使用方法

脚本：`rmbg_batch.py`

基本用法：

```powershell
python rmbg_batch.py -i .\\input_images -o .\\output_png
```

交互式用法（不传 `-i/-o` 会提示输入；不传 `-o` 时默认输出到输入文件夹同级目录的 `<输入名>_rmbg_png`）：

```powershell
python rmbg_batch.py
```

递归处理子目录并保持目录结构：

```powershell
python rmbg_batch.py -i .\\input_images -o .\\output_png -r
```

覆盖已存在的输出文件：

```powershell
python rmbg_batch.py -i .\\input_images -o .\\output_png --overwrite
```

强制用 CPU（避免占用显卡或排查问题）：

```powershell
python rmbg_batch.py -i .\\input_images -o .\\output_png --device cpu
```

仅扫描统计（不推理、不写文件）：

```powershell
python rmbg_batch.py -i .\\input_images -o .\\output_png --dry-run
```

## 2.1 Gradio UI

启动：

```powershell
python .\\gradio_app.py
```

如果出现 `gradio_api/startup-events` 的 502 报错，多数是代理拦截了 localhost。可设置：

```powershell
$env:NO_PROXY = "127.0.0.1,localhost"
```

## 3. 说明

- 模型会自动从 HuggingFace 下载（首次运行会比较慢）。
- RMBG-2.0 包含自定义结构，脚本会使用 `trust_remote_code=True` 进行加载。
- 如果你希望避免 HuggingFace 自动更新远程代码文件，可使用 `--revision <commit_hash>` 固定版本。
- 默认支持扩展名：`.png .jpg .jpeg .webp .bmp .tif .tiff`
