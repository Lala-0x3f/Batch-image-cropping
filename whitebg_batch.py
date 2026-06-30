#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
使用 BRIA RMBG 模型批量抠图（输出 PNG 透明背景）。

特点：
- 输入/输出文件夹
- 支持递归扫描子目录并保持目录结构
- 进度条 + 清晰的终端交互（Rich）
- 可选覆盖/跳过已存在文件

依赖：
pip install transformers accelerate safetensors huggingface_hub rich pillow tqdm torchvision timm kornia
并确保安装了 CUDA 版 torch（如需 GPU）
"""

from __future__ import annotations

import argparse
import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence

from PIL import Image
from rich.console import Console
from rich.progress import (
    BarColumn,
    MofNCompleteColumn,
    Progress,
    SpinnerColumn,
    TextColumn,
    TimeElapsedColumn,
    TimeRemainingColumn,
)
from rich.prompt import Confirm, Prompt

console = Console()


DEFAULT_EXTS = (".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff")
DEFAULT_MODEL_ID = "briaai/RMBG-2.0"


@dataclass(frozen=True)
class CliArgs:
    input_dir: Path
    output_dir: Path
    recursive: bool
    overwrite: bool
    exts: tuple[str, ...]
    model: str
    device: str  # auto|cpu|cuda
    revision: str
    dry_run: bool
    keep_rgb: bool
    quiet: bool
    yes: bool


def _parse_args() -> CliArgs:
    parser = argparse.ArgumentParser(
        description="使用 RMBG-2.0 批量抠图，输出透明背景 PNG。",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("-i", "--input", dest="input_dir", help="输入图片文件夹")
    parser.add_argument("-o", "--output", dest="output_dir", help="输出 PNG 文件夹")
    parser.add_argument(
        "--no-recursive",
        dest="recursive",
        action="store_false",
        help="不递归扫描子目录（默认：递归扫描）",
    )
    parser.set_defaults(recursive=True)
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="覆盖已存在的输出文件（默认：跳过）",
    )
    parser.add_argument(
        "--ext",
        action="append",
        default=[],
        help="允许的图片扩展名（可多次指定）。例如：--ext .png --ext .jpg",
    )
    parser.add_argument(
        "--model",
        default=DEFAULT_MODEL_ID,
        help="HuggingFace 模型ID（RMBG-2.0 默认是 gated 模型，需先获得访问权限并登录）。",
    )
    parser.add_argument(
        "--device",
        choices=["auto", "cpu", "cuda"],
        default="auto",
        help="推理设备选择（auto 会优先使用 CUDA）",
    )
    parser.add_argument(
        "--revision",
        default="",
        help="固定模型版本（HuggingFace revision，如 commit hash / tag / refs/...）。为空表示使用 main 并在必要时自动回退。",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="仅扫描与展示统计，不做实际抠图/写文件",
    )
    parser.add_argument(
        "--keep-rgb",
        action="store_true",
        help="输出保持 RGB（仍会写入 alpha），避免部分查看器误判为 RGBA 颜色空间",
    )
    parser.add_argument(
        "-q",
        "--quiet",
        action="store_true",
        help="减少输出（仍会显示进度条）",
    )
    parser.add_argument(
        "-y",
        "--yes",
        action="store_true",
        help="跳过交互确认，直接开始处理（适合脚本/批处理场景）",
    )
    ns = parser.parse_args()

    def ask_text(label: str, default: str) -> str:
        while True:
            console.print(f"{label}：")
            if default:
                console.print(f"[dim]（直接回车使用默认：{default}）[/dim]")
            value = console.input().strip()
            if value:
                return value
            if default:
                return default
            console.print("[red]请输入有效内容。[/red]")

    def ask_path(label: str, default_path: Path) -> Path:
        default_str = str(default_path)
        value = ask_text(label, default_str)
        return Path(value)

    def default_output_dir_for(input_path: Path) -> Path:
        # 默认输出在输入文件夹“旁边”：同级目录下的 <输入名>_whitebg_png
        return input_path.parent / f"{input_path.name}_whitebg_png"

    input_dir = Path(ns.input_dir) if ns.input_dir else None
    output_dir = Path(ns.output_dir) if ns.output_dir else None

    if input_dir is None:
        if ns.yes or not sys.stdin.isatty():
            input_dir = Path.cwd()
        else:
            input_dir = ask_path("📁输入文件夹", Path.cwd())
    input_dir = input_dir.expanduser().resolve()

    if output_dir is None:
        default_out = default_output_dir_for(input_dir)
        if ns.yes or not sys.stdin.isatty():
            output_dir = default_out
        else:
            output_dir = ask_path("📁输出文件夹", default_out)

    exts_raw: Sequence[str] = ns.ext
    exts = tuple((e if e.startswith(".") else f".{e}").lower() for e in exts_raw) if exts_raw else DEFAULT_EXTS

    return CliArgs(
        input_dir=input_dir,
        output_dir=output_dir,
        recursive=bool(ns.recursive),
        overwrite=bool(ns.overwrite),
        exts=exts,
        model=str(ns.model),
        device=str(ns.device),
        revision=str(ns.revision or ""),
        dry_run=bool(ns.dry_run),
        keep_rgb=bool(ns.keep_rgb),
        quiet=bool(ns.quiet),
        yes=bool(ns.yes),
    )


def _iter_images(input_dir: Path, exts: tuple[str, ...], recursive: bool) -> Iterable[Path]:
    if recursive:
        yield from (p for p in input_dir.rglob("*") if p.is_file() and p.suffix.lower() in exts)
    else:
        yield from (p for p in input_dir.iterdir() if p.is_file() and p.suffix.lower() in exts)


def _ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def _calc_output_path(input_path: Path, input_root: Path, output_root: Path) -> Path:
    rel = input_path.relative_to(input_root)
    out_rel = rel.with_suffix(".png")
    return output_root / out_rel


def _choose_torch_device(device: str):
    import torch

    if device == "cpu":
        return torch.device("cpu")
    if device == "cuda":
        return torch.device("cuda:0")
    return torch.device("cuda:0") if torch.cuda.is_available() else torch.device("cpu")


def _load_rmbg2_model(model_id: str, device, revision: str):
    """
    RMBG-2.0 通常以 AutoModelForImageSegmentation 方式使用（部分 transformers 版本下 pipeline 会报：
    “This model introduces a custom pipeline without specifying its implementation.”）。
    """
    from transformers import AutoConfig, AutoModelForImageSegmentation

    try:
        kwargs = {"trust_remote_code": True}
        if revision:
            kwargs["revision"] = revision
        config = AutoConfig.from_pretrained(model_id, **kwargs)
        # 一些 RMBG-2.0 的自定义 Config 可能未调用 PretrainedConfig.__init__，
        # 导致 transformers 在 tie_weights 阶段读取缺失属性时报错。
        if not hasattr(config, "is_encoder_decoder"):
            setattr(config, "is_encoder_decoder", False)
        if not hasattr(config, "tie_word_embeddings"):
            setattr(config, "tie_word_embeddings", False)
        # RMBG 属于纯视觉模型：把 get_text_config 兜底为“返回自身”，避免 transformers
        # 在 tie_weights 阶段进入文本配置分支导致 AttributeError。
        try:
            config.__class__.get_text_config = lambda self, *args, **kwargs: self  # type: ignore[method-assign]
        except Exception:
            pass

        try:
            model = AutoModelForImageSegmentation.from_pretrained(model_id, config=config, **kwargs)
        except AttributeError as e_attr:
            # 某些自定义实现会在 from_pretrained() 末尾调用 tie_weights() 时报错（与文本模型配置相关）。
            # 这里走“from_config + 手动加载权重”的兜底路线，绕开 tie_weights()。
            if "is_encoder_decoder" not in str(e_attr):
                raise

            from huggingface_hub import hf_hub_download
            from safetensors.torch import load_file as safetensors_load
            import torch

            weights_path = None
            is_safe = False
            for filename, safe in [("model.safetensors", True), ("pytorch_model.bin", False)]:
                try:
                    weights_path = hf_hub_download(
                        repo_id=model_id,
                        filename=filename,
                        revision=revision or None,
                    )
                    is_safe = safe
                    break
                except Exception:
                    continue

            if not weights_path:
                raise RuntimeError("未能下载到模型权重文件（model.safetensors/pytorch_model.bin）。") from e_attr

            model = AutoModelForImageSegmentation.from_config(config, trust_remote_code=True)
            state_dict = safetensors_load(weights_path) if is_safe else torch.load(weights_path, map_location="cpu")
            model.load_state_dict(state_dict, strict=False)
    except Exception as e:
        msg = str(e)
        if "401" in msg or "403" in msg or "gated" in msg.lower() or "GatedRepoError" in msg:
            raise RuntimeError(
                "模型下载被拒绝（可能是 gated 模型未授权/未登录）。\n"
                "处理步骤：\n"
                "1) 访问 https://huggingface.co/briaai/RMBG-2.0 并按页面要求申请/同意条款\n"
                "2) 终端登录：huggingface-cli login\n"
                "3) 重新运行脚本（必要时加 --revision 固定版本）"
            ) from e
        raise

    model.to(device)
    model.eval()
    return model


def _extract_alpha_from_rmbg2_outputs(outputs, original_size: tuple[int, int]) -> Image.Image:
    import numpy as np
    import torch

    pred = None
    if isinstance(outputs, torch.Tensor):
        pred = outputs
    elif isinstance(outputs, (list, tuple)) and outputs:
        last = outputs[-1]
        if isinstance(last, torch.Tensor):
            pred = last
    elif hasattr(outputs, "logits") and isinstance(outputs.logits, torch.Tensor):
        pred = outputs.logits

    if pred is None:
        raise ValueError(f"无法从模型输出解析预测张量，输出类型：{type(outputs)}")

    pred = pred.sigmoid().detach().float().cpu()
    # 兼容形状：HxW / 1xHxW / 1x1xHxW
    if pred.ndim == 4:
        pred = pred[0, 0]
    elif pred.ndim == 3:
        pred = pred[0]
    if pred.ndim != 2:
        raise ValueError(f"预测张量形状异常：{tuple(pred.shape)}")

    mask_u8 = (pred.clamp(0, 1).numpy() * 255.0).astype(np.uint8)
    mask_pil = Image.fromarray(mask_u8, mode="L")
    if mask_pil.size != original_size:
        mask_pil = mask_pil.resize(original_size, resample=Image.BILINEAR)
    return mask_pil


def _apply_mask_to_rgba(image: Image.Image, mask_l: Image.Image, keep_rgb: bool) -> Image.Image:
    base = image.convert("RGB")
    # 创建白色背景
    white_bg = Image.new("RGB", base.size, (255, 255, 255))
    # 用 mask 作为合成权重，将前景贴到白底上
    result = Image.composite(base, white_bg, mask_l)
    return result


def main() -> int:
    args = _parse_args()

    input_dir = args.input_dir.expanduser().resolve()
    output_dir = args.output_dir.expanduser().resolve()

    if not input_dir.exists() or not input_dir.is_dir():
        console.print(f"[red]输入文件夹不存在或不是目录：[/red]{input_dir}")
        return 2

    if output_dir.exists() and not output_dir.is_dir():
        console.print(f"[red]输出路径存在但不是目录：[/red]{output_dir}")
        return 2

    images = sorted(_iter_images(input_dir, args.exts, args.recursive))
    if not images:
        console.print(f"[yellow]未找到图片：[/yellow]{input_dir}（扩展名：{', '.join(args.exts)}）")
        return 0

    if not args.quiet:
        console.print("[bold]RMBG 批量抠图[/bold]")
        console.print(f"- 输入：{input_dir}")
        console.print(f"- 输出：{output_dir}")
        console.print(f"- 文件数：{len(images)}")
        console.print(f"- 递归：{'是' if args.recursive else '否'}")
        console.print(f"- 覆盖：{'是' if args.overwrite else '否（已存在则跳过）'}")
        console.print(f"- 模型：{args.model}")
        console.print(f"- 设备：{args.device}")
        if args.revision:
            console.print(f"- revision：{args.revision}")

    if not args.dry_run:
        _ensure_dir(output_dir)

        if not args.yes:
            if not Confirm.ask("确认开始抠图？", default=True):
                console.print("已取消。")
                return 0

    import torch
    from torchvision import transforms

    torch_device = _choose_torch_device(args.device)
    if not args.quiet:
        console.print(f"- 实际 device：{torch_device}")

    if args.dry_run:
        console.print("[green]dry-run：仅展示统计，不执行推理与写文件。[/green]")
        return 0

    model = _load_rmbg2_model(args.model, device=torch_device, revision=args.revision)
    torch.set_float32_matmul_precision("high")

    # RMBG-2.0 官方推荐输入 1024x1024
    image_size = (1024, 1024)
    transform_image = transforms.Compose(
        [
            transforms.Resize(image_size),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ]
    )

    skipped = 0
    failed = 0
    processed = 0

    progress = Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        BarColumn(),
        MofNCompleteColumn(),
        TimeElapsedColumn(),
        TimeRemainingColumn(),
        console=console,
    )

    with progress:
        task_id = progress.add_task("抠图中", total=len(images))
        for img_path in images:
            out_path = _calc_output_path(img_path, input_dir, output_dir)
            if out_path.exists() and not args.overwrite:
                skipped += 1
                progress.advance(task_id, 1)
                continue

            try:
                _ensure_dir(out_path.parent)
                with Image.open(img_path) as im:
                    im_load = im.convert("RGB")
                    input_tensor = transform_image(im_load).unsqueeze(0).to(torch_device)
                    with torch.no_grad():
                        outputs = model(input_tensor)
                    alpha_l = _extract_alpha_from_rmbg2_outputs(outputs, original_size=im_load.size)
                    out_im = _apply_mask_to_rgba(im_load, alpha_l, keep_rgb=args.keep_rgb)
                    out_im.save(out_path, format="PNG")
                processed += 1
            except Exception as e:
                failed += 1
                if not args.quiet:
                    console.print(f"[red]失败：[/red]{img_path} -> {out_path}  原因：{e}")
            finally:
                progress.advance(task_id, 1)

    console.print(
        f"[bold]完成[/bold] 处理：{processed}，跳过：{skipped}，失败：{failed}，输出：{output_dir}"
    )
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
