#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
RMBG-2.0 批量抠图 Gradio UI。
"""

from __future__ import annotations

import os
import time
from pathlib import Path

import gradio as gr
from PIL import Image

from rmbg_batch import (
    DEFAULT_EXTS,
    _apply_mask_to_rgba,
    _calc_output_path,
    _choose_torch_device,
    _ensure_dir,
    _extract_alpha_from_rmbg2_outputs,
    _iter_images,
    _load_rmbg2_model,
)


def _default_output_dir(input_dir: Path) -> Path:
    return input_dir.parent / f"{input_dir.name}_rmbg_png"


def _format_bool(value: bool) -> str:
    return "是" if value else "否"


def run_batch(
    input_dir: str,
    output_dir: str,
    recursive: bool,
    overwrite: bool,
    device: str,
    model_id: str,
    revision: str,
    keep_rgb: bool,
    progress=gr.Progress(track_tqdm=False),
):
    input_path = Path(input_dir).expanduser().resolve()
    if not input_path.exists() or not input_path.is_dir():
        return f"输入目录无效：{input_path}"

    if output_dir.strip():
        output_path = Path(output_dir).expanduser().resolve()
    else:
        output_path = _default_output_dir(input_path)

    if output_path.exists() and not output_path.is_dir():
        return f"输出路径存在但不是目录：{output_path}"

    images = sorted(_iter_images(input_path, DEFAULT_EXTS, recursive))
    if not images:
        return f"未找到图片：{input_path}"

    _ensure_dir(output_path)

    log_lines = [
        "RMBG 批量抠图",
        f"- 输入：{input_path}",
        f"- 输出：{output_path}",
        f"- 文件数：{len(images)}",
        f"- 递归：{_format_bool(recursive)}",
        f"- 覆盖：{_format_bool(overwrite)}",
        f"- 模型：{model_id}",
        f"- 设备：{device}",
    ]
    if revision.strip():
        log_lines.append(f"- revision：{revision.strip()}")

    torch_device = _choose_torch_device(device)
    log_lines.append(f"- 实际 device：{torch_device}")

    model = _load_rmbg2_model(model_id, device=torch_device, revision=revision.strip())
    import torch
    from torchvision import transforms

    torch.set_float32_matmul_precision("high")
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

    total = len(images)
    progress(0, desc="准备中")
    for idx, img_path in enumerate(images, start=1):
        out_path = _calc_output_path(img_path, input_path, output_path)
        if out_path.exists() and not overwrite:
            skipped += 1
            progress(idx / total, desc=f"跳过：{img_path.name}")
            continue

        try:
            _ensure_dir(out_path.parent)
            with Image.open(img_path) as im:
                im_load = im.convert("RGB")
                input_tensor = transform_image(im_load).unsqueeze(0).to(torch_device)
                with torch.no_grad():
                    outputs = model(input_tensor)
                alpha_l = _extract_alpha_from_rmbg2_outputs(outputs, original_size=im_load.size)
                out_im = _apply_mask_to_rgba(im_load, alpha_l, keep_rgb=keep_rgb)
                out_im.save(out_path, format="PNG")
            processed += 1
        except Exception as e:
            failed += 1
            log_lines.append(f"失败：{img_path} -> {out_path}  原因：{e}")

        progress(idx / total, desc=f"处理中：{img_path.name}")

    log_lines.append(f"完成 处理：{processed}，跳过：{skipped}，失败：{failed}")
    log_lines.append(f"输出目录：{output_path}")
    return "\n".join(log_lines)


def build_ui():
    with gr.Blocks(title="RMBG-2.0 批量抠图") as demo:
        gr.Markdown("## RMBG-2.0 批量抠图")
        with gr.Row():
            input_dir = gr.Textbox(label="📁 输入文件夹", placeholder="例如：E:\\images")
            output_dir = gr.Textbox(
                label="📁 输出文件夹",
                placeholder="留空则默认输出到输入同级目录：<输入名>_rmbg_png",
            )

        with gr.Row():
            recursive = gr.Checkbox(value=False, label="递归子目录")
            overwrite = gr.Checkbox(value=False, label="覆盖已存在输出")
            keep_rgb = gr.Checkbox(value=False, label="保持 RGB（仍写入 alpha）")

        with gr.Row():
            device = gr.Dropdown(choices=["auto", "cuda", "cpu"], value="auto", label="设备")
            model_id = gr.Textbox(value="briaai/RMBG-2.0", label="模型ID")
            revision = gr.Textbox(label="Revision（可选）", placeholder="如 commit hash / tag / refs/...")

        run_btn = gr.Button("开始抠图", variant="primary")
        output_log = gr.Textbox(lines=16, label="日志", interactive=False)

        run_btn.click(
            run_batch,
            inputs=[input_dir, output_dir, recursive, overwrite, device, model_id, revision, keep_rgb],
            outputs=[output_log],
        )

    return demo


if __name__ == "__main__":
    # 避免代理拦截 localhost 导致 Gradio 自检请求失败（502）
    for key in ("NO_PROXY", "no_proxy"):
        current = os.environ.get(key, "")
        parts = [p.strip() for p in current.split(",") if p.strip()]
        for host in ("127.0.0.1", "localhost"):
            if host not in parts:
                parts.append(host)
        os.environ[key] = ",".join(parts)

    ui = build_ui()
    ui.launch(server_name="127.0.0.1", share=False)
