#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
使用 PyInstaller 打包程序的脚本。
注意：这将产生一个非常大的分发包。
"""

import os
import subprocess
import shutil
from pathlib import Path

def build():
    print("开始打包准备...")
    
    # 检查 PyInstaller
    try:
        import PyInstaller
    except ImportError:
        print("正在安装 PyInstaller...")
        subprocess.check_call(["pip", "install", "pyinstaller"])

    current_dir = Path(__file__).parent.resolve()
    
    # 获取 gradio 资源路径
    import gradio
    gradio_path = Path(gradio.__file__).parent
    
    # 打包命令
    # --onedir: 产生一个目录
    # --noconsole: 不显示黑窗口
    # --add-data: 包含 gradio 静态资源
    cmd = [
        "pyinstaller",
        "--noconsole",
        "--onedir",
        "--name=一键抠图",
        f"--add-data={gradio_path};gradio",
        "--hidden-import=gradio",
        "--collect-all=gradio",
        "--collect-all=timm",
        "--collect-all=kornia",
        "gradio_app.py"
    ]
    
    print(f"执行打包命令: {' '.join(cmd)}")
    subprocess.run(cmd, check=True)
    
    print("打包完成！请查看 dist 目录。")

if __name__ == "__main__":
    build()
