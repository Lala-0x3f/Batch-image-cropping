#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
使用 PowerShell 在桌面创建快捷方式（无需第三方库）。
"""

import os
import subprocess
from pathlib import Path

def create_shortcut():
    current_dir = Path(__file__).parent.resolve()
    target_path = current_dir / "启动一键抠图.bat"
    shortcut_path = Path(os.environ["USERPROFILE"]) / "Desktop" / "一键抠图.lnk"
    
    if not target_path.exists():
        print(f"找不到启动脚本：{target_path}")
        return

    # PowerShell 脚本内容
    ps_script = f"""
    $WshShell = New-Object -ComObject WScript.Shell
    $Shortcut = $WshShell.CreateShortcut("{shortcut_path}")
    $Shortcut.TargetPath = "{target_path}"
    $Shortcut.WorkingDirectory = "{current_dir}"
    $Shortcut.IconLocation = "shell32.dll,248"  # 使用系统图标
    $Shortcut.Save()
    """
    
    try:
        subprocess.run(["powershell", "-Command", ps_script], check=True, capture_output=True)
        print(f"成功！快捷方式已创建在桌面：{shortcut_path}")
    except subprocess.CalledProcessError as e:
        print(f"创建快捷方式失败：{e.stderr.decode('gbk', errors='ignore')}")

if __name__ == "__main__":
    create_shortcut()
