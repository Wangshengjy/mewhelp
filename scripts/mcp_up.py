"""ch08 · 起两台业务 MCP Server(独立后台进程,Windows)。

用法:.\\.venv\\Scripts\\python.exe scripts/mcp_up.py
- 经 CIM Win32_Process.Create 拉起(父进程 WmiPrvSE,脱离当前 shell 的进程树/作业对象,
  命令结束后照常存活;Popen 子进程会被调用方回收,实测起完即死——同 classifier_ctl 的教训);
- stdout/stderr 落 log/mcp-*.log,pid 落 data/mcp-*.pid;
- MOCK_DELAY_SECONDS 可为工具调用注入人为延迟(验收 6);
- 已在跑(端口被占)则跳过,幂等。
"""

import socket
import sys
import time
from pathlib import Path

from scripts.ch10.classifier_ctl import _cim_create

ROOT = Path(__file__).resolve().parents[1]

SERVERS = [
    ("logistics", ROOT / "mcp_servers" / "logistics_server.py", 8101),
    ("aftersales", ROOT / "mcp_servers" / "aftersales_server.py", 8102),
]


def _port_open(port: int) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.settimeout(0.5)
        return sock.connect_ex(("127.0.0.1", port)) == 0


def _read_pid(pid_file: Path) -> int | None:
    try:
        return int(pid_file.read_text(encoding="utf-8").strip())
    except (OSError, ValueError):
        return None


def up() -> None:
    (ROOT / "log").mkdir(exist_ok=True)
    (ROOT / "data").mkdir(exist_ok=True)
    for name, script, port in SERVERS:
        pid_file = ROOT / "data" / f"mcp-{name}.pid"
        if _port_open(port):
            print(f"mcp-{name}: 端口 {port} 已被占用(可能已在跑),跳过")
            continue
        log_file = ROOT / "log" / f"mcp-{name}.log"
        # 外面包一层 powershell 提供有效 std 句柄,崩溃栈留到日志;端口由脚本内默认值决定
        launcher_ps1 = ROOT / "data" / f"mcp-{name}-launch.ps1"
        launcher_ps1.write_text(
            f'& "{sys.executable}" "{script}" *>> "{log_file}"\n',
            encoding="utf-8",
        )
        commandline = (
            f'powershell.exe -NoProfile -ExecutionPolicy Bypass -File "{launcher_ps1}"'
        )
        code, pid = _cim_create(commandline)
        if code != 0:
            print(f"mcp-{name}: CIM 启动失败 返回 {code},看 {log_file}")
            continue
        pid_file.write_text(str(pid), encoding="utf-8")
        print(f"mcp-{name}: pid={pid} port={port} log={log_file.name}")
    # 起完探活 5s,失败提示看日志
    for _name, _script, port in SERVERS:
        deadline = time.time() + 5
        while time.time() < deadline and not _port_open(port):
            time.sleep(0.2)
        if _port_open(port):
            print(f"  :{port} 就绪")
        else:
            print(f"  :{port} 5s 内未就绪——请查看 log/mcp-*.log")


if __name__ == "__main__":
    up()
