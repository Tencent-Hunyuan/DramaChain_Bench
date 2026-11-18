"""
DramaChain Agent Web 管理界面 — 启动入口

启动:
  dramachain-agent web                 # 默认 127.0.0.1:8502
  dramachain-agent web --port 9000     # 自定义端口
  dramachain-agent web --host 0.0.0.0  # 监听所有网卡：必须设置 DRAMACHAIN_AGENT_WEB_PASSWORD，
                                       # 并用 DRAMACHAIN_AGENT_ALLOWED_HOSTS 列出访问时用的主机名 / IP
"""

import argparse
import ipaddress
import os
import sys


def is_loopback(host: str) -> bool:
    if host.strip().lower() == "localhost":
        return True
    try:
        return ipaddress.ip_address(host.strip().strip("[]")).is_loopback
    except ValueError:
        return False


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="dramachain-agent web", description="DramaChain Agent Web 管理界面")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8502)
    args = parser.parse_args(argv)

    from dramachain_agent.paths import AGENT_HOME, require_agent_home
    from dramachain_agent.utils.env_file import load_project_dotenv

    require_agent_home("web")
    load_project_dotenv()
    if not is_loopback(args.host) and not os.environ.get("DRAMACHAIN_AGENT_WEB_PASSWORD", ""):
        print(f"dramachain-agent web: refusing to listen on {args.host} without a password; "
              "set DRAMACHAIN_AGENT_WEB_PASSWORD (and list the host names clients use in "
              "DRAMACHAIN_AGENT_ALLOWED_HOSTS), or use --host 127.0.0.1", file=sys.stderr)
        return 2

    import uvicorn

    from dramachain_agent.web import create_app

    # Same working directory as the batch runners: relative task paths resolve against AGENT_HOME.
    os.chdir(AGENT_HOME)
    app = create_app()

    print(f"\n  DramaChain Agent Web 管理界面启动中...")
    print(f"  地址: http://localhost:{args.port}")
    print(f"  项目目录: {AGENT_HOME}")
    if not is_loopback(args.host) and not os.environ.get("DRAMACHAIN_AGENT_ALLOWED_HOSTS", "").strip():
        print("  注意: 只接受 Host 为 localhost / 127.0.0.1 / ::1 的请求；"
              "从其他地址访问请设置 DRAMACHAIN_AGENT_ALLOWED_HOSTS（逗号分隔的主机名 / IP）")
    print()

    uvicorn.run(app, host=args.host, port=args.port)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
