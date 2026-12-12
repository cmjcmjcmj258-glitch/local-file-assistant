"""Offline defaults applied before the desktop and inference libraries load."""

import os
import sys


OFFLINE_ENV = {
    "HF_HUB_OFFLINE": "1",
    "TRANSFORMERS_OFFLINE": "1",
    "HF_DATASETS_OFFLINE": "1",
    "HF_HUB_DISABLE_TELEMETRY": "1",
    "DO_NOT_TRACK": "1",
    "NO_PROXY": "127.0.0.1,localhost,::1",
    "no_proxy": "127.0.0.1,localhost,::1",
}
LOOPBACK = {"127.0.0.1", "localhost", "::1"}


def configure_offline() -> None:
    os.environ.update(OFFLINE_ENV)
    if os.name == "nt":
        os.environ["WEBVIEW2_ADDITIONAL_BROWSER_ARGUMENTS"] = (
            "--disable-background-networking --disable-component-update "
            "--disable-domain-reliability --disable-sync --no-pings --no-proxy-server"
        )


def restrict_python_network(on_block=None) -> None:
    """Restrict the entry point process's Python socket operations to loopback."""
    def audit(event, args):
        if event in {"socket.getaddrinfo", "socket.gethostbyname", "socket.gethostbyname_ex",
                     "socket.gethostbyaddr", "socket.getnameinfo"}:
            host = args[0]
            if isinstance(host, tuple):
                host = host[0]
        elif event in {"socket.connect", "socket.bind", "socket.sendto", "socket.sendmsg"}:
            address = args[-1]
            if not isinstance(address, tuple):
                return
            host = address[0]
        else:
            return
        if isinstance(host, bytes):
            host = host.decode("ascii", errors="replace")
        if host not in LOOPBACK:
            if on_block is not None:
                on_block(event, host)
            raise PermissionError(f"Local-only network policy blocked {event} to {host!r}")

    sys.addaudithook(audit)
