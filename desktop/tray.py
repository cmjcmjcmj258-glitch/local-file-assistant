from __future__ import annotations

import logging
import threading
from typing import Callable

import pystray
from PIL import Image, ImageDraw
from core.paths import resource_path

logger = logging.getLogger(__name__)


def create_tray_icon_image(size: int = 64) -> Image.Image:
    """Generate a minimalist high-contrast tray icon offline via Pillow."""
    img = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)

    # Rounded dark slate badge
    pad = max(2, size // 16)
    radius = max(8, size // 5)
    draw.rounded_rectangle(
        (pad, pad, size - pad, size - pad),
        radius=radius,
        fill=(24, 24, 27, 255),
        outline=(63, 63, 70, 255),
        width=max(1, size // 32),
    )

    # Minimalist magnifying lens + handle in crisp off-white
    cx = int(size * 0.44)
    cy = int(size * 0.44)
    r = int(size * 0.19)
    stroke = max(2, size // 12)
    draw.ellipse(
        (cx - r, cy - r, cx + r, cy + r),
        outline=(244, 244, 245, 255),
        width=stroke,
    )
    hx1 = int(cx + r * 0.72)
    hy1 = int(cy + r * 0.72)
    hx2 = int(size * 0.74)
    hy2 = int(size * 0.74)
    draw.line((hx1, hy1, hx2, hy2), fill=(96, 165, 250, 255), width=stroke)
    return img


class TrayController:
    """System tray icon and context menu managed via pystray."""

    def __init__(
        self,
        *,
        on_open: Callable[[], None],
        on_toggle_watcher: Callable[[], None],
        on_scan: Callable[[], None],
        on_quit: Callable[[], None],
        is_watcher_running: Callable[[], bool],
        get_hotkey: Callable[[], str],
    ) -> None:
        self._on_open = on_open
        self._on_toggle_watcher = on_toggle_watcher
        self._on_scan = on_scan
        self._on_quit = on_quit
        self._is_watcher_running = is_watcher_running
        self._get_hotkey = get_hotkey
        self._icon: pystray.Icon | None = None
        self._thread: threading.Thread | None = None

    def start(self) -> None:
        if self._icon is not None:
            return
        menu = pystray.Menu(
            pystray.MenuItem(
                lambda _item: f"打开面板 ({self._get_hotkey()})",
                self._wrap(self._on_open),
                default=True,
            ),
            pystray.MenuItem(
                lambda _item: "暂停后台监听" if self._is_watcher_running() else "恢复后台监听",
                self._wrap(self._on_toggle_watcher),
            ),
            pystray.MenuItem(
                "立即扫描索引",
                self._wrap(self._on_scan),
            ),
            pystray.Menu.SEPARATOR,
            pystray.MenuItem(
                "退出程序",
                self._wrap(self._on_quit),
            ),
        )
        with Image.open(resource_path("assets", "tray.ico")) as asset:
            tray_image = asset.copy()
        icon = pystray.Icon(
            "local-file-assistant",
            tray_image,
            "本地文件助手 (离线)",
            menu,
        )
        self._icon = icon
        self._thread = threading.Thread(
            target=icon.run,
            name="file-assistant-tray",
            daemon=True,
        )
        self._thread.start()

    def update_menu(self) -> None:
        if self._icon is not None:
            try:
                self._icon.update_menu()
            except Exception:
                pass

    def stop(self) -> None:
        icon = self._icon
        self._icon = None
        if icon is not None:
            try:
                icon.stop()
            except Exception as exc:
                logger.warning("Failed stopping tray icon: %s", exc)
        thread = self._thread
        self._thread = None
        if thread is not None and thread is not threading.current_thread():
            thread.join(timeout=3.0)

    @staticmethod
    def _wrap(fn: Callable[[], None]) -> Callable[[pystray.Icon, pystray.MenuItem], None]:
        def _handler(_icon: pystray.Icon, _item: pystray.MenuItem) -> None:
            try:
                fn()
            except Exception as exc:
                logger.warning("Tray action failed: %s", exc)

        return _handler
