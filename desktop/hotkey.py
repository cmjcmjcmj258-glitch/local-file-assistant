from __future__ import annotations

import logging
import threading
from typing import Callable

from pynput import keyboard

logger = logging.getLogger(__name__)

_MODIFIER_MAP = {
    "alt": "<alt>",
    "lalt": "<alt_l>",
    "ralt": "<alt_r>",
    "ctrl": "<ctrl>",
    "control": "<ctrl>",
    "shift": "<shift>",
    "win": "<cmd>",
    "cmd": "<cmd>",
    "super": "<cmd>",
}

_SPECIAL_KEY_MAP = {
    "space": "<space>",
    "tab": "<tab>",
    "enter": "<enter>",
    "return": "<enter>",
    "esc": "<esc>",
    "escape": "<esc>",
    "backspace": "<backspace>",
    "delete": "<delete>",
    "insert": "<insert>",
    "home": "<home>",
    "end": "<end>",
    "pageup": "<page_up>",
    "pagedown": "<page_down>",
    "up": "<up>",
    "down": "<down>",
    "left": "<left>",
    "right": "<right>",
    **{f"f{i}": f"<f{i}>" for i in range(1, 25)},
}


def normalize_hotkey_to_pynput(display_hotkey: str) -> tuple[str, str]:
    """Validate and convert a display hotkey (e.g. 'Alt+Space') to pynput format.

    Returns (canonical_display_hotkey, pynput_hotkey_expr).
    """
    raw = (display_hotkey or "").strip()
    if not raw:
        raise ValueError("Hotkey cannot be empty")

    tokens = [t.strip() for t in raw.split("+") if t.strip()]
    if len(tokens) < 2:
        raise ValueError("Hotkey must include at least one modifier and one key (e.g. Alt+Space)")

    modifiers_pynput: list[str] = []
    modifiers_display: list[str] = []
    main_key_pynput: str | None = None
    main_key_display: str | None = None

    for tok in tokens:
        low = tok.lower().strip("<>")
        if low in _MODIFIER_MAP:
            pyn_mod = _MODIFIER_MAP[low]
            if pyn_mod not in modifiers_pynput:
                modifiers_pynput.append(pyn_mod)
                disp = "Win" if low in ("win", "cmd", "super") else low.capitalize()
                if low == "control":
                    disp = "Ctrl"
                modifiers_display.append(disp)
            continue

        if main_key_pynput is not None:
            raise ValueError(f"Multiple non-modifier keys in hotkey: '{display_hotkey}'")

        if low in _SPECIAL_KEY_MAP:
            main_key_pynput = _SPECIAL_KEY_MAP[low]
            main_key_display = low.upper() if low.startswith("f") and low[1:].isdigit() else low.capitalize()
        elif len(low) == 1 and low.isalnum():
            main_key_pynput = low
            main_key_display = low.upper()
        else:
            raise ValueError(f"Unsupported key token '{tok}' in hotkey '{display_hotkey}'")

    if not modifiers_pynput or main_key_pynput is None or main_key_display is None:
        raise ValueError("Hotkey must combine at least one modifier (Alt/Ctrl/Shift/Win) and a key")

    canonical_display = "+".join([*modifiers_display, main_key_display])
    pynput_expr = "+".join([*modifiers_pynput, main_key_pynput])
    return canonical_display, pynput_expr


class GlobalHotkeyController:
    """Manages a global hotkey listener that triggers toggle_callback safely."""

    def __init__(self, hotkey: str, callback: Callable[[], None]) -> None:
        canonical, expr = normalize_hotkey_to_pynput(hotkey)
        self._display_hotkey = canonical
        self._pynput_expr = expr
        self._callback = callback
        self._lock = threading.Lock()
        self._listener: keyboard.GlobalHotKeys | None = None

    @property
    def current_hotkey(self) -> str:
        with self._lock:
            return self._display_hotkey

    def start(self) -> None:
        with self._lock:
            self._stop_locked()
            self._start_locked()

    def update(self, new_hotkey: str) -> str:
        canonical, expr = normalize_hotkey_to_pynput(new_hotkey)
        with self._lock:
            self._display_hotkey = canonical
            self._pynput_expr = expr
            if self._listener is not None:
                self._stop_locked()
                self._start_locked()
        return canonical

    def stop(self) -> None:
        with self._lock:
            self._stop_locked()

    def _on_activate(self) -> None:
        try:
            self._callback()
        except Exception as exc:
            logger.warning("Global hotkey callback failed: %s", exc)

    def _start_locked(self) -> None:
        listener = keyboard.GlobalHotKeys({self._pynput_expr: self._on_activate})
        listener.daemon = True
        listener.start()
        self._listener = listener

    def _stop_locked(self) -> None:
        listener = self._listener
        self._listener = None
        if listener is not None:
            try:
                listener.stop()
            except Exception as exc:
                logger.warning("Failed stopping hotkey listener: %s", exc)
            try:
                if listener is not threading.current_thread() and listener.is_alive():
                    listener.join(timeout=2.0)
            except Exception:
                pass
