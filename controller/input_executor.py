"""Single owner of injected inputs. No capture or inference work under this lock."""

import threading
import time

from ai.inference import Action
from config.preferences import MOVES
from safety.nogo_zone import Decision

DRY = "Dry-Run"
SEMI = "Semi-Auto"
FULL = "Full-Auto"
MODES = (DRY, SEMI, FULL)


def filtered(action, mode, prefs, decision):
    if not decision.allowed or mode not in MODES:
        return Action()
    allowed = set(prefs.interactions) | {"tab"}
    if mode != SEMI:
        allowed.update(MOVES)
    if prefs.camera == "right":
        allowed.discard("mouse_right")
    held = set(action.held) & allowed
    taps = set(action.taps) & allowed
    for pair in ({"w", "s"}, {"a", "d"}):
        if pair <= held | taps:
            held -= pair
            taps -= pair
    mouse = (0, 0)
    if mode != SEMI and prefs.camera != "off":
        mouse = tuple(
            int(max(-100, min(100, d * prefs.gain))) if abs(d) >= 3 else 0
            for d in action.mouse
        )
        if prefs.camera == "right" and any(mouse):
            held.add("mouse_right")
    return Action(frozenset(held), frozenset(taps), mouse)


class InputExecutor:
    def __init__(self, backend, focus, stop):
        self.backend, self.focus, self.stop = backend, focus, stop
        self.lock = threading.RLock()
        self.owned = set()
        self.expires = {}
        self.heartbeat = None
        self.failure = ""

    def up(self, key):
        self.backend.key(key, False)
        self.owned.discard(key)
        self.expires.pop(key, None)

    def release(self):
        with self.lock:
            for key in tuple(self.owned):
                try:
                    self.up(key)
                except OSError as exc:
                    self.failure = f"Không thể nhả {key}: {exc}"
                    self.stop.set()

    def moving(self):
        with self.lock:
            return self.owned.intersection(MOVES)

    def abort(self, reason=""):
        self.stop.set()
        if reason:
            self.failure = reason
        self.release()

    def guard(self, stamp):
        if self.stop.is_set():
            return False
        if time.monotonic() - stamp > 0.5 or not self.focus():
            self.abort("Đã ngắt · mất focus hoặc khung hình quá cũ")
            return False
        return True

    def apply(self, action, decision: Decision, stamp):
        with self.lock:
            if not decision.allowed or not self.guard(stamp):
                self.release()
                return
            self.heartbeat = stamp
            for k in self.owned - action.held:
                self.up(k)
            for k in sorted((action.held | action.taps) - self.owned):
                if not self.guard(stamp):
                    return
                if self.backend.down(k):
                    continue  # never take ownership of a physically held key
                self.backend.key(k, True)
                self.owned.add(k)
                if k not in action.held:
                    self.expires[k] = time.monotonic() + 0.04
            if any(action.mouse) and self.guard(stamp):
                self.backend.move(*action.mouse)

    def watch(self):
        try:
            while not self.stop.wait(0.01):
                with self.lock:
                    if self.heartbeat is not None and not self.guard(self.heartbeat):
                        return
                    for key, expiry in list(self.expires.items()):
                        if time.monotonic() >= expiry:
                            self.up(key)
        except Exception as exc:  # noqa: BLE001 - stop on a Windows backend failure
            self.abort(str(exc))
        finally:
            self.release()
