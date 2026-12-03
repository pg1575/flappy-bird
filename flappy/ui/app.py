"""Application shell: window + scaling, settings persistence, scene switching."""
from __future__ import annotations

import json
import os
from pathlib import Path

import pygame

from ..config import DIFFICULTIES, DIFFICULTY_NAMES
from .assets import ROOT, MUTED, Assets, text

CANVAS_W, CANVAS_H = 1176, 900
SAVE_FILE = Path(os.environ.get("FLAPPY_SAVE", Path.home() / ".flappy_rl.json"))
MODELS_DIR = ROOT / "models"

DEFAULT_SETTINGS = {
    "difficulty": "Normal",
    "theme": "Auto",
    "bird": "Random",
    "pipes": "Green",
    "volume": 0.6,
    "muted": False,
    "show_fps": False,
    "fullscreen": False,
    "ai_level": "Pro",
    "highscores": {},
    "versus": {"you": 0, "ai": 0},
    "games_played": 0,
}


class App:
    def __init__(self, start: str = "menu", headless: bool = False, **scene_kw):
        if headless:
            os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
            os.environ.setdefault("SDL_AUDIODRIVER", "dummy")
        try:
            import torch
            torch.set_num_threads(1)   # tiny network: one thread is fastest and keeps the UI smooth
        except ImportError:
            pass
        pygame.mixer.pre_init(44100, -16, 1, 512)
        pygame.init()
        pygame.display.set_caption("Flappy Bird RL")
        self.headless = headless
        self.settings = self._load_settings()
        self.fullscreen = False
        self._make_window()
        # Scenes always draw onto a fixed-size canvas, which is then scaled to
        # fit the window. This keeps the layout identical on every screen size.
        self.canvas = pygame.Surface((CANVAS_W, CANVAS_H)).convert()
        self._view = pygame.Rect(0, 0, CANVAS_W, CANVAS_H)
        self.clock = pygame.time.Clock()
        self.assets = Assets()
        try:
            pygame.display.set_icon(self.assets.image("yellowbird-midflap.png", scale=1))
        except pygame.error:
            pass
        self.assets.volume = self.settings["volume"]
        self.assets.muted = self.settings["muted"]
        if self.settings["fullscreen"] and not headless:
            self.set_fullscreen(True)
        from .renderer import WorldRenderer
        self.renderer = WorldRenderer(self.assets)
        self._agents: dict[str, object] = {}
        self.running = True
        self.scene = None
        self.goto(start, **scene_kw)

    # ── window / scaling ───────────────────────────────────────────────
    def _make_window(self) -> None:
        if self.headless:
            pygame.display.set_mode((CANVAS_W, CANVAS_H))
            return
        try:
            dw, dh = pygame.display.get_desktop_sizes()[0]
        except (AttributeError, IndexError, pygame.error):
            info = pygame.display.Info()
            dw, dh = info.current_w or CANVAS_W, info.current_h or CANVAS_H
        # Leave room for the taskbar and title bar on small (e.g. 1366x768) screens.
        s = min(1.0, dw * 0.96 / CANVAS_W, dh * 0.86 / CANVAS_H)
        pygame.display.set_mode((int(CANVAS_W * s), int(CANVAS_H * s)), pygame.RESIZABLE)

    def set_fullscreen(self, on: bool) -> None:
        if self.headless:
            return
        self.fullscreen = on
        if on:
            pygame.display.set_mode((0, 0), pygame.FULLSCREEN)
        else:
            self._make_window()
        self.settings["fullscreen"] = on
        self.save_settings()

    def toggle_fullscreen(self) -> None:
        self.set_fullscreen(not self.fullscreen)

    def present(self) -> None:
        """Scale the canvas into the window, letterboxing to keep the aspect ratio."""
        win = pygame.display.get_surface()
        ww, wh = win.get_size()
        if (ww, wh) == (CANVAS_W, CANVAS_H):
            win.blit(self.canvas, (0, 0))
            self._view = pygame.Rect(0, 0, CANVAS_W, CANVAS_H)
            return
        s = min(ww / CANVAS_W, wh / CANVAS_H)
        size = (max(1, int(CANVAS_W * s)), max(1, int(CANVAS_H * s)))
        self._view = pygame.Rect((ww - size[0]) // 2, (wh - size[1]) // 2, *size)
        win.fill((0, 0, 0))
        win.blit(pygame.transform.smoothscale(self.canvas, size), self._view.topleft)

    def to_canvas(self, pos) -> tuple[int, int]:
        v = self._view
        if v.size == (CANVAS_W, CANVAS_H):
            return int(pos[0] - v.x), int(pos[1] - v.y)
        return (int((pos[0] - v.x) * CANVAS_W / v.w), int((pos[1] - v.y) * CANVAS_H / v.h))

    def mouse_pos(self) -> tuple[int, int]:
        if self.headless:
            return (-1, -1)
        return self.to_canvas(pygame.mouse.get_pos())

    def _map_event(self, ev: pygame.event.Event) -> pygame.event.Event:
        if ev.type in (pygame.MOUSEMOTION, pygame.MOUSEBUTTONDOWN, pygame.MOUSEBUTTONUP):
            d = dict(ev.dict)
            d["pos"] = self.to_canvas(ev.pos)
            return pygame.event.Event(ev.type, d)
        return ev

    # ── settings ───────────────────────────────────────────────────────
    def _load_settings(self) -> dict:
        s = json.loads(json.dumps(DEFAULT_SETTINGS))
        try:
            loaded = json.loads(SAVE_FILE.read_text())
            if isinstance(loaded, dict):
                s.update(loaded)
        except (OSError, ValueError):
            pass
        if s["difficulty"] not in DIFFICULTIES:
            s["difficulty"] = "Normal"
        return s

    def save_settings(self) -> None:
        try:
            SAVE_FILE.write_text(json.dumps(self.settings, indent=2))
        except OSError:
            pass

    @property
    def game_cfg(self):
        return DIFFICULTIES[self.settings["difficulty"]]

    def cycle_difficulty(self, d: int = 1) -> str:
        i = DIFFICULTY_NAMES.index(self.settings["difficulty"])
        self.settings["difficulty"] = DIFFICULTY_NAMES[(i + d) % len(DIFFICULTY_NAMES)]
        self.save_settings()
        return self.settings["difficulty"]

    def high_score(self, difficulty: str | None = None) -> int:
        return int(self.settings["highscores"].get(difficulty or self.settings["difficulty"], 0))

    def submit_score(self, score: int) -> bool:
        """Record a finished human game. Returns True for a new personal best."""
        d = self.settings["difficulty"]
        self.settings["games_played"] = int(self.settings.get("games_played", 0)) + 1
        best = score > self.high_score(d)
        if best:
            self.settings["highscores"][d] = score
        self.save_settings()
        return best

    # ── models ─────────────────────────────────────────────────────────
    def model_files(self) -> list[Path]:
        return sorted(MODELS_DIR.glob("*.pt"), key=lambda p: (p.name != "best.pt", p.name))

    def load_agent(self, path: Path | None = None):
        from ..ai.agent import DQNAgent
        if path is None:
            files = self.model_files()
            if not files:
                return None
            path = files[0]
        key = str(path)
        if key not in self._agents:
            from ..features import OBS_DIM
            try:
                agent = DQNAgent.load(path)
            except Exception as e:  # missing / corrupt checkpoint
                print(f"Could not load {path}: {e}")
                return None
            if agent.obs_dim != OBS_DIM:
                print(f"Skipping {path}: it expects {agent.obs_dim} inputs, the game provides {OBS_DIM}")
                return None
            self._agents[key] = agent
        return self._agents[key]

    def forget_agent(self, path: Path) -> None:
        self._agents.pop(str(path), None)

    # ── scenes ─────────────────────────────────────────────────────────
    def goto(self, name: str, **kw) -> None:
        from .scenes import SCENES
        if self.scene:
            self.scene.on_exit()
        self.scene = SCENES[name](self, **kw)

    def toggle_mute(self) -> None:
        self.assets.muted = not self.assets.muted
        self.settings["muted"] = self.assets.muted
        self.save_settings()

    def quit(self) -> None:
        self.running = False

    # ── main loop ──────────────────────────────────────────────────────
    def frame(self, events=None) -> None:
        """Process one frame. ``events`` (in canvas coordinates) lets tests inject input."""
        if events is None:
            events = [self._map_event(e) for e in pygame.event.get()]
        for ev in events:
            if ev.type == pygame.QUIT:
                self.quit()
                continue
            if ev.type == pygame.KEYDOWN:
                if ev.key == pygame.K_F11:
                    self.toggle_fullscreen()
                    continue
                if ev.key == pygame.K_m:
                    self.toggle_mute()
                    continue
                if ev.key == pygame.K_F3:
                    self.settings["show_fps"] = not self.settings["show_fps"]
                    continue
            self.scene.handle(ev)
        self.scene.update()
        self.scene.draw(self.canvas)
        small = self.assets.font(14, pixel=False)
        if self.settings["show_fps"]:
            text(self.canvas, f"{self.clock.get_fps():.0f} fps", small,
                 (CANVAS_W - 8, CANVAS_H - 6), MUTED, anchor="bottomright")
        if self.assets.muted:
            text(self.canvas, "muted (M)", small, (8, CANVAS_H - 6), MUTED, anchor="bottomleft")

    def run(self) -> None:
        while self.running:
            self.frame()
            self.present()
            pygame.display.flip()
            self.clock.tick(60)
        self.scene.on_exit()
        self.save_settings()
        pygame.quit()
