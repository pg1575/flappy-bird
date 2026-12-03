"""Chunky bitmap digits for scores.

The 04B_19 font's digits have hairline counters, so an outlined "0" turns
into a solid block. These 5x7 bitmap glyphs stay readable at every size and
match the pixel-art look of the original game's score numbers.
"""
from __future__ import annotations

from functools import lru_cache

import pygame

GLYPHS = {
    "0": [".###.", "#...#", "#...#", "#...#", "#...#", "#...#", ".###."],
    "1": ["..#..", ".##..", "..#..", "..#..", "..#..", "..#..", ".###."],
    "2": [".###.", "#...#", "....#", "...#.", "..#..", ".#...", "#####"],
    "3": ["####.", "....#", "....#", ".###.", "....#", "....#", "####."],
    "4": ["...#.", "..##.", ".#.#.", "#..#.", "#####", "...#.", "...#."],
    "5": ["#####", "#....", "####.", "....#", "....#", "#...#", ".###."],
    "6": ["..##.", ".#...", "#....", "####.", "#...#", "#...#", ".###."],
    "7": ["#####", "....#", "...#.", "..#..", ".#...", ".#...", ".#..."],
    "8": [".###.", "#...#", "#...#", ".###.", "#...#", "#...#", ".###."],
    "9": [".###.", "#...#", "#...#", ".####", "....#", "...#.", ".##.."],
    "+": [".....", "..#..", "..#..", "#####", "..#..", "..#..", "....."],
    "-": [".....", ".....", ".....", "#####", ".....", ".....", "....."],
    ".": [".....", ".....", ".....", ".....", ".....", ".##..", ".##.."],
}
GW, GH = 5, 7


@lru_cache(maxsize=256)
def render_number(value: str, cell: int, color=(255, 255, 255), outline_color=(31, 35, 48),
                  outline: int | None = None, shade: bool = True) -> pygame.Surface:
    """Render ``value`` (digits and + - .) into a new transparent surface."""
    value = "".join(ch for ch in str(value) if ch in GLYPHS) or "0"
    o = max(2, cell // 3) if outline is None else outline
    gap = cell                       # one empty column between glyphs
    w = len(value) * GW * cell + (len(value) - 1) * gap + 2 * o
    h = GH * cell + 2 * o + (cell // 3 if shade else 0)
    surf = pygame.Surface((w, h), pygame.SRCALPHA)
    cells = []
    for i, ch in enumerate(value):
        ox = o + i * (GW * cell + gap)
        for r, row in enumerate(GLYPHS[ch]):
            for c, px in enumerate(row):
                if px == "#":
                    cells.append(pygame.Rect(ox + c * cell, o + r * cell, cell, cell))
    if shade:   # a soft drop shadow under the outline, like the original sprites
        for rc in cells:
            pygame.draw.rect(surf, (0, 0, 0, 70), rc.inflate(2 * o, 2 * o).move(0, cell // 3))
    for rc in cells:
        pygame.draw.rect(surf, outline_color, rc.inflate(2 * o, 2 * o))
    for rc in cells:
        pygame.draw.rect(surf, color, rc)
    return surf


def draw_number(surf: pygame.Surface, value, pos, cell: int = 8, anchor: str = "center",
                color=(255, 255, 255), outline_color=(31, 35, 48)) -> pygame.Rect:
    img = render_number(str(value), cell, tuple(color), tuple(outline_color))
    rect = img.get_rect(**{anchor: pos})
    surf.blit(img, rect)
    return rect
