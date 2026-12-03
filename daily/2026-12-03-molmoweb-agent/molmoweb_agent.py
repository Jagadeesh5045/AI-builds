"""Single-action visually grounded web agent, in the MolmoWeb 2 style.

Trending context (2 Dec 2026): Ai2 released MolmoWeb 2, an open-weight
family (4B / 9B / 27B, Apache 2.0, fine-tuned from Qwen3.5) of web
browsing agents. The design choices that matter here are:

  * input  = a screenshot of the page plus a natural-language task
  * output = exactly ONE structured action per step (click / type / scroll)
  * the model must *ground* the instruction in pixel coordinates: naming
    the right button is not enough, it has to point at where it is, and
    notice whether it is even inside the current viewport.

Ai2 reported (their evaluations, on live websites) 75.3% task success
for the 27B model on Online-Mind2Web, ahead of Claude Opus 4.6 at 65.8%.
Those are vendor numbers, labelled as such in the README; nothing in
this file depends on them.

This demo rebuilds the *mechanics* with the standard library only:

  * a simulated browser whose pages are lists of elements with real
    bounding boxes, a viewport, and a scroll offset;
  * clicks only land when the clicked point is inside the element's box
    AND the box intersects the viewport (an off-screen click is a miss,
    exactly the failure a text-only agent cannot see coming);
  * a grounded agent that scores elements by instruction overlap and
    viewport status and emits one action at a time;
  * two baselines that isolate what grounding buys: a text-only agent
    (sees labels, no coordinates, no viewport) and a seeded random agent;
  * an evaluation harness over seeded tasks reporting success rates.

No network, no real browser, no model weights: the point is the action
loop and the grounding failure mode, measured honestly.
"""

from __future__ import annotations

import random
import re
from dataclasses import dataclass, field

VIEWPORT_H = 600
SCROLL_STEP = 400


# --------------------------------------------------------------------------
# Page model
# --------------------------------------------------------------------------
@dataclass
class Element:
    eid: str
    label: str
    kind: str  # "button" | "link" | "input"
    x: int
    y: int  # absolute page coordinates
    w: int
    h: int

    @property
    def centre(self) -> tuple[int, int]:
        return (self.x + self.w // 2, self.y + self.h // 2)

    def contains(self, px: int, py: int) -> bool:
        return self.x <= px < self.x + self.w and self.y <= py < self.y + self.h

    def in_viewport(self, scroll_y: int) -> bool:
        return self.y + self.h > scroll_y and self.y < scroll_y + VIEWPORT_H


@dataclass
class Page:
    name: str
    elements: list[Element]
    page_h: int

    def by_id(self, eid: str) -> Element:
        for el in self.elements:
            if el.eid == eid:
                return el
        raise KeyError(eid)


@dataclass
class Task:
    instruction: str
    page: Page
    target_id: str
    fill_id: str | None = None  # input that must be filled before clicking
    fill_text: str = ""


# --------------------------------------------------------------------------
# Simulated browser: one action in, one observation out
# --------------------------------------------------------------------------
@dataclass
class Browser:
    page: Page
    scroll_y: int = 0
    filled: dict[str, str] = field(default_factory=dict)
    clicked: list[str] = field(default_factory=list)
    misses: int = 0
    actions: int = 0

    def observe_grounded(self) -> list[dict]:
        """What a screenshot-grounded agent can see: labels + boxes + viewport."""
        return [
            {
                "eid": el.eid,
                "label": el.label,
                "kind": el.kind,
                "centre": el.centre,
                "in_viewport": el.in_viewport(self.scroll_y),
            }
            for el in self.page.elements
        ]

    def observe_text(self) -> list[dict]:
        """What a text-only agent can see: labels and kinds, nothing spatial."""
        return [
            {"eid": el.eid, "label": el.label, "kind": el.kind}
            for el in sorted(self.page.elements, key=lambda e: e.label)
        ]

    def act(self, action: tuple) -> str:
        """Execute exactly one action; return a short result string."""
        self.actions += 1
        verb = action[0]
        if verb == "scroll":
            self.scroll_y = max(
                0, min(self.scroll_y + action[1], self.page.page_h - VIEWPORT_H)
            )
            return "scrolled"
        if verb == "type":
            _, eid, text = action
            el = self.page.by_id(eid)
            if el.kind != "input" or not el.in_viewport(self.scroll_y):
                self.misses += 1
                return "miss:type-offscreen-or-not-input"
            self.filled[eid] = text
            return "typed"
        if verb == "click":
            _, px, py = action
            # Convert viewport-relative click point to page coordinates.
            page_y = py + self.scroll_y
            for el in self.page.elements:
                if el.contains(px, page_y) and el.in_viewport(self.scroll_y):
                    self.clicked.append(el.eid)
                    return f"clicked:{el.eid}"
            self.misses += 1
            return "miss:no-element-at-point"
        if verb == "click_id":
            # Text-only agents click by identity; the browser still checks
            # the viewport, which is precisely what they cannot see.
            _, eid = action
            el = self.page.by_id(eid)
            if not el.in_viewport(self.scroll_y):
                self.misses += 1
                return "miss:offscreen"
            self.clicked.append(eid)
            return f"clicked:{eid}"
        raise ValueError(f"unknown action {action!r}")


def task_succeeded(browser: Browser, task: Task) -> bool:
    if task.target_id not in browser.clicked:
        return False
    if task.fill_id is not None and browser.filled.get(task.fill_id) != task.fill_text:
        return False
    return True


# --------------------------------------------------------------------------
# Agents: each step returns exactly one action
# --------------------------------------------------------------------------
def _tokens(text: str) -> set[str]:
    stop = {"the", "a", "an", "and", "then", "to", "in", "on", "of", "for"}
    return {t for t in re.findall(r"[a-z0-9]+", text.lower()) if t not in stop}


def _overlap(instruction: str, label: str) -> int:
    return len(_tokens(instruction) & _tokens(label))


class GroundedAgent:
    """Scores visible structure: label overlap + kind + viewport status."""

    name = "grounded"

    def step(self, browser: Browser, task: Task, history: list[str]) -> tuple:
        obs = browser.observe_grounded()
        # Fill first if the task names a value and the input is unfilled.
        if task.fill_id and browser.filled.get(task.fill_id) != task.fill_text:
            target_in = next(o for o in obs if o["eid"] == task.fill_id)
            if not target_in["in_viewport"]:
                return ("scroll", SCROLL_STEP)
            return ("type", task.fill_id, task.fill_text)
        scored = sorted(
            obs,
            key=lambda o: (
                _overlap(task.instruction, o["label"]),
                o["kind"] in ("button", "link"),
            ),
            reverse=True,
        )
        best = scored[0]
        if _overlap(task.instruction, best["label"]) == 0:
            return ("scroll", SCROLL_STEP)
        if not best["in_viewport"]:
            return ("scroll", SCROLL_STEP)
        cx, cy = best["centre"]
        return ("click", cx, cy - browser.scroll_y)  # viewport-relative point


class TextOnlyAgent:
    """Same label matching, but no coordinates and no viewport awareness."""

    name = "text-only"

    def step(self, browser: Browser, task: Task, history: list[str]) -> tuple:
        obs = browser.observe_text()
        if task.fill_id and browser.filled.get(task.fill_id) != task.fill_text:
            return ("type", task.fill_id, task.fill_text)
        scored = sorted(obs, key=lambda o: _overlap(task.instruction, o["label"]), reverse=True)
        best = scored[0]
        if _overlap(task.instruction, best["label"]) == 0:
            return ("scroll", SCROLL_STEP)
        return ("click_id", best["eid"])


class RandomAgent:
    name = "random"

    def __init__(self, seed: int):
        self.rng = random.Random(seed)

    def step(self, browser: Browser, task: Task, history: list[str]) -> tuple:
        obs = browser.observe_grounded()
        el = self.rng.choice(obs)
        if el["kind"] == "input" and task.fill_id == el["eid"]:
            return ("type", el["eid"], task.fill_text)
        cx, cy = el["centre"]
        return ("click", cx, cy - browser.scroll_y)


# --------------------------------------------------------------------------
# Task generation + evaluation
# --------------------------------------------------------------------------
_LABELS = [
    ("checkout", "Checkout button"), ("search", "Search button"),
    ("subscribe", "Subscribe button"), ("download", "Download report button"),
    ("settings", "Account settings link"), ("delete", "Delete item button"),
    ("save", "Save changes button"), ("filter", "Apply filter button"),
]


def make_tasks(seed: int = 7, n: int = 40) -> list[Task]:
    rng = random.Random(seed)
    tasks: list[Task] = []
    for i in range(n):
        target_key, target_label = _LABELS[i % len(_LABELS)]
        elements: list[Element] = []
        y = 40
        order = list(_LABELS)
        rng.shuffle(order)
        for key, label in order:
            kind = "link" if "link" in label else "button"
            elements.append(Element(key, label, kind, 60, y, 260, 44))
            y += rng.choice([70, 130, 260])  # some targets fall below the fold
        fill_id = None
        fill_text = ""
        if i % 4 == 3:  # every fourth task needs a form fill first
            elements.insert(0, Element("email", "Email input", "input", 60, 20, 260, 40))
            fill_id, fill_text = "email", "user@example.com"
        page = Page(f"page-{i}", elements, page_h=max(y + 200, VIEWPORT_H + 400))
        verb = target_label.replace(" button", "").replace(" link", "")
        tasks.append(Task(f"Click the {verb} control", page, target_key, fill_id, fill_text))
    return tasks


def run_episode(agent, task: Task, max_steps: int = 10) -> dict:
    browser = Browser(task.page)
    history: list[str] = []
    for _ in range(max_steps):
        if task_succeeded(browser, task):
            break
        history.append(browser.act(agent.step(browser, task, history)))
    return {
        "success": task_succeeded(browser, task),
        "actions": browser.actions,
        "misses": browser.misses,
    }


def evaluate(seed: int = 7, n: int = 40) -> dict[str, dict]:
    tasks = make_tasks(seed, n)
    agents = [GroundedAgent(), TextOnlyAgent(), RandomAgent(seed + 1)]
    out: dict[str, dict] = {}
    for agent in agents:
        results = [run_episode(agent, t) for t in tasks]
        wins = sum(r["success"] for r in results)
        out[agent.name] = {
            "success_rate": wins / len(results),
            "wins": wins,
            "n": len(results),
            "avg_actions": sum(r["actions"] for r in results) / len(results),
            "total_misses": sum(r["misses"] for r in results),
        }
    return out


def main() -> None:
    scores = evaluate()
    print("MolmoWeb-style single-action web agent: 40 seeded tasks, 10-step budget")
    for name, s in scores.items():
        print(
            f"  {name:9s} success {s['wins']:2d}/{s['n']} = {s['success_rate']:.0%}  "
            f"avg actions {s['avg_actions']:.2f}  misses {s['total_misses']}"
        )
    print("The grounded agent's edge is not label matching (all agents share it):")
    print("it is knowing whether the target is in the viewport, and scrolling")
    print("instead of clicking at a point that is not on screen.")


if __name__ == "__main__":
    main()
