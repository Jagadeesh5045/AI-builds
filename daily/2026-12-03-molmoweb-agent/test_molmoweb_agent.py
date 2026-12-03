"""Tests for the MolmoWeb-style single-action grounded web agent."""

import unittest

from molmoweb_agent import (
    Browser,
    Element,
    GroundedAgent,
    Page,
    RandomAgent,
    Task,
    TextOnlyAgent,
    evaluate,
    make_tasks,
    run_episode,
    task_succeeded,
)


def simple_page(target_y=40):
    return Page(
        "p",
        [
            Element("search", "Search button", "button", 60, 40, 260, 44),
            Element("checkout", "Checkout button", "button", 60, target_y, 260, 44),
        ],
        page_h=1600,
    )


class TestBrowserMechanics(unittest.TestCase):
    def test_click_inside_box_and_viewport_lands(self):
        b = Browser(simple_page())
        self.assertEqual(b.act(("click", 100, 60)), "clicked:search")

    def test_click_outside_any_box_misses(self):
        b = Browser(simple_page())
        self.assertTrue(b.act(("click", 590, 590)).startswith("miss"))
        self.assertEqual(b.misses, 1)

    def test_offscreen_click_id_misses(self):
        b = Browser(simple_page(target_y=1200))
        self.assertEqual(b.act(("click_id", "checkout")), "miss:offscreen")

    def test_scroll_brings_element_into_viewport(self):
        page = simple_page(target_y=1200)
        b = Browser(page)
        self.assertFalse(page.by_id("checkout").in_viewport(b.scroll_y))
        b.act(("scroll", 400))
        b.act(("scroll", 400))
        self.assertTrue(page.by_id("checkout").in_viewport(b.scroll_y))

    def test_type_requires_input_in_viewport(self):
        page = Page("p", [Element("email", "Email input", "input", 60, 1200, 260, 40)], 1600)
        b = Browser(page)
        self.assertTrue(b.act(("type", "email", "a@b.c")).startswith("miss"))
        b.act(("scroll", 800))
        self.assertEqual(b.act(("type", "email", "a@b.c")), "typed")

    def test_success_needs_fill_when_required(self):
        page = Page(
            "p",
            [
                Element("email", "Email input", "input", 60, 20, 260, 40),
                Element("save", "Save changes button", "button", 60, 100, 260, 44),
            ],
            900,
        )
        task = Task("Click the Save changes control", page, "save", "email", "u@e.c")
        b = Browser(page)
        b.act(("click", 100, 120))
        self.assertFalse(task_succeeded(b, task))
        b.act(("type", "email", "u@e.c"))
        self.assertTrue(task_succeeded(b, task))


class TestAgents(unittest.TestCase):
    def test_grounded_agent_scrolls_instead_of_clicking_offscreen(self):
        task = Task("Click the Checkout control", simple_page(target_y=1200), "checkout")
        action = GroundedAgent().step(Browser(task.page), task, [])
        self.assertEqual(action[0], "scroll")

    def test_grounded_agent_clicks_visible_target_by_point(self):
        task = Task("Click the Search control", simple_page(), "search")
        action = GroundedAgent().step(Browser(task.page), task, [])
        self.assertEqual(action[0], "click")

    def test_grounded_solves_below_fold_task(self):
        task = Task("Click the Checkout control", simple_page(target_y=1200), "checkout")
        self.assertTrue(run_episode(GroundedAgent(), task)["success"])

    def test_text_only_fails_below_fold_task(self):
        task = Task("Click the Checkout control", simple_page(target_y=1200), "checkout")
        result = run_episode(TextOnlyAgent(), task)
        self.assertFalse(result["success"])
        self.assertGreater(result["misses"], 0)

    def test_text_only_solves_visible_task(self):
        task = Task("Click the Search control", simple_page(), "search")
        self.assertTrue(run_episode(TextOnlyAgent(), task)["success"])

    def test_one_action_per_episode_step(self):
        task = make_tasks(n=1)[0]
        result = run_episode(GroundedAgent(), task, max_steps=3)
        self.assertLessEqual(result["actions"], 3)


class TestEvaluation(unittest.TestCase):
    def test_evaluate_grounded_beats_both_baselines(self):
        scores = evaluate()
        self.assertEqual(scores["grounded"]["success_rate"], 1.0)
        self.assertLess(scores["text-only"]["success_rate"], scores["grounded"]["success_rate"])
        self.assertLess(scores["random"]["success_rate"], scores["grounded"]["success_rate"])
        self.assertEqual(scores["grounded"]["total_misses"], 0)

    def test_tasks_are_deterministic(self):
        a = [(t.target_id, t.page.elements[0].y) for t in make_tasks()]
        b = [(t.target_id, t.page.elements[0].y) for t in make_tasks()]
        self.assertEqual(a, b)

    def test_random_agent_is_seeded(self):
        task = make_tasks(n=1)[0]
        r1 = run_episode(RandomAgent(3), task)
        r2 = run_episode(RandomAgent(3), task)
        self.assertEqual(r1, r2)


if __name__ == "__main__":
    unittest.main()
