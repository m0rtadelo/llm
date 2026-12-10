"""Tests for the fallback monitor page."""

import asyncio
import unittest

import llm


class MonitorPageTests(unittest.TestCase):
    def test_fallback_page_emits_a_valid_watcher_script(self):
        target = {
            "engine": None,
            "model": None,
            "ready": False,
            "generation": 0,
        }

        async def render():
            server = llm.Server({}, [])
            return server._monitor_page(target, "none")

        response = asyncio.run(render())
        page = response.text

        self.assertEqual(page.count("<script>"), 1)
        self.assertEqual(page.count("</script>"), 1)
        self.assertIn("fetch('/_monitor/info'", page)
        self.assertIn("setInterval(check,3000)", page)


if __name__ == "__main__":
    unittest.main()
