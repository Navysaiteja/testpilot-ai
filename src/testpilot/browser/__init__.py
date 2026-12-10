"""Browser tools: Playwright-backed browser session, QA prompt, and tool registration."""

from testpilot.browser.prompts import build_qa_system_prompt
from testpilot.browser.session import (
    BrowserSecurityPolicy,
    BrowserSession,
    ConsoleErrorRecord,
    NetworkErrorRecord,
    normalize_origin,
)
from testpilot.browser.tools import register_browser_tools

__all__ = [
    "BrowserSecurityPolicy",
    "BrowserSession",
    "ConsoleErrorRecord",
    "NetworkErrorRecord",
    "build_qa_system_prompt",
    "normalize_origin",
    "register_browser_tools",
]
