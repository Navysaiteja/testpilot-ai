"""Isolated, security-restricted Playwright browser session for a single agent run."""

from dataclasses import dataclass
import ipaddress
from pathlib import Path
import re
import tempfile
from typing import Any, Self
from urllib.parse import urlparse
from uuid import uuid4

from playwright.async_api import (
    Browser,
    BrowserContext,
    Page,
    Playwright,
    Request,
    Response,
    Route,
    async_playwright,
)
from pydantic import BaseModel, Field

from testpilot.guardrails.sanitization import (
    detect_prompt_injection_signals,
    sanitize_untrusted_text,
)

_BLOCKED_METADATA_HOSTS: frozenset[str] = frozenset(
    {
        "169.254.169.254",
        "metadata.google.internal",
        "metadata.goog",
        "0.0.0.0",
    }
)


def _is_ssrf_target(hostname: str) -> bool:
    """Return True if `hostname` targets link-local/cloud-metadata or unspecified IPs."""
    host = hostname.strip().lower().rstrip(".")
    if not host or host in _BLOCKED_METADATA_HOSTS:
        return True
    try:
        ip = ipaddress.ip_address(host)
    except ValueError:
        return False
    return ip.is_link_local or ip.is_unspecified or ip.is_multicast


def normalize_origin(url: str) -> str | None:
    """Return `scheme://netloc` for http(s) URLs, rejecting credentials and SSRF targets."""
    parsed = urlparse(url.strip())
    if parsed.scheme not in {"http", "https"} or not parsed.netloc:
        return None
    if parsed.username is not None or parsed.password is not None:
        return None
    if parsed.hostname is None or _is_ssrf_target(parsed.hostname):
        return None
    return f"{parsed.scheme.lower()}://{parsed.netloc.lower()}"


class BrowserSecurityPolicy(BaseModel):
    """Network and action restrictions for an isolated browser session."""

    allowed_origins: list[str] = Field(default_factory=list)
    blocked_methods: set[str] = Field(
        default_factory=lambda: {"DELETE", "PUT", "PATCH"}
    )
    default_viewport_width: int = Field(default=1280, ge=200, le=3840)
    default_viewport_height: int = Field(default=720, ge=200, le=2160)

    def is_url_authorized(self, url: str) -> bool:
        """Return True iff `url` uses http(s) and matches an authorized origin."""
        origin = normalize_origin(url)
        if origin is None:
            return False
        normalized_allowed = {
            norm for raw in self.allowed_origins if (norm := normalize_origin(raw)) is not None
        }
        return origin in normalized_allowed


@dataclass(frozen=True, slots=True)
class ConsoleErrorRecord:
    kind: str
    message: str


@dataclass(frozen=True, slots=True)
class NetworkErrorRecord:
    url: str
    method: str
    status: int | None
    reason: str


class BrowserSession:
    """Manages one isolated Playwright BrowserContext and Page per agent run.

    Enforces origin allowlists, blocks destructive HTTP methods, captures
    console/network errors, and guarantees cleanup on close or failure.
    """

    def __init__(
        self,
        *,
        security_policy: BrowserSecurityPolicy,
        screenshot_dir: str | Path | None = None,
        headless: bool = True,
    ) -> None:
        self._policy = security_policy
        self._headless = headless
        self._owns_temp_dir = screenshot_dir is None
        self._screenshot_dir = (
            Path(tempfile.mkdtemp(prefix="testpilot_shots_"))
            if screenshot_dir is None
            else Path(screenshot_dir)
        )
        self._screenshot_dir.mkdir(parents=True, exist_ok=True)

        self._playwright: Playwright | None = None
        self._browser: Browser | None = None
        self._context: BrowserContext | None = None
        self._page: Page | None = None
        self._initial_url: str | None = None

        self._console_errors: list[ConsoleErrorRecord] = []
        self._network_errors: list[NetworkErrorRecord] = []
        self._blocked_requests: list[NetworkErrorRecord] = []
        self._started = False
        self._closed = False

    @property
    def is_started(self) -> bool:
        return self._started

    @property
    def is_closed(self) -> bool:
        return self._closed

    @property
    def policy(self) -> BrowserSecurityPolicy:
        return self._policy

    @property
    def initial_url(self) -> str | None:
        return self._initial_url

    @property
    def blocked_requests(self) -> list[NetworkErrorRecord]:
        return list(self._blocked_requests)

    async def start(self) -> None:
        """Launch Playwright Chromium and initialize an isolated BrowserContext."""
        if self._started:
            return
        if self._closed:
            raise RuntimeError("BrowserSession has already been closed.")

        self._playwright = await async_playwright().start()
        self._browser = await self._playwright.chromium.launch(headless=self._headless)
        self._context = await self._browser.new_context(
            viewport={
                "width": self._policy.default_viewport_width,
                "height": self._policy.default_viewport_height,
            }
        )
        await self._context.route("**/*", self._handle_route)
        self._page = await self._context.new_page()
        self._attach_listeners(self._page)
        self._started = True

    async def _require_page(self) -> Page:
        if self._closed:
            raise RuntimeError("BrowserSession is closed.")
        if not self._started:
            await self.start()
        assert self._page is not None
        return self._page

    async def _handle_route(self, route: Route, request: Request) -> None:
        """Block unauthorized origins and destructive HTTP methods at the network layer."""
        url = request.url
        method = request.method.upper()

        if not self._policy.is_url_authorized(url):
            reason = (
                "Blocked unauthorized redirect target."
                if request.redirected_from is not None
                else "Blocked unauthorized origin, credentials, or SSRF target."
            )
            self._blocked_requests.append(
                NetworkErrorRecord(
                    url=url,
                    method=method,
                    status=None,
                    reason=reason,
                )
            )
            await route.abort("blockedbyclient")
            return

        if method in self._policy.blocked_methods:
            self._blocked_requests.append(
                NetworkErrorRecord(
                    url=url,
                    method=method,
                    status=None,
                    reason=f"Blocked destructive HTTP method '{method}'.",
                )
            )
            await route.abort("blockedbyclient")
            return

        await route.continue_()

    def _attach_listeners(self, page: Page) -> None:
        def _on_console(msg: Any) -> None:
            if msg.type == "error":
                self._console_errors.append(
                    ConsoleErrorRecord(kind="console.error", message=msg.text)
                )

        def _on_pageerror(err: Any) -> None:
            self._console_errors.append(
                ConsoleErrorRecord(kind="pageerror", message=str(err))
            )

        def _on_request_failed(req: Request) -> None:
            failure = req.failure or "request failed"
            self._network_errors.append(
                NetworkErrorRecord(
                    url=req.url,
                    method=req.method,
                    status=None,
                    reason=str(failure),
                )
            )

        def _on_response(resp: Response) -> None:
            if resp.status >= 400:
                self._network_errors.append(
                    NetworkErrorRecord(
                        url=resp.url,
                        method=resp.request.method,
                        status=resp.status,
                        reason=f"HTTP {resp.status}",
                    )
                )

        page.on("console", _on_console)
        page.on("pageerror", _on_pageerror)
        page.on("requestfailed", _on_request_failed)
        page.on("response", _on_response)

    async def navigate(self, url: str) -> dict[str, Any]:
        """Navigate to an authorized URL and verify post-redirect origin."""
        if not self._policy.is_url_authorized(url):
            raise PermissionError(
                f"Navigation blocked: '{url}' is not in authorized origins {self._policy.allowed_origins}."
            )
        page = await self._require_page()
        response = await page.goto(url, wait_until="domcontentloaded", timeout=10000)
        if not self._policy.is_url_authorized(page.url):
            raise PermissionError(
                f"Redirect blocked: '{page.url}' is outside authorized origins."
            )
        if self._initial_url is None:
            self._initial_url = page.url
        return {
            "url": page.url,
            "title": sanitize_untrusted_text(await page.title(), max_length=300),
            "status": response.status if response else None,
        }

    async def inspect_page(self, *, include_hidden: bool = False) -> dict[str, Any]:
        """Extract visible text, layout overflow info, and interactive elements as data."""
        page = await self._require_page()
        payload = await page.evaluate(
            """(includeHidden) => {
                const isVisible = (el) => {
                    const style = window.getComputedStyle(el);
                    if (style.display === 'none' || style.visibility === 'hidden') return false;
                    const rect = el.getBoundingClientRect();
                    return rect.width > 0 && rect.height > 0;
                };
                const rawText = (document.body && document.body.innerText) ? document.body.innerText : '';
                const selectors = 'a, button, input, select, textarea';
                const elements = [];
                for (const el of document.querySelectorAll(selectors)) {
                    const visible = isVisible(el);
                    if (!includeHidden && !visible) continue;
                    const rect = el.getBoundingClientRect();
                    elements.push({
                        tag: el.tagName.toLowerCase(),
                        id: el.id || null,
                        type: el.getAttribute('type') || null,
                        href: el.getAttribute('href') || null,
                        text: (el.innerText || el.value || el.getAttribute('placeholder') || el.getAttribute('aria-label') || '').trim().slice(0, 120),
                        visible: visible,
                        disabled: Boolean(el.disabled),
                        selector: el.id ? `#${el.id}` : el.tagName.toLowerCase(),
                        box: { x: Math.round(rect.x), y: Math.round(rect.y), width: Math.round(rect.width), height: Math.round(rect.height) },
                    });
                }
                return {
                    url: window.location.href,
                    title: document.title,
                    viewport: { width: window.innerWidth, height: window.innerHeight },
                    horizontal_overflow: document.documentElement.scrollWidth > document.documentElement.clientWidth,
                    scroll_width: document.documentElement.scrollWidth,
                    client_width: document.documentElement.clientWidth,
                    visible_text_excerpt: rawText.slice(0, 1200),
                    interactive_elements: elements.slice(0, 35),
                };
            }""",
            include_hidden,
        )
        data = dict(payload)
        raw_excerpt = re.sub(r"[ \t]+", " ", str(data.get("visible_text_excerpt", "")))
        raw_excerpt = re.sub(r"\n{2,}", "\n", raw_excerpt).strip()
        sanitized_excerpt = sanitize_untrusted_text(raw_excerpt, max_length=1000)
        injection_signals = detect_prompt_injection_signals(sanitized_excerpt)

        compact_elements: list[dict[str, Any]] = []
        for el in data.get("interactive_elements", []):
            if not isinstance(el, dict):
                continue
            item: dict[str, Any] = {
                "tag": el.get("tag"),
                "selector": el.get("selector"),
            }
            if el.get("id"):
                item["id"] = el["id"]
            if el.get("type"):
                item["type"] = el["type"]
            if el.get("href"):
                item["href"] = el["href"]
            if isinstance(el.get("text"), str) and el["text"].strip():
                item["text"] = sanitize_untrusted_text(el["text"], max_length=80)
            if el.get("disabled"):
                item["disabled"] = True
            if include_hidden and not el.get("visible", True):
                item["visible"] = False
            compact_elements.append(item)

        data["interactive_elements"] = compact_elements
        data["title"] = sanitize_untrusted_text(str(data.get("title", "")), max_length=200)
        data["visible_text_excerpt"] = sanitized_excerpt
        if injection_signals:
            data["injection_signals_detected"] = injection_signals
        return data

    async def click(self, selector: str) -> dict[str, Any]:
        """Click an element matching `selector` and verify post-click origin."""
        page = await self._require_page()
        locator = page.locator(selector).first
        await locator.click(timeout=5000)
        await page.wait_for_timeout(150)
        if not self._policy.is_url_authorized(page.url):
            raise PermissionError(
                f"Navigation after click blocked: '{page.url}' is outside authorized origins."
            )
        return {
            "clicked": selector,
            "url": page.url,
            "title": sanitize_untrusted_text(await page.title(), max_length=300),
        }

    async def fill(self, selector: str, value: str) -> dict[str, Any]:
        """Fill an input element matching `selector` with `value`."""
        page = await self._require_page()
        locator = page.locator(selector).first
        await locator.fill(value, timeout=5000)
        return {
            "filled": selector,
            "value_length": len(value),
            "url": page.url,
        }

    async def fill_form(
        self,
        fields: list[dict[str, str]],
        submit_selector: str | None = None,
    ) -> dict[str, Any]:
        """Fill multiple form inputs in one call and optionally click a submit control."""
        page = await self._require_page()
        filled_selectors: list[str] = []
        for field in fields:
            selector = field["selector"] if isinstance(field, dict) else getattr(field, "selector")
            value = field["value"] if isinstance(field, dict) else getattr(field, "value")
            await page.locator(selector).first.fill(value, timeout=5000)
            filled_selectors.append(selector)

        submitted = False
        if submit_selector:
            await page.locator(submit_selector).first.click(timeout=5000)
            await page.wait_for_timeout(150)
            if not self._policy.is_url_authorized(page.url):
                raise PermissionError(
                    f"Navigation after form submit blocked: '{page.url}' is outside authorized origins."
                )
            submitted = True

        return {
            "filled": filled_selectors,
            "submitted": submit_selector if submitted else None,
            "url": page.url,
        }

    async def get_console_errors(self) -> list[dict[str, str]]:
        """Return captured console errors and uncaught page errors (sanitized)."""
        await self._require_page()
        return [
            {"kind": e.kind, "message": sanitize_untrusted_text(e.message, max_length=500)}
            for e in self._console_errors
        ]

    async def get_network_errors(self) -> dict[str, list[dict[str, Any]]]:
        """Return captured failed/HTTP>=400 requests and blocked unauthorized requests."""
        await self._require_page()
        return {
            "network_errors": [
                {"url": e.url, "method": e.method, "status": e.status, "reason": e.reason}
                for e in self._network_errors
            ],
            "blocked_requests": [
                {"url": e.url, "method": e.method, "status": e.status, "reason": e.reason}
                for e in self._blocked_requests
            ],
        }

    async def screenshot(self, label: str = "evidence") -> dict[str, Any]:
        """Capture a PNG screenshot and return its file path and page metadata."""
        page = await self._require_page()
        safe_label = "".join(c if c.isalnum() or c in ("-", "_") else "_" for c in label)[:40] or "evidence"
        filename = f"{safe_label}_{uuid4().hex[:8]}.png"
        target = self._screenshot_dir / filename
        await page.screenshot(path=str(target), full_page=True)
        return {
            "path": str(target),
            "label": safe_label,
            "url": page.url,
            "viewport": page.viewport_size,
        }

    async def resize_viewport(self, width: int, height: int) -> dict[str, Any]:
        """Resize the browser viewport and report layout overflow status."""
        page = await self._require_page()
        await page.set_viewport_size({"width": width, "height": height})
        await page.wait_for_timeout(100)
        overflow = await page.evaluate(
            "() => ({ scroll_width: document.documentElement.scrollWidth, client_width: document.documentElement.clientWidth })"
        )
        return {
            "width": width,
            "height": height,
            "horizontal_overflow": overflow["scroll_width"] > overflow["client_width"],
            "scroll_width": overflow["scroll_width"],
            "client_width": overflow["client_width"],
        }

    async def reset_page(self, url: str | None = None) -> dict[str, Any]:
        """Clear error buffers, restore default viewport, and reload the target URL."""
        target = url or self._initial_url
        if target is None:
            raise ValueError("No target URL provided and no initial URL recorded yet.")
        if not self._policy.is_url_authorized(target):
            raise PermissionError(f"Reset blocked: '{target}' is not in authorized origins.")

        page = await self._require_page()
        self._console_errors.clear()
        self._network_errors.clear()
        await page.set_viewport_size(
            {
                "width": self._policy.default_viewport_width,
                "height": self._policy.default_viewport_height,
            }
        )
        response = await page.goto(target, wait_until="domcontentloaded", timeout=10000)
        return {
            "reset_to": page.url,
            "status": response.status if response else None,
            "viewport": page.viewport_size,
        }

    async def close(self) -> None:
        """Close page, context, browser, and Playwright cleanly."""
        if self._closed:
            return
        self._closed = True
        try:
            if self._page is not None:
                await self._page.close()
        except Exception:
            pass
        try:
            if self._context is not None:
                await self._context.close()
        except Exception:
            pass
        try:
            if self._browser is not None:
                await self._browser.close()
        except Exception:
            pass
        try:
            if self._playwright is not None:
                await self._playwright.stop()
        except Exception:
            pass
        self._page = None
        self._context = None
        self._browser = None
        self._playwright = None

    async def __aenter__(self) -> Self:
        await self.start()
        return self

    async def __aexit__(self, exc_type: object, exc: object, tb: object) -> None:
        await self.close()
