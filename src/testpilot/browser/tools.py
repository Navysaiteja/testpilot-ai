"""Playwright browser tools registered into TestPilot AI's ToolRegistry."""

from pydantic import BaseModel, Field

from testpilot.browser.session import BrowserSession
from testpilot.tools.definition import (
    ToolDefinition,
    ToolInputSchema,
    ToolSideEffect,
)
from testpilot.tools.registry import ToolRegistry


class NavigateInput(ToolInputSchema):
    url: str = Field(..., min_length=1, description="Authorized HTTP(S) URL to open.")


class InspectPageInput(ToolInputSchema):
    include_hidden: bool = Field(
        default=False,
        description="Include hidden interactive elements in the inspection output.",
    )


class SelectorInput(ToolInputSchema):
    selector: str = Field(..., min_length=1, description="CSS selector for target element.")


class FillInput(ToolInputSchema):
    selector: str = Field(..., min_length=1, description="CSS selector for input field.")
    value: str = Field(..., description="Text value to enter into the input field.")


class FormFieldInput(BaseModel):
    """Single field entry for batch form filling."""

    selector: str = Field(..., min_length=1, description="CSS selector for input field.")
    value: str = Field(..., description="Text value to enter into the input field.")


class FillFormInput(ToolInputSchema):
    fields: list[FormFieldInput] = Field(
        ...,
        min_length=1,
        max_length=20,
        description="Ordered list of {selector, value} pairs to fill in one batch.",
    )
    submit_selector: str | None = Field(
        default=None,
        description="Optional CSS selector of a submit button to click after filling all fields.",
    )


class EmptyBrowserInput(ToolInputSchema):
    """Schema for parameterless browser inspection tools."""


class ScreenshotInput(ToolInputSchema):
    label: str = Field(
        default="evidence",
        min_length=1,
        description="Short descriptive label for the screenshot file.",
    )


class ResizeViewportInput(ToolInputSchema):
    width: int = Field(..., ge=200, le=3840, description="Viewport width in pixels.")
    height: int = Field(..., ge=200, le=2160, description="Viewport height in pixels.")


class ResetPageInput(ToolInputSchema):
    url: str | None = Field(
        default=None,
        description="Optional authorized URL to reset to; defaults to initial URL.",
    )


def register_browser_tools(
    registry: ToolRegistry,
    session: BrowserSession,
    *,
    timeout_seconds: float = 15.0,
) -> ToolRegistry:
    """Register all 9 Playwright browser QA tools bound to `session`."""
    tools = [
        ToolDefinition(
            name="navigate",
            description="Open an authorized website URL in the browser.",
            input_schema=NavigateInput,
            func=session.navigate,
            timeout_seconds=timeout_seconds,
            side_effect=ToolSideEffect.READ_ONLY,
        ),
        ToolDefinition(
            name="inspect_page",
            description=(
                "Extract visible page text, viewport/overflow metrics, and interactive elements."
            ),
            input_schema=InspectPageInput,
            func=session.inspect_page,
            timeout_seconds=timeout_seconds,
            side_effect=ToolSideEffect.READ_ONLY,
        ),
        ToolDefinition(
            name="click",
            description="Click a button, link, or interactive element matching a CSS selector.",
            input_schema=SelectorInput,
            func=session.click,
            timeout_seconds=timeout_seconds,
            side_effect=ToolSideEffect.STATE_CHANGING,
        ),
        ToolDefinition(
            name="fill",
            description="Enter text into an input field matching a CSS selector.",
            input_schema=FillInput,
            func=session.fill,
            timeout_seconds=timeout_seconds,
            side_effect=ToolSideEffect.STATE_CHANGING,
        ),
        ToolDefinition(
            name="fill_form",
            description=(
                "Batch-fill multiple form fields in a single step and optionally click a submit button."
            ),
            input_schema=FillFormInput,
            func=session.fill_form,
            timeout_seconds=timeout_seconds,
            side_effect=ToolSideEffect.STATE_CHANGING,
        ),
        ToolDefinition(
            name="get_console_errors",
            description="Retrieve JavaScript console errors and uncaught page exceptions.",
            input_schema=EmptyBrowserInput,
            func=session.get_console_errors,
            timeout_seconds=timeout_seconds,
            side_effect=ToolSideEffect.READ_ONLY,
        ),
        ToolDefinition(
            name="get_network_errors",
            description="Retrieve failed network requests, HTTP >= 400 responses, and blocked requests.",
            input_schema=EmptyBrowserInput,
            func=session.get_network_errors,
            timeout_seconds=timeout_seconds,
            side_effect=ToolSideEffect.READ_ONLY,
        ),
        ToolDefinition(
            name="screenshot",
            description="Capture a full-page PNG screenshot as visual evidence of a bug or state.",
            input_schema=ScreenshotInput,
            func=session.screenshot,
            timeout_seconds=timeout_seconds,
            side_effect=ToolSideEffect.READ_ONLY,
        ),
        ToolDefinition(
            name="resize_viewport",
            description="Resize the browser viewport to test desktop or mobile responsiveness.",
            input_schema=ResizeViewportInput,
            func=session.resize_viewport,
            timeout_seconds=timeout_seconds,
            side_effect=ToolSideEffect.READ_ONLY,
        ),
        ToolDefinition(
            name="reset_page",
            description="Clear error logs, restore desktop viewport, and reload the page to reproduce failures.",
            input_schema=ResetPageInput,
            func=session.reset_page,
            timeout_seconds=timeout_seconds,
            side_effect=ToolSideEffect.READ_ONLY,
        ),
    ]
    for tool in tools:
        registry.register(tool)
    return registry
