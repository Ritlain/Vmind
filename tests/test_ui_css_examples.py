"""
Unit tests for v-Mind UI CSS modernization.
Feature: ui-modernization
Tests: Token presence, font imports, selector existence, reduced-motion block.
"""
import re
import os
import pytest


def extract_css(filepath="web/app.py") -> str:
    with open(filepath, encoding="utf-8") as f:
        content = f.read()
    match = re.search(r'st\.markdown\("""<style>(.*?)</style>"""', content, re.DOTALL)
    return match.group(1) if match else ""


@pytest.fixture(scope="module")
def css():
    return extract_css()


REQUIRED_TOKENS = [
    "--bg-void", "--bg-surface", "--bg-card", "--bg-card-hover", "--bg-elevated",
    "--border-soft", "--border-active", "--border-dim",
    "--accent-1", "--accent-2", "--accent-3", "--accent-green",
    "--text-bright", "--text-primary", "--text-secondary", "--text-muted",
    "--glow-blue", "--glow-purple",
    "--radius-sm", "--radius-md", "--radius-lg",
    "--shadow-sm", "--shadow-md", "--shadow-lg",
    "--transition-fast", "--transition-base", "--transition-slow",
]

REQUIRED_SELECTORS = [
    "stChatMessage",
    "stChatInput",
    "stTextInput",
    "stFileUploader",
    "stSidebar",
    "stExpander",
    "stTabs",
    "stRadio",
    "stSelectbox",
    "stSpinner",
    "stProgress",
    "stDownloadButton",
    "stAlert",
    "stBottomBlockContainer",
]


def test_css_block_exists():
    css_content = extract_css()
    assert len(css_content) > 100, "CSS bloğu bulunamadı veya çok kısa"


def test_google_fonts_import(css):
    assert "fonts.googleapis.com" in css, "Google Fonts import eksik"
    assert "Syne" in css, "Syne font eksik"
    assert "DM+Sans" in css or "DM Sans" in css, "DM Sans font eksik"
    assert "JetBrains+Mono" in css or "JetBrains Mono" in css, "JetBrains Mono font eksik"


@pytest.mark.parametrize("token", REQUIRED_TOKENS)
def test_design_token_present(css, token):
    assert token in css, f"Design token eksik: {token}"


@pytest.mark.parametrize("selector", REQUIRED_SELECTORS)
def test_selector_present(css, selector):
    assert selector in css, f"Selector eksik: {selector}"


def test_reduced_motion_block(css):
    assert "prefers-reduced-motion" in css, "@media prefers-reduced-motion bloğu eksik"


def test_focus_visible_style(css):
    assert "focus-visible" in css, "*:focus-visible stili eksik"


def test_font_fallbacks(css):
    assert "system-ui" in css, "system-ui font fallback eksik"
    assert "Courier New" in css, "Courier New monospace fallback eksik"


def test_v_title_class(css):
    assert ".v-title" in css, ".v-title CSS sınıfı eksik"


def test_v_subtitle_class(css):
    assert ".v-subtitle" in css, ".v-subtitle CSS sınıfı eksik"


def test_badge_class(css):
    assert ".badge" in css, ".badge CSS sınıfı eksik"
    assert "inline-flex" in css, "Badge display:inline-flex eksik"


def test_disabled_button_style(css):
    assert "not-allowed" in css, "Disabled buton cursor:not-allowed stili eksik"
    assert ":disabled" in css or "[disabled]" in css, "Disabled buton stili eksik"


def test_progress_bar_animation(css):
    assert "progressShimmer" in css, "Progress bar shimmer animasyonu eksik"


def test_scrollbar_width(css):
    assert "scrollbar" in css.lower(), "Scrollbar stili eksik"
    assert "4px" in css, "Scrollbar 4px genişlik eksik"
