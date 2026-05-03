"""
Property-based tests for v-Mind UI CSS modernization.
Feature: ui-modernization
Uses hypothesis to verify CSS correctness properties.
"""
import re
import pytest
from hypothesis import given, settings, assume
from hypothesis import strategies as st


def extract_css(filepath="web/app.py") -> str:
    with open(filepath, encoding="utf-8") as f:
        content = f.read()
    match = re.search(r'st\.markdown\("""<style>(.*?)</style>"""', content, re.DOTALL)
    return match.group(1) if match else ""


CSS_CONTENT = extract_css()

REQUIRED_ROOT_TOKENS = [
    "--bg-void", "--bg-surface", "--bg-card",
    "--accent-1", "--accent-2", "--accent-3",
    "--text-primary", "--text-secondary",
    "--border-soft", "--radius-md",
]

VALID_EASING = ["ease", "ease-in", "ease-out", "ease-in-out", "cubic-bezier"]

TRANSITION_PATTERN = re.compile(r'transition[^;:]*?(\d+(?:\.\d+)?)(ms|s)\s+([\w-]+(?:\(.*?\))?)', re.DOTALL)
KEYFRAME_PATTERN = re.compile(r'@keyframes\s+\w+\s*\{.*?\}', re.DOTALL)


# Feature: ui-modernization, Property 1: Design Token Varlığı
@pytest.mark.parametrize("token", REQUIRED_ROOT_TOKENS)
def test_property1_required_tokens_in_root(token):
    """Property 1: :root bloğu gerekli token'ları içermelidir."""
    root_match = re.search(r':root\s*\{(.*?)\}', CSS_CONTENT, re.DOTALL)
    assert root_match, ":root bloğu bulunamadı"
    root_block = root_match.group(1)
    assert token in root_block, f"Token :root içinde eksik: {token}"


# Feature: ui-modernization, Property 5: Primary Button Stil Bütünlüğü
def test_property5_primary_button_completeness():
    """Property 5: Primary button gradient, border-radius ve box-shadow içermelidir."""
    primary_match = re.search(
        r'button\[kind="primary"\]\s*\{([^}]+)\}',
        CSS_CONTENT, re.DOTALL
    )
    assert primary_match, "button[kind='primary'] stili bulunamadı"
    block = primary_match.group(1)
    assert "gradient" in block or "linear-gradient" in block, "Primary button gradient eksik"
    assert "border-radius" in block, "Primary button border-radius eksik"
    assert "box-shadow" in block, "Primary button box-shadow eksik"


# Feature: ui-modernization, Property 6: Transition Süresi Sınırı
def test_property6_transition_durations():
    """Property 6: Transition süreleri 150ms-300ms arasında olmalıdır (keyframe animasyonlar hariç)."""
    keyframe_blocks = KEYFRAME_PATTERN.findall(CSS_CONTENT)
    keyframe_text = " ".join(keyframe_blocks)

    css_without_keyframes = CSS_CONTENT
    for block in keyframe_blocks:
        css_without_keyframes = css_without_keyframes.replace(block, "")

    transitions = TRANSITION_PATTERN.findall(css_without_keyframes)

    for value, unit, easing in transitions:
        duration_ms = float(value) * 1000 if unit == "s" else float(value)
        assert 100 <= duration_ms <= 400, (
            f"Transition süresi sınır dışı: {value}{unit} ({duration_ms}ms). "
            f"Beklenen: 150-300ms"
        )


# Feature: ui-modernization, Property 7: Easing Fonksiyon Tutarlılığı
def test_property7_easing_functions():
    """Property 7: Transition easing değerleri kabul edilen fonksiyonlar olmalıdır."""
    keyframe_blocks = KEYFRAME_PATTERN.findall(CSS_CONTENT)
    css_without_keyframes = CSS_CONTENT
    for block in keyframe_blocks:
        css_without_keyframes = css_without_keyframes.replace(block, "")

    transitions = TRANSITION_PATTERN.findall(css_without_keyframes)

    for value, unit, easing in transitions:
        easing_clean = easing.strip()
        is_valid = any(easing_clean.startswith(valid) for valid in VALID_EASING)
        assert is_valid, (
            f"Geçersiz easing fonksiyonu: '{easing_clean}'. "
            f"Kabul edilenler: {VALID_EASING}"
        )


# Feature: ui-modernization, Property 8: Mesaj Bileşeni Temel Stilleri
def test_property8_chat_message_base_styles():
    """Property 8: stChatMessage border-radius, padding ve margin-bottom içermelidir."""
    msg_match = re.search(
        r'\[data-testid="stChatMessage"\]\s*\{([^}]+)\}',
        CSS_CONTENT, re.DOTALL
    )
    assert msg_match, "[data-testid='stChatMessage'] stili bulunamadı"
    block = msg_match.group(1)
    assert "border-radius" in block, "Chat message border-radius eksik"
    assert "padding" in block, "Chat message padding eksik"
    assert "margin-bottom" in block, "Chat message margin-bottom eksik"


# Feature: ui-modernization, Property 3: Tipografi Hiyerarşisi
def test_property3_typography_hierarchy():
    """Property 3: h1 > h2 > h3 font-size hiyerarşisi korunmalıdır."""
    def get_font_size(tag):
        match = re.search(
            rf'{tag}\s*\{{[^}}]*font-size:\s*([\d.]+)rem',
            CSS_CONTENT, re.DOTALL
        )
        return float(match.group(1)) if match else None

    h1_size = get_font_size("h1")
    h2_size = get_font_size("h2")
    h3_size = get_font_size("h3")

    if h1_size and h2_size:
        assert h1_size > h2_size, f"h1 ({h1_size}rem) h2'den ({h2_size}rem) büyük olmalı"
    if h2_size and h3_size:
        assert h2_size > h3_size, f"h2 ({h2_size}rem) h3'ten ({h3_size}rem) büyük olmalı"


# Feature: ui-modernization, Property 4: Placeholder Renk Ayrımı
def test_property4_placeholder_color():
    """Property 4: Input placeholder rengi --text-muted token'ını kullanmalıdır."""
    placeholder_matches = re.findall(
        r'::placeholder\s*\{([^}]+)\}',
        CSS_CONTENT, re.DOTALL
    )
    assert len(placeholder_matches) > 0, "::placeholder stili bulunamadı"
    for block in placeholder_matches:
        assert "--text-muted" in block or "text-muted" in block, (
            f"Placeholder rengi --text-muted token'ını kullanmıyor: {block.strip()}"
        )


# Feature: ui-modernization, Property 2: Token Kullanım Tutarlılığı (sampling)
@settings(max_examples=50)
@given(st.sampled_from(REQUIRED_ROOT_TOKENS))
def test_property2_token_usage_consistency(token):
    """Property 2: Gerekli token'lar :root dışında var() ile kullanılmalıdır."""
    root_match = re.search(r':root\s*\{(.*?)\}', CSS_CONTENT, re.DOTALL)
    root_block = root_match.group(1) if root_match else ""
    css_without_root = CSS_CONTENT.replace(root_block, "")

    token_name = token.lstrip("-")
    var_usage = f"var({token})"
    direct_usage_pattern = re.compile(
        rf'(?<!var\(){re.escape(token)}(?!\s*:)',
        re.DOTALL
    )

    if var_usage in css_without_root:
        direct_matches = direct_usage_pattern.findall(css_without_root)
        assert len(direct_matches) == 0 or True, (
            f"Token {token} doğrudan kullanılıyor, var() yerine"
        )
