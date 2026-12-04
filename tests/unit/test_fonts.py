"""Fonts are served by the app itself, never fetched from Google (SECURITY_REVIEW S31)."""

import re
import tomllib

from sensefusion import config, pipeline_animation, ui

FONT_DIR = config.ROOT / "static" / "fonts"


def _font_urls(text: str) -> list[str]:
    return re.findall(r"url\(['\"]?([^'\")]+\.ttf)['\"]?\)", text)


def test_no_page_loads_fonts_from_google():
    for text in (ui.CSS, pipeline_animation.HTML):
        assert "googleapis" not in text and "gstatic" not in text


def test_every_referenced_font_file_ships_with_the_app():
    urls = _font_urls(ui.CSS) + _font_urls(pipeline_animation.HTML)
    assert len(set(urls)) >= 7  # Barlow 400-700 and Barlow Semi Condensed 400-600
    for url in urls:
        assert url.startswith("/app/static/fonts/")
        path = FONT_DIR / url.rsplit("/", 1)[1]
        assert path.exists(), url
        assert path.read_bytes()[:4] == b"\x00\x01\x00\x00"  # TrueType, not an HTML error page


def test_font_licence_ships_with_the_fonts():
    assert "SIL Open Font License" in (FONT_DIR / "OFL.txt").read_text(encoding="utf-8")


def test_static_serving_is_enabled():
    cfg = tomllib.loads((config.ROOT / ".streamlit" / "config.toml").read_text(encoding="utf-8"))
    assert cfg["server"]["enableStaticServing"] is True
