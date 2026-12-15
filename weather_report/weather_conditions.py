"""判讀天氣現象並決定報告使用的插圖與配色。

讀取 `assets/weather/conditions.json`，分別對照中央氣象署與 Open-Meteo 的天氣代碼。
`generate_report.py` 使用本模組整理代碼與 Open-Meteo 中文描述。
`report_image.py` 依天況描述和來源代碼取得 SVG 名稱、配色與選用的雨勢補充文字。
一般雨況可依 Open-Meteo 天氣代碼補充雨勢，降雨機率仍為獨立數值。
"""

from __future__ import annotations

import json
from pathlib import Path

# https://open-meteo.com/en/docs#weather-variable-documentation
# https://opendata.cwa.gov.tw/opendatadoc/MFC/A0012-001.pdf
_catalog = json.loads((Path(__file__).parent / "assets/weather/conditions.json").read_text(encoding="utf-8"))
WEATHER_PALETTES = _catalog["palettes"]
WMO_WEATHER = {int(code): tuple(entry) for code, entry in _catalog["wmo"].items()}
CWA_WEATHER_ART = {code: art for art, codes in _catalog["cwa"].items() for code in codes}
RAIN_INTENSITY_CODES = set(_catalog["rainIntensityCodes"])
GENERIC_RAIN_ART = set(_catalog["genericRainArt"])
EXPLICIT_WEATHER = _catalog["explicitWeather"]


def parse_weather_code(value: object) -> int | None:
    if not isinstance(value, (int, float, str)) or isinstance(value, bool):
        return None
    try:
        code = float(value)
    except (ValueError, OverflowError):
        return None
    return int(code) if code.is_integer() else None


def open_meteo_description(code: int | None) -> str:
    return WMO_WEATHER.get(code, ("—", "unknown"))[0]


def weather_appearance(condition: str, cwa_code: int | None = None,
                       open_meteo_code: int | None = None) -> tuple[str, str]:
    """Return an SVG name and optional additional weather detail for the card."""
    model_label, model_art = WMO_WEATHER.get(open_meteo_code, ("", "unknown"))
    if cwa_code is None and model_label and condition in ("", "—", "-", model_label):
        return model_art, ""

    if "冰雹" in condition:
        severe = any(word in condition for word in ("大冰雹", "強冰雹"))
        return ("severe-hail-storm" if severe else "hail-storm"), ""
    if "雷" in condition:
        if "霧" in condition:
            return "storm-fog", ""
        if any(word in condition for word in ("大雷", "強雷", "劇烈雷", "暴雨", "豪雨", "強降雨")):
            return "severe-storm", ""
        return "storm", ""
    for words, art in EXPLICIT_WEATHER:
        if any(word in condition for word in words):
            return art, ""

    art = CWA_WEATHER_ART.get(cwa_code)
    if cwa_code == 23 and "雪" in condition and "雨" not in condition:
        art = "snow"
    if art is None:
        if "霧" in condition:
            art = "showers-fog" if "雨" in condition else "sun-fog" if "晴" in condition else "fog"
        elif "雪" in condition:
            art = "snow"
        elif "雨" in condition:
            art = "sun-showers" if "晴" in condition else "local-showers" if "局部" in condition else "rain"
        elif "晴" in condition:
            art = "partly-cloudy" if "雲" in condition or "陰" in condition else "sunny"
        elif condition.startswith("陰") or ("陰" in condition and "雲" not in condition):
            art = "overcast"
        elif "雲" in condition:
            art = "cloudy"
        else:
            art = "unknown"

    if art in GENERIC_RAIN_ART and open_meteo_code in RAIN_INTENSITY_CODES:
        return model_art, model_label
    return art, ""
