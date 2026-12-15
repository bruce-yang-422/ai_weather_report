"""將已彙整的每日預報繪製成天氣儀表板 PNG。

由 `generate_report.py` 呼叫 `render_dashboard`，傳入每日預報、地區名稱、
資料來源、基準日期與字型設定。本模組選用字型、依實際日期繪製今日與明日的
天氣卡、氣溫與降雨趨勢及逐日明細，最後輸出 2160 像素寬的 PNG。
天氣卡的圖示與配色由 `weather_conditions.py` 判讀，插圖取自 `assets/weather/` 的 SVG。
"""

from __future__ import annotations

import logging
from datetime import date, timedelta
from io import BytesIO
from math import isfinite
from pathlib import Path
from typing import Sequence

import numpy as np

try:
    from matplotlib import font_manager
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure
    from matplotlib.patches import FancyBboxPatch
    from matplotlib.ticker import MaxNLocator
except ImportError as error:
    _matplotlib_import_error: ImportError | None = error
else:
    from PIL import Image
    from resvg_py import svg_to_bytes

    _matplotlib_import_error = None

if __package__:
    from .forecast_data import DailyForecast
    from .weather_conditions import WEATHER_PALETTES, weather_appearance
else:
    from forecast_data import DailyForecast
    from weather_conditions import WEATHER_PALETTES, weather_appearance


logger = logging.getLogger(__name__)
WIDTH = 1080
MARGIN = 44
CONTENT_WIDTH = WIDTH - 2 * MARGIN
BACKGROUND = "#EEF3F8"
WHITE = "#FFFFFF"
INK = "#142A40"
MUTED = "#465F76"
GRID = "#DAE4ED"
HIGH = "#BD461F"
LOW = "#19629A"
DAY_FEEL = "#855316"
NIGHT_FEEL = "#4B527F"
RAIN = "#137C91"
TODAY_TEXT = "#17625D"
WEEKDAYS = "一二三四五六日"
RENDER_SCALE = 2
WEATHER_ART_SIZE = (180, 136)
WEATHER_ART_DIR = Path(__file__).with_name("assets") / "weather"

def number(value: float | None, unit: str = "") -> str:
    if value is None or not isfinite(value):
        return "—"
    return f"{value:.0f}{unit}"


def day_label(day: date) -> str:
    return f"{day:%m/%d}（{WEEKDAYS[day.weekday()]}）"


def _font_family(font_path: str | Path | None, fallback_fonts: Sequence[str]) -> list[str]:
    available = font_manager.fontManager.get_font_names()
    if font_path:
        try:
            family = font_manager.FontProperties(fname=font_path).get_name()
            if family not in available:
                font_manager.fontManager.addfont(font_path)
            logger.info("成功載入字型：%s", family)
            return [family]
        except (OSError, RuntimeError, TypeError, ValueError) as error:
            logger.warning("無法載入指定字型，改用備用字型：%s", error)

    installed = {family.casefold(): family for family in available}
    return [installed[family.casefold()] for family in fallback_fonts if family.casefold() in installed] + ["sans-serif"]


class WeatherDashboard:
    def __init__(self, height: int, font_family: Sequence[str] = ("sans-serif",)) -> None:
        # Layout coordinates are in pixels at 100 DPI; render at twice that density.
        self.figure = Figure(figsize=(WIDTH / 100, height / 100), dpi=100 * RENDER_SCALE, facecolor=BACKGROUND)
        FigureCanvasAgg(self.figure)
        self.font_family = list(font_family)
        self.ax = self.figure.add_axes((0, 0, 1, 1), xlim=(0, WIDTH), ylim=(height, 0))
        self.ax.set_axis_off()

    def text(self, x, y, value, size, color=INK, *, bold=False, align="left") -> None:
        self.ax.text(x, y, value, fontsize=size * .72, color=color, ha=align, va="center",
                     family=self.font_family, weight="bold" if bold else "normal")

    def box(self, x, y, width, height, fill, *, radius=0, edge="none") -> FancyBboxPatch:
        patch = FancyBboxPatch((x, y), width, height, boxstyle=f"round,pad=0,rounding_size={radius}",
                               facecolor=fill, edgecolor=edge, linewidth=.72)
        self.ax.add_patch(patch)
        return patch

    def line(self, xs, ys, color, width=1, *, style="-", **kwargs) -> None:
        self.ax.plot(xs, ys, color=color, linewidth=width * .72, linestyle=style,
                     solid_capstyle="round", dash_capstyle="round", **kwargs)

    def weather_art(self, x: float, y: float, kind: str) -> None:
        width, height = WEATHER_ART_SIZE
        png = svg_to_bytes(svg_path=str(WEATHER_ART_DIR / f"{kind}.svg"),
                           width=width * RENDER_SCALE, height=height * RENDER_SCALE, skip_system_fonts=True)
        with Image.open(BytesIO(png)) as image:
            self.ax.imshow(np.asarray(image.convert("RGBA")), extent=(x, x + width, y + height, y),
                           origin="upper", interpolation="none", aspect="auto", zorder=2)

    def weather_card(self, x: float, day: date, forecast: DailyForecast | None, *, today: bool) -> None:
        y, width, height = 128, (CONTENT_WIDTH - 20) / 2, 246
        condition = (forecast.condition or "").strip() if forecast else ""
        if condition in {"—", "-"}:
            condition = ""
        kind, detail = weather_appearance(condition, forecast.cwa_weather_code if forecast else None,
                                         forecast.open_meteo_weather_code if forecast else None)
        fill, decoration, accent = WEATHER_PALETTES[kind]
        self.box(x, y, width, height, fill, radius=21)
        if kind != "unknown":
            self.weather_art(x + width - WEATHER_ART_SIZE[0] - 20, y + 55, kind)

        self.box(x + 26, y + 21, 71, 32, decoration, radius=16)
        self.text(x + 61.5, y + 37, "今日" if today else "明日", 18, accent, bold=True, align="center")
        self.text(x + width - 26, y + 37, day_label(day), 17, "#D5E4EE", align="right")

        description = condition if len(condition) <= 12 else condition[:11] + "…"
        self.text(x + 26, y + 84, description or ("暫無天氣描述" if forecast else "暫無預報"), 25, WHITE, bold=True)
        high, low = (number(forecast.tmax), number(forecast.tmin)) if forecast else ("—", "—")
        temperature = "—" if high == low == "—" else f"{low} / {high}°C"
        self.text(x + 25, y + 138, temperature, 52, WHITE, bold=True)
        self.text(x + 27, y + 175, "最低 / 最高氣溫", 16, "#D5E4EE")
        if detail:
            self.text(x + 164, y + 175, f"雨勢 {detail}", 16, accent, bold=True)

        self.line([x + 26, x + width - 26], [y + 195, y + 195], decoration, width=2)
        self.text(x + 26, y + 220, "降雨機率", 17, "#D5E4EE")
        self.text(x + 110, y + 220, number(forecast.pop if forecast else None, "%"), 24, accent, bold=True)
        self.line([x + 211, x + 211], [y + 209, y + 232], decoration, width=2)
        self.text(x + 232, y + 220, "日夜體感", 17, "#D5E4EE")
        day_feel = number(forecast.feel_day if forecast else None)
        night_feel = number(forecast.feel_night if forecast else None)
        apparent = "—" if day_feel == night_feel == "—" else f"{day_feel} / {night_feel}°C"
        self.text(x + 315, y + 220, apparent, 22, WHITE, bold=True)

    def trends(self, days: Sequence[DailyForecast]) -> None:
        self.box(MARGIN, 396, CONTENT_WIDTH, 486, WHITE, radius=22, edge=GRID)
        self.text(70, 429, "氣溫趨勢", 27, bold=True)
        self.text(195, 430, "°C", 16, MUTED)
        self.text(70, 681, "降雨機率", 24, bold=True)
        self.text(180, 682, "%", 16, MUTED)

        left, right = 119, 1003
        band = (right - left) / max(len(days), 1)
        x = left + (np.arange(len(days)) + .5) * band
        series = (
            ("最高溫", HIGH, "-", [day.tmax for day in days]),
            ("最低溫", LOW, "-", [day.tmin for day in days]),
            ("日間體感", DAY_FEEL, "--", [day.feel_day for day in days]),
            ("夜間體感", NIGHT_FEEL, ":", [day.feel_night for day in days]),
        )
        for legend_x, (label, color, style, _) in zip((482, 601, 720, 859), series):
            self.line([legend_x, legend_x + 26], [429, 429], color, width=3, style=style)
            self.text(legend_x + 35, 429, label, 17, MUTED)

        values = [value for _, _, _, data in series for value in data if value is not None and isfinite(value)]
        if values:
            lower, upper = min(values), max(values)
            padding = max(1, (upper - lower) * .09)
            ticks = MaxNLocator(nbins=4, steps=[1, 2, 5, 10]).tick_values(lower - padding, upper + padding)

            def temp_y(value):
                return 636 - (value - ticks[0]) * 167 / (ticks[-1] - ticks[0])

            for tick in ticks:
                y = temp_y(tick)
                self.line([left, right], [y, y], GRID)
                self.text(105, y, number(tick), 17, MUTED, align="right")
            high_y, low_y = (temp_y(np.asarray(data, dtype=float)) for _, _, _, data in series[:2])
            self.ax.fill_between(x, high_y, low_y, color="#E8F1F7", linewidth=0)
            for _, color, style, data in (*series[2:], *series[:2]):
                self.line(x, temp_y(np.asarray(data, dtype=float)), color, width=3 if style == "-" else 2.3,
                          style=style, marker="o", markersize=3.8 if style == "-" else 2, markeredgewidth=0)
        else:
            self.text((left + right) / 2, 551, "暫無氣溫預報", 20, MUTED, align="center")

        self.line([70, right], [658, 658], GRID)
        rain_baseline, rain_scale = 817, 1.02
        for tick in (0, 25, 50, 75, 100):
            y = rain_baseline - tick * rain_scale
            self.line([left, right], [y, y], GRID)
            self.text(105, y, str(tick), 17, MUTED, align="right")
        bar_width = min(41, band * .48)
        for center, day in zip(x, days):
            if day.pop is None or not isfinite(day.pop):
                self.text(center, rain_baseline - 11, "—", 16, MUTED, align="center")
            else:
                height = day.pop * rain_scale
                if height:
                    bar = self.box(center - bar_width / 2, rain_baseline - height, bar_width, height, RAIN,
                                   radius=min(5, height / 2))
                    bar.set_zorder(2.1)
                self.text(center, rain_baseline - height - 11, number(day.pop, "%"), 16,
                          RAIN, bold=True, align="center")
            self.text(center, 837, f"{day.d:%m/%d}", 17, MUTED, align="center")
            self.text(center, 858, f"週{WEEKDAYS[day.d.weekday()]}", 15, MUTED, align="center")

    def daily_table(self, y: int, bottom: int, days: Sequence[DailyForecast], today: date) -> None:
        row_height = 36
        self.box(MARGIN, y, CONTENT_WIDTH, bottom - y, WHITE, radius=22, edge=GRID)
        self.text(70, y + 32, "逐日預報", 26, bold=True)
        self.box(62, y + 59, 956, 32, "#EDF3F8", radius=7)
        columns = ((74, "日期", "left"), (236, "天氣", "left"), (498, "最高溫", "center"),
                   (604, "最低溫", "center"), (721, "體感（日/夜）", "center"),
                   (850, "降雨", "center"), (971, "濕度", "center"))
        for x, title, align in columns:
            self.text(x, y + 75, title, 17, MUTED, bold=True, align=align)

        if not days:
            self.text(WIDTH / 2, y + 108, "暫無逐日預報", 18, MUTED, align="center")
        for i, day in enumerate(days):
            row_y = y + 106 + i * row_height
            if day.d == today:
                self.box(62, row_y - 15, 956, 31, "#E8F5F3", radius=7)
            elif i % 2 == 1:
                self.box(62, row_y - 15, 956, 31, "#F5F8FB", radius=7)
            self.text(74, row_y, day_label(day.d), 17, TODAY_TEXT if day.d == today else INK, bold=day.d == today)
            condition = (day.condition or "").strip()
            if len(condition) > 13:
                condition = condition[:12] + "…"
            self.text(236, row_y, condition or "—", 18)
            self.text(498, row_y, number(day.tmax, "°"), 18, HIGH, bold=True, align="center")
            self.text(604, row_y, number(day.tmin, "°"), 18, LOW, bold=True, align="center")
            self.text(721, row_y, f"{number(day.feel_day)} / {number(day.feel_night)}°", 17, MUTED, align="center")
            if day.pop is not None and isfinite(day.pop):
                self.box(807, row_y - 3, 50, 6, "#D9E9F0", radius=3)
                if day.pop > 0:
                    fill = day.pop / 2
                    self.box(807, row_y - 3, fill, 6, RAIN, radius=min(3, fill / 2))
            self.text(916, row_y, number(day.pop, "%"), 17, RAIN, bold=True, align="right")
            self.text(971, row_y, number(day.humidity, "%"), 17, MUTED, align="center")


def render_dashboard(output_path: Path, daily: Sequence[DailyForecast], *, location: str,
                     source: str, as_of: date, font_path: str | Path | None = None,
                     fallback_fonts: Sequence[str] = ()) -> None:
    if _matplotlib_import_error is not None:
        logger.warning("matplotlib 不可用，跳過圖表報表生成：%s", _matplotlib_import_error)
        return

    days = sorted(daily, key=lambda day: day.d)
    forecasts = {day.d: day for day in days}
    table_top = 904
    table_bottom = table_top + 97 + 36 * max(len(days), 1)
    dashboard = WeatherDashboard(table_bottom + 61, _font_family(font_path, fallback_fonts))
    dashboard.text(MARGIN, 40, "天氣預報", 20, TODAY_TEXT, bold=True)
    dashboard.text(MARGIN, 83, location, 43, bold=True)
    dashboard.text(WIDTH - MARGIN, 44, f"{as_of:%Y/%m/%d}（{WEEKDAYS[as_of.weekday()]}）",
                   23, bold=True, align="right")
    forecast_period = f"{len(days)} 天預報" if days else "預報資料暫缺"
    dashboard.text(WIDTH - MARGIN, 83, forecast_period, 18, MUTED, align="right")

    tomorrow = as_of + timedelta(days=1)
    dashboard.weather_card(MARGIN, as_of, forecasts.get(as_of), today=True)
    dashboard.weather_card(WIDTH / 2 + 10, tomorrow, forecasts.get(tomorrow), today=False)
    dashboard.trends(days)
    dashboard.daily_table(table_top, table_bottom, days, as_of)
    dashboard.text(MARGIN + 4, table_bottom + 28, f"資料來源  {source}", 17, MUTED)
    dashboard.text(WIDTH - MARGIN - 4, table_bottom + 28, "氣溫 °C　／　機率與濕度 %", 16, MUTED, align="right")
    dashboard.figure.savefig(output_path, dpi=dashboard.figure.dpi, format="png")
    logger.info("圖表已生成：%s", output_path)
