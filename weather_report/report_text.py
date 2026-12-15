"""將已彙整的每日預報整理成各行政區的純文字日報。

由 generate_report.py 傳入預報、今日概況與風力提醒。
格式化今日概況、逐日預報和通勤提醒，再將 UTF-8 文字寫入指定路徑。
"""

import logging
from datetime import datetime
from pathlib import Path
from typing import Optional, Sequence

if __package__:
    from .forecast_data import FORECAST_DAYS, DailyForecast
else:
    from forecast_data import FORECAST_DAYS, DailyForecast


logger = logging.getLogger(__name__)


class StructuredTextReportGenerator:
    ICON_MAP = {
        "晴": "☀️",
        "多雲": "☁️",
        "陰": "☁️",
        "雨": "🌧️",
        "雷": "⛈️",
        "霧": "🌫️",
    }

    @classmethod
    def get_icon(cls, condition: str) -> str:
        for k, icon in cls.ICON_MAP.items():
            if k in condition:
                return icon
        return "☁️"

    @classmethod
    def generate(
        cls,
        output_path: Path,
        township: str,
        today_desc: Optional[str],
        wind_warning: Optional[str],
        daily: Sequence[DailyForecast],
    ) -> None:
        now = datetime.now()
        weekday_map = ["一", "二", "三", "四", "五", "六", "日"]
        today_title = f"{now.strftime('%m-%d')}({weekday_map[now.weekday()]}) 氣象日報 - {township}"

        lines: list[str] = []
        lines.append(today_title)
        lines.append("")
        lines.append("🌤️ 今日概況")

        if daily:
            d0 = daily[0]
            tmin = f"{d0.tmin:.0f}" if d0.tmin is not None else "N/A"
            tmax = f"{d0.tmax:.0f}" if d0.tmax is not None else "N/A"
            lines.append(f"氣溫：{tmin}~{tmax}°C")

            fd = f"{d0.feel_day:.0f}" if d0.feel_day is not None else "N/A"
            fn = f"{d0.feel_night:.0f}" if d0.feel_night is not None else "N/A"
            lines.append(f"體感：日 {fd}°C / 夜 {fn}°C")

            pop = f"{d0.pop:d}%" if d0.pop is not None else "N/A"
            lines.append(f"降雨機率：{pop}")
        else:
            lines.append("氣溫：N/A")
            lines.append("體感：N/A")
            lines.append("降雨機率：N/A")

        if today_desc:
            lines.append(today_desc)
        else:
            lines.append("無特殊提醒")

        if wind_warning:
            lines.append("")
            lines.append("🛵 風力提醒")
            lines.append(wind_warning)

        lines.append("")
        lines.append(f"📅 {len(daily)} 天天氣預報")

        # 從第二天開始列（避免與今日重複）
        for di in daily[1:FORECAST_DAYS]:
            day_name = ["週一", "週二", "週三", "週四", "週五", "週六", "週日"][di.d.weekday()]
            icon = cls.get_icon(di.condition)

            tmin = f"{di.tmin:.0f}" if di.tmin is not None else "-"
            tmax = f"{di.tmax:.0f}" if di.tmax is not None else "-"
            fd = f"{di.feel_day:.0f}" if di.feel_day is not None else "-"
            fn = f"{di.feel_night:.0f}" if di.feel_night is not None else "-"
            pop = f"{di.pop:d}%" if di.pop is not None else "N/A"

            line = f"- {day_name}({di.d:%m-%d})：{icon} 氣溫 {tmin}-{tmax}°C / 體感 {fd}-{fn}°C / 降雨 {pop}"
            if di.desc:
                # 控制摘要長度
                short = di.desc.strip()
                if len(short) > 60:
                    short = short[:60] + "..."
                line += f"（{short}）"
            lines.append(line)

        lines.append("")
        lines.append("💡 貼心提醒")
        lines.append("1) 以「降雨機率」作為通勤決策參考，雨天請穿著雨衣並注意視線。")
        lines.append("2) 風速/陣風升高時，高架、橋面、路口與大型車旁邊請降低速度。")
        lines.append("3) 體感溫度較低時，請注意手套與保暖層，避免受寒。")

        output_path.write_text("\n".join(lines), encoding="utf-8")
        logger.info(f"文字報告已生成：{output_path}")
