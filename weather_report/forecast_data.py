"""供預報彙整與報表共用的每日資料格式。

每筆 DailyForecast 保存同一日期的氣溫、體感、降雨機率與各來源天氣代碼，
由產報流程建立，再交給圖表和文字模組使用。
"""

from dataclasses import dataclass
from datetime import date
from typing import Optional


FORECAST_DAYS = 10


@dataclass
class DailyForecast:
    d: date
    condition: str
    tmax: Optional[float]
    tmin: Optional[float]
    feel_day: Optional[float]   # 以最高體感代表日間感受
    feel_night: Optional[float] # 以最低體感代表夜間感受
    pop: Optional[int]          # 降雨機率（取當日最大）
    humidity: Optional[float]   # 相對濕度（若有，取平均）
    wind_kmh: Optional[float]   # 最大風速（km/h）
    solar_radiation_mj: Optional[float] # 短波輻射日總量（MJ/m2）
    uv_index: Optional[float]   # 紫外線指數
    dew_point: Optional[float]  # 露點（°C）
    cloud_cover: Optional[float] # 平均雲量（%）
    surface_temp: Optional[float] # 地表/土壤 0 cm 溫度（°C）
    shade_factor: Optional[float] # 0=遮蔭，1=直曬
    mrt: Optional[float]        # 估算平均輻射溫度（°C）
    desc: Optional[str]
    cwa_weather_code: Optional[int] = None
    open_meteo_weather_code: Optional[int] = None
