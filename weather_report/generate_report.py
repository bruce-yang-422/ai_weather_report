"""取得每日預報並輸出機車通勤用的天氣報告。

這是 `python -m weather_report` 的第一步，也可用
`python -m weather_report.generate_report` 單獨產報。
讀取 `config/config.json` 的地區與字型，以及 `cwa_api.env` 的中央氣象署憑證。
將 CWA 三天逐三小時、一週逐十二小時預報與 Open-Meteo 每日預報整合，並處理 CWA 快取。
輸出原始 CSV 和日誌，並將每日預報交給 `report_image.py` 與 `report_text.py`，
由它們將 PNG 圖表與文字日報寫入 `output/`。後續由 `send_telegram.py` 依收件設定讀取報告檔案。
"""

from __future__ import annotations

import csv
import logging
import math
import time
from dataclasses import dataclass, field
from datetime import datetime, timedelta, date
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import requests
import urllib3
import json
from urllib3.exceptions import InsecureRequestWarning

if __package__:
    from .forecast_data import FORECAST_DAYS, DailyForecast
    from .report_text import StructuredTextReportGenerator
    from .weather_conditions import open_meteo_description, parse_weather_code
else:
    from forecast_data import FORECAST_DAYS, DailyForecast
    from report_text import StructuredTextReportGenerator
    from weather_conditions import open_meteo_description, parse_weather_code

# ==========================================
# 路徑與日誌
# ==========================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]
OUTPUT_DIR = PROJECT_ROOT / "output"
CACHE_DIR = OUTPUT_DIR / "cache"
CONFIG_PATH = PROJECT_ROOT / "config" / "config.json"
ENV_PATH = PROJECT_ROOT / "cwa_api.env"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
CACHE_DIR.mkdir(parents=True, exist_ok=True)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
    handlers=[
        logging.FileHandler(OUTPUT_DIR / "weather.log", encoding="utf-8", mode="w"),
        logging.StreamHandler(),
    ],
)
logger = logging.getLogger(__name__)


# ==========================================
# 工具：讀取 CWA 環境設定
# ==========================================

def load_cwa_env_settings(env_path: Path) -> Dict[str, str]:
    """
    支援兩種檔案格式：
    1) .env 形式：CWA_AUTHORIZATION=CWA-XXXX...
    2) 純文字：CWA-XXXX...
    """
    if not env_path.exists():
        raise FileNotFoundError(f"找不到授權碼檔案：{env_path}")

    raw = env_path.read_text(encoding="utf-8").strip()
    if not raw:
        raise ValueError(f"授權碼檔案為空：{env_path}")

    # 去除註解行
    lines = [ln.strip() for ln in raw.splitlines() if ln.strip() and not ln.strip().startswith("#")]
    if not lines:
        raise ValueError(f"授權碼檔案內容無有效行：{env_path}")

    settings: Dict[str, str] = {}
    plain_values: List[str] = []

    for line in lines:
        if "=" in line:
            key, value = line.split("=", 1)
            key = key.strip()
            value = value.strip().strip('"').strip("'")
            if key:
                settings[key] = value
        else:
            plain_values.append(line.strip().strip('"').strip("'"))

    if "CWA_AUTHORIZATION" not in settings and plain_values:
        settings["CWA_AUTHORIZATION"] = plain_values[0]

    return settings


def load_cwa_api_key(env_path: Path) -> str:
    settings = load_cwa_env_settings(env_path)
    api_key = settings.get("CWA_AUTHORIZATION", "").strip()
    if not api_key:
        raise ValueError(f"授權碼內容無值：{env_path}")
    return api_key


def _parse_bool_env_value(value: Optional[str], default: bool = False) -> bool:
    if value is None:
        return default

    normalized = value.strip().lower()
    if normalized in {"1", "true", "yes", "y", "on"}:
        return True
    if normalized in {"0", "false", "no", "n", "off"}:
        return False
    return default


def _cache_file_path(dataset_id: str) -> Path:
    return CACHE_DIR / f"{dataset_id}.json"


def save_dataset_cache(dataset_id: str, data: Dict[str, Any]) -> None:
    payload = {
        "cached_at": datetime.now().isoformat(timespec="seconds"),
        "dataset_id": dataset_id,
        "data": data,
    }
    _cache_file_path(dataset_id).write_text(
        json.dumps(payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    logger.info("已更新快取：%s", _cache_file_path(dataset_id))


def load_dataset_cache(dataset_id: str) -> Optional[Dict[str, Any]]:
    cache_path = _cache_file_path(dataset_id)
    if not cache_path.exists():
        return None

    try:
        payload = json.loads(cache_path.read_text(encoding="utf-8"))
    except Exception as exc:
        logger.warning("讀取快取失敗，略過 %s：%s", cache_path, exc)
        return None

    data = payload.get("data") if isinstance(payload, dict) else None
    cached_at = payload.get("cached_at") if isinstance(payload, dict) else None
    if not isinstance(data, dict):
        logger.warning("快取格式不正確，略過 %s", cache_path)
        return None

    logger.warning("已改用快取資料：%s%s", dataset_id, f"（cached_at={cached_at}）" if cached_at else "")
    return data


DEFAULT_OPEN_METEO_COORDS: Dict[str, Dict[str, float]] = {
    "蘆洲區": {"latitude": 25.076134881491722, "longitude": 121.47669968399556},
    "泰山區": {"latitude": 25.04696465891518, "longitude": 121.42661936526125},
}


# ==========================================
# 配置
# ==========================================

@dataclass
class Config:
    # 基本：地點
    city: str = "新北市"
    townships: List[str] = field(default_factory=lambda: ["蘆洲區", "泰山區"])
    open_meteo_coords: Dict[str, Dict[str, float]] = field(
        default_factory=lambda: {town: dict(coords) for town, coords in DEFAULT_OPEN_METEO_COORDS.items()}
    )

    # 字型（Windows 預設）
    font_path: str = r"C:\Windows\Fonts\msjh.ttc"
    fallback_fonts: List[str] = field(default_factory=lambda: ["Microsoft JhengHei", "SimHei"])

    # 資料集
    dataset_3day: str = "F-D0047-069"
    dataset_1week: str = "F-D0047-071"

    @classmethod
    def load_from_yaml(cls, path: Path) -> "Config":
        if not path.exists():
            logger.warning(f"找不到配置檔 {path}，使用預設值")
            return cls()

        try:
            data = json.loads(path.read_text(encoding="utf-8")) or {}
            loc = data.get("location", {}) if isinstance(data, dict) else {}

            city = loc.get("city", "新北市")
            townships = loc.get("townships") or ["蘆洲區", "泰山區"]
            open_meteo_coords = loc.get("open_meteo_coords") or dict(DEFAULT_OPEN_METEO_COORDS)

            font = data.get("font", {}) if isinstance(data, dict) else {}
            font_path = font.get("path", r"C:\Windows\Fonts\msjh.ttc")
            fallback = font.get("fallback")
            if fallback is None:
                fallback = ["Microsoft JhengHei", "SimHei"]

            return cls(
                city=city,
                townships=townships,
                open_meteo_coords=open_meteo_coords,
                font_path=font_path,
                fallback_fonts=fallback,
            )
        except Exception as e:
            logger.error(f"讀取配置檔失敗：{e}，使用預設值")
            return cls()


# ==========================================
# 風力警告（機車族）
# ==========================================

class WindWarningSystem:
    # 以 km/h 判定（與你原本邏輯一致）
    WIND_LEVELS = [
        (39, 49, "⚠️今日有6級強風，騎經高架或路口請抓緊龍頭。"),
        (50, 61, "⚠️今日7級疾風，車身會明顯晃動,請放慢車速。"),
        (62, 88, "⛔今日8-9級烈風，極度危險！務必慢行，防範路邊倒車。"),
        (89, float("inf"), "☠️今日10級狂風，生命受威脅，強烈建議不要騎車出門。"),
    ]

    @classmethod
    def get_warning(cls, wind_kmh: float) -> str:
        for mn, mx, msg in cls.WIND_LEVELS:
            if mn <= wind_kmh <= mx:
                return msg
        return ""

    @classmethod
    def is_dangerous(cls, wind_kmh: float) -> bool:
        return wind_kmh >= 39


# ==========================================
# CWA API Client
# ==========================================

class CWAClient:
    BASE = "https://opendata.cwa.gov.tw/api/v1/rest/datastore"
    RETRY_STATUS_CODES = {429, 500, 502, 503, 504}

    def __init__(
        self,
        api_key: str,
        timeout: int = 15,
        skip_ssl_verify: bool = False,
        max_retries: int = 3,
        retry_backoff_seconds: float = 1.0,
    ):
        self.api_key = api_key
        self.timeout = timeout
        self.skip_ssl_verify = skip_ssl_verify
        self.max_retries = max(1, max_retries)
        self.retry_backoff_seconds = max(0.0, retry_backoff_seconds)

    def _get_with_retry(
        self,
        url: str,
        params: Dict[str, Any],
        headers: Dict[str, str],
        verify: bool,
    ) -> requests.Response:
        last_exc: Optional[Exception] = None

        for attempt in range(1, self.max_retries + 1):
            try:
                resp = requests.get(
                    url,
                    params=params,
                    headers=headers,
                    timeout=self.timeout,
                    verify=verify,
                )
                if resp.status_code in self.RETRY_STATUS_CODES:
                    raise requests.exceptions.HTTPError(
                        f"HTTP {resp.status_code}",
                        response=resp,
                    )
                return resp
            except requests.exceptions.RequestException as exc:
                last_exc = exc

                status_code = None
                if isinstance(exc, requests.exceptions.HTTPError) and exc.response is not None:
                    status_code = exc.response.status_code

                is_retryable_http = status_code in self.RETRY_STATUS_CODES
                is_retryable_network = isinstance(
                    exc,
                    (
                        requests.exceptions.Timeout,
                        requests.exceptions.ConnectionError,
                    ),
                )

                if attempt >= self.max_retries or not (is_retryable_http or is_retryable_network):
                    raise

                wait = self.retry_backoff_seconds * (2 ** (attempt - 1))
                logger.warning(
                    "CWA API 請求失敗（第 %d/%d 次，%s），%.1f 秒後重試...",
                    attempt,
                    self.max_retries,
                    f"HTTP {status_code}" if status_code else exc.__class__.__name__,
                    wait,
                )
                if wait > 0:
                    time.sleep(wait)

        if last_exc:
            raise last_exc
        raise RuntimeError("CWA API 請求失敗：未知錯誤")

    def get(self, dataset_id: str, params: Dict[str, Any]) -> Dict[str, Any]:
        url = f"{self.BASE}/{dataset_id}"
        merged = {"format": "JSON"}
        merged.update(params)
        headers = {"Authorization": self.api_key}

        if self.skip_ssl_verify:
            urllib3.disable_warnings(InsecureRequestWarning)
            resp = self._get_with_retry(url, merged, headers, verify=False)
            resp.raise_for_status()
            data = resp.json()
            if str(data.get("success")).lower() != "true":
                raise RuntimeError(f"CWA API 回傳 success != true：{data.get('msg') or data}")
            return data

        try:
            resp = self._get_with_retry(url, merged, headers, verify=True)
        except requests.exceptions.SSLError as exc:
            logger.warning(f"CWA SSL 驗證失敗，改用未驗證連線重試：{exc}")
            urllib3.disable_warnings(InsecureRequestWarning)
            resp = self._get_with_retry(url, merged, headers, verify=False)
        resp.raise_for_status()
        data = resp.json()

        # 平臺常見：success: "true"/"false"
        if str(data.get("success")).lower() != "true":
            raise RuntimeError(f"CWA API 回傳 success != true：{data.get('msg') or data}")

        return data


class OpenMeteoClient:
    BASE = "https://api.open-meteo.com/v1/forecast"

    def __init__(self, timeout: int = 15, max_retries: int = 3, retry_backoff_seconds: float = 1.0):
        self.timeout = timeout
        self.max_retries = max(1, max_retries)
        self.retry_backoff_seconds = max(0.0, retry_backoff_seconds)

    def get_forecast(self, latitude: float, longitude: float) -> Dict[str, Any]:
        params = {
            "latitude": latitude,
            "longitude": longitude,
            "timezone": "Asia/Taipei",
            "forecast_days": FORECAST_DAYS,
            "models": "best_match",
            "daily": [
                "weather_code",
                "temperature_2m_max",
                "temperature_2m_min",
                "apparent_temperature_max",
                "apparent_temperature_min",
                "precipitation_probability_max",
                "wind_speed_10m_max",
                "shortwave_radiation_sum",
                "uv_index_max",
            ],
            "hourly": [
                "weather_code",
                "wind_speed_10m",
                "dew_point_2m",
                "cloud_cover",
                "soil_temperature_0cm",
            ],
        }

        last_exc: Optional[Exception] = None
        for attempt in range(1, self.max_retries + 1):
            try:
                resp = requests.get(self.BASE, params=params, timeout=self.timeout)
                if resp.status_code in CWAClient.RETRY_STATUS_CODES:
                    raise requests.exceptions.HTTPError(f"HTTP {resp.status_code}", response=resp)
                resp.raise_for_status()
                return resp.json()
            except requests.exceptions.RequestException as exc:
                last_exc = exc
                if attempt >= self.max_retries:
                    raise
                wait = self.retry_backoff_seconds * (2 ** (attempt - 1))
                logger.warning("Open-Meteo 請求失敗（第 %d/%d 次），%.1f 秒後重試...", attempt, self.max_retries, wait)
                if wait > 0:
                    time.sleep(wait)

        if last_exc:
            raise last_exc
        raise RuntimeError("Open-Meteo 請求失敗：未知錯誤")


# ==========================================
# CWA 解析工具
# ==========================================

def _ensure_records_locations(data: Dict[str, Any]) -> List[Dict[str, Any]]:
    records = data.get("records") or {}
    locations_list = records.get("Locations") or records.get("locations") or []
    if not locations_list:
        raise ValueError("回傳資料缺少 records.Locations")
    return locations_list


def _find_city_block(locations_list: List[Dict[str, Any]], city: str) -> Dict[str, Any]:
    for blk in locations_list:
        if blk.get("LocationsName") == city:
            return blk
    # 若 API 已被 LocationsName 篩過，可能只有一個
    return locations_list[0]


def _index_weather_elements(location_obj: Dict[str, Any]) -> Dict[str, Dict[str, Any]]:
    """
    回傳 dict：{ElementName: element_object}
    element_object 內含 Time 列表
    """
    elements = location_obj.get("WeatherElement") or []
    idx = {}
    for e in elements:
        name = e.get("ElementName")
        if name:
            idx[name] = e
    return idx


def _parse_dt(s: str) -> datetime:
    """
    支援：
    - 2026-03-04T06:00:00+08:00
    - 2026-03-04T06:00:00

    為了避免 aware/naive 混算，統一轉成本機時區的 naive datetime。
    """
    if not s:
        raise ValueError("空時間字串")
    dt = datetime.fromisoformat(s)
    if dt.tzinfo is not None:
        dt = dt.astimezone().replace(tzinfo=None)
    return dt


def _describe_open_meteo_day(code: Optional[int], pop: Optional[int], wind_kmh: Optional[float]) -> str:
    parts = [open_meteo_description(code)]
    if pop is not None:
        parts.append(f"降雨機率 {pop}%")
    if wind_kmh is not None:
        parts.append(f"最大風速 {wind_kmh:.0f} km/h")
    return "，".join(parts)


# ==========================================
# 原始資料輸出：CSV（中文欄位）
# ==========================================

CSV_FIELDNAMES = [
    "資料集代碼",
    "資料集說明",
    "縣市",
    "鄉鎮市區",
    "天氣要素",
    "開始時間",
    "結束時間",
    "資料時間",
    "值序號",
    "值欄位",
    "值內容",
    "測量單位",
]

VALUE_FIELD_LABEL_MAP = {
    "Temperature": "溫度",
    "MaxTemperature": "最高溫度",
    "MinTemperature": "最低溫度",
    "ApparentTemperature": "體感溫度",
    "MaxApparentTemperature": "最高體感溫度",
    "MinApparentTemperature": "最低體感溫度",
    "ProbabilityOfPrecipitation": "降雨機率",
    "RelativeHumidity": "相對濕度",
    "Weather": "天氣現象",
    "WeatherDescription": "天氣預報綜合描述",
    "WindSpeed": "風速",
    "BeaufortScale": "蒲福風級",
    "ComfortIndex": "舒適度指數",
    "ComfortIndexDescription": "舒適度描述",
    "DewPoint": "露點溫度",
    "WeatherCode": "天氣代碼",
    "WindDirection": "風向",
    "MaxComfortIndex": "最高舒適度指數",
    "MaxComfortIndexDescription": "最高舒適度描述",
    "MinComfortIndex": "最低舒適度指數",
    "MinComfortIndexDescription": "最低舒適度描述",
}

WIDE_BASE_FIELDNAMES = [
    "資料集代碼",
    "資料集說明",
    "縣市",
    "鄉鎮市區",
    "開始時間",
    "結束時間",
    "資料時間",
]


def _normalize_scalar_value(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, (str, int, float, bool)):
        return str(value)
    return str(value)


def _to_chinese_value_field_name(field_name: str) -> str:
    return VALUE_FIELD_LABEL_MAP.get(field_name, field_name)


def _to_wide_column_name(
    element_name: str,
    value_field_name: str,
    value_index: int = 1,
    value_count: int = 1,
) -> str:
    zh_field_name = _to_chinese_value_field_name(value_field_name)

    if not zh_field_name or zh_field_name == "值":
        column_name = element_name
    elif zh_field_name == element_name:
        column_name = element_name
    else:
        column_name = f"{element_name}_{zh_field_name}"

    if value_count > 1:
        column_name = f"{column_name}_{value_index}"

    return column_name


def _flatten_element_value_rows(
    element_values: List[Any],
    base_row: Dict[str, Any],
) -> List[Dict[str, str]]:
    rows: List[Dict[str, str]] = []

    for idx, ev in enumerate(element_values, start=1):
        if not isinstance(ev, dict):
            row = dict(base_row)
            row.update(
                {
                    "值序號": str(idx),
                    "值欄位": "值",
                    "值內容": _normalize_scalar_value(ev),
                    "測量單位": "",
                }
            )
            rows.append(row)
            continue

        unit = _normalize_scalar_value(ev.get("Measures"))
        value_keys = [k for k in ev.keys() if k != "Measures" and ev.get(k) is not None]

        if not value_keys:
            row = dict(base_row)
            row.update(
                {
                    "值序號": str(idx),
                    "值欄位": "測量單位",
                    "值內容": unit,
                    "測量單位": "",
                }
            )
            rows.append(row)
            continue

        for key in value_keys:
            row = dict(base_row)
            row.update(
                {
                    "值序號": str(idx),
                    "值欄位": _to_chinese_value_field_name(key),
                    "值內容": _normalize_scalar_value(ev.get(key)),
                    "測量單位": unit,
                }
            )
            rows.append(row)

    return rows


def build_cwa_raw_csv_rows(
    dataset_id: str,
    dataset_label: str,
    data: Dict[str, Any],
    city: str,
    townships: List[str],
) -> List[Dict[str, str]]:
    locations_list = _ensure_records_locations(data)
    city_blk = _find_city_block(locations_list, city)
    locs = city_blk.get("Location") or []
    target_towns = set(townships or [])

    rows: List[Dict[str, str]] = []

    for loc in locs:
        town = loc.get("LocationName") or ""
        if target_towns and town not in target_towns:
            continue

        for element in loc.get("WeatherElement") or []:
            element_name = element.get("ElementName") or "未命名天氣要素"
            time_items = element.get("Time") or []

            for time_item in time_items:
                base_row = {
                    "資料集代碼": dataset_id,
                    "資料集說明": dataset_label,
                    "縣市": city_blk.get("LocationsName") or city,
                    "鄉鎮市區": town,
                    "天氣要素": element_name,
                    "開始時間": _normalize_scalar_value(time_item.get("StartTime")),
                    "結束時間": _normalize_scalar_value(time_item.get("EndTime")),
                    "資料時間": _normalize_scalar_value(time_item.get("DataTime")),
                    "值序號": "",
                    "值欄位": "",
                    "值內容": "",
                    "測量單位": "",
                }

                element_values = time_item.get("ElementValue") or []
                if element_values:
                    rows.extend(_flatten_element_value_rows(element_values, base_row))
                else:
                    rows.append(base_row)

    return rows


def export_cwa_raw_csv(output_path: Path, rows: List[Dict[str, str]]) -> None:
    with output_path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_FIELDNAMES)
        writer.writeheader()
        writer.writerows(rows)
    logger.info(f"原始資料 CSV 已生成：{output_path}")


def build_cwa_raw_wide_rows(
    dataset_id: str,
    dataset_label: str,
    data: Dict[str, Any],
    city: str,
    townships: List[str],
) -> Tuple[List[Dict[str, str]], List[str]]:
    locations_list = _ensure_records_locations(data)
    city_blk = _find_city_block(locations_list, city)
    locs = city_blk.get("Location") or []
    target_towns = set(townships or [])

    rows_by_key: Dict[Tuple[str, str, str, str], Dict[str, str]] = {}
    dynamic_fieldnames: List[str] = []
    dynamic_seen = set()

    def ensure_dynamic_field(field_name: str) -> None:
        if field_name not in dynamic_seen:
            dynamic_seen.add(field_name)
            dynamic_fieldnames.append(field_name)

    for loc in locs:
        town = loc.get("LocationName") or ""
        if target_towns and town not in target_towns:
            continue

        for element in loc.get("WeatherElement") or []:
            element_name = element.get("ElementName") or "未命名天氣要素"
            time_items = element.get("Time") or []

            for time_item in time_items:
                start_time = _normalize_scalar_value(time_item.get("StartTime"))
                end_time = _normalize_scalar_value(time_item.get("EndTime"))
                data_time = _normalize_scalar_value(time_item.get("DataTime"))
                key = (town, start_time, end_time, data_time)

                row = rows_by_key.setdefault(
                    key,
                    {
                        "資料集代碼": dataset_id,
                        "資料集說明": dataset_label,
                        "縣市": city_blk.get("LocationsName") or city,
                        "鄉鎮市區": town,
                        "開始時間": start_time,
                        "結束時間": end_time,
                        "資料時間": data_time,
                    },
                )

                element_values = time_item.get("ElementValue") or []
                if not element_values:
                    column_name = element_name
                    ensure_dynamic_field(column_name)
                    row[column_name] = ""
                    continue

                value_count = len(element_values)
                for idx, ev in enumerate(element_values, start=1):
                    if not isinstance(ev, dict):
                        column_name = _to_wide_column_name(element_name, "值", idx, value_count)
                        ensure_dynamic_field(column_name)
                        row[column_name] = _normalize_scalar_value(ev)
                        continue

                    value_keys = [k for k in ev.keys() if k != "Measures" and ev.get(k) is not None]
                    if not value_keys:
                        column_name = _to_wide_column_name(element_name, "值", idx, value_count)
                        ensure_dynamic_field(column_name)
                        row[column_name] = ""
                        continue

                    for value_key in value_keys:
                        column_name = _to_wide_column_name(element_name, value_key, idx, value_count)
                        ensure_dynamic_field(column_name)
                        row[column_name] = _normalize_scalar_value(ev.get(value_key))

    sorted_rows = sorted(
        rows_by_key.values(),
        key=lambda r: (
            r.get("鄉鎮市區", ""),
            r.get("開始時間", ""),
            r.get("資料時間", ""),
            r.get("結束時間", ""),
        ),
    )
    return sorted_rows, WIDE_BASE_FIELDNAMES + dynamic_fieldnames


def export_cwa_raw_wide_csv(
    output_path: Path,
    rows: List[Dict[str, str]],
    fieldnames: List[str],
) -> None:
    with output_path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    logger.info(f"原始資料寬表 CSV 已生成：{output_path}")


OM_DAILY_FIELDNAMES = [
    "鄉鎮市區", "日期", "天氣", "最高溫_°C", "最低溫_°C",
    "體感_白天_°C", "體感_夜間_°C", "降雨機率_%", "最大風速_km/h",
    "短波輻射_MJ/m2", "紫外線指數", "露點_°C", "雲量_%",
    "地表溫度_°C", "陰影係數", "估算MRT_°C", "描述",
]


def export_open_meteo_csv(
    output_path: Path,
    weekly_by_town: Dict[str, List["DailyForecast"]],
) -> None:
    rows: List[Dict[str, str]] = []
    for town, forecasts in weekly_by_town.items():
        for f in forecasts:
            rows.append({
                "鄉鎮市區": town,
                "日期": f.d.isoformat(),
                "天氣": f.condition or "",
                "最高溫_°C": f"{f.tmax:.1f}" if f.tmax is not None else "",
                "最低溫_°C": f"{f.tmin:.1f}" if f.tmin is not None else "",
                "體感_白天_°C": f"{f.feel_day:.1f}" if f.feel_day is not None else "",
                "體感_夜間_°C": f"{f.feel_night:.1f}" if f.feel_night is not None else "",
                "降雨機率_%": str(f.pop) if f.pop is not None else "",
                "最大風速_km/h": f"{f.wind_kmh:.1f}" if f.wind_kmh is not None else "",
                "短波輻射_MJ/m2": f"{f.solar_radiation_mj:.1f}" if f.solar_radiation_mj is not None else "",
                "紫外線指數": f"{f.uv_index:.0f}" if f.uv_index is not None else "",
                "露點_°C": f"{f.dew_point:.1f}" if f.dew_point is not None else "",
                "雲量_%": f"{f.cloud_cover:.0f}" if f.cloud_cover is not None else "",
                "地表溫度_°C": f"{f.surface_temp:.1f}" if f.surface_temp is not None else "",
                "陰影係數": f"{f.shade_factor:.2f}" if f.shade_factor is not None else "",
                "估算MRT_°C": f"{f.mrt:.1f}" if f.mrt is not None else "",
                "描述": f.desc or "",
            })
    with output_path.open("w", encoding="utf-8-sig", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=OM_DAILY_FIELDNAMES)
        writer.writeheader()
        writer.writerows(rows)
    logger.info(f"Open-Meteo 資料 CSV 已生成：{output_path}")


# ==========================================
# 週報（F-D0047-071）彙整為「每日」
# ==========================================

def build_weekly_daily_forecast(
    data_071: Dict[str, Any],
    city: str,
    townships: List[str],
) -> Dict[str, List[DailyForecast]]:
    """
    回傳：{ township_name: [DailyForecast, ...] }
    071 為逐 12 小時；本函數彙整成每日資訊。
    """
    locations_list = _ensure_records_locations(data_071)
    city_blk = _find_city_block(locations_list, city)
    locs = city_blk.get("Location") or []

    target = {t: [] for t in townships}

    for loc in locs:
        name = loc.get("LocationName")
        if name not in target:
            continue

        idx = _index_weather_elements(loc)

        # 可能的 ElementName（以你先前 fields 為準）
        # - 天氣現象：Weather / 或 ElementValue 內 Weather
        # - 最高溫：MaxTemperature
        # - 最低溫：MinTemperature
        # - 最高體感：MaxApparentTemperature
        # - 最低體感：MinApparentTemperature
        # - 降雨機率：ProbabilityOfPrecipitation
        # - 平均露點：DewPoint
        # - 相對濕度：RelativeHumidity
        # - 風速：WindSpeed
        # - 紫外線指數：UVIndex
        # - 綜合描述：WeatherDescription

        def collect_series(element_name: str) -> List[Dict[str, Any]]:
            e = idx.get(element_name)
            return (e.get("Time") or []) if e else []

        wx_series = collect_series("天氣現象") or collect_series("Weather")
        tmax_series = collect_series("最高溫度") or collect_series("MaxTemperature")
        tmin_series = collect_series("最低溫度") or collect_series("MinTemperature")
        atmax_series = collect_series("最高體感溫度") or collect_series("MaxApparentTemperature")
        atmin_series = collect_series("最低體感溫度") or collect_series("MinApparentTemperature")
        pop_series = collect_series("12小時降雨機率") or collect_series("ProbabilityOfPrecipitation")
        dew_series = collect_series("平均露點溫度") or collect_series("DewPoint")
        rh_series = collect_series("平均相對濕度") or collect_series("RelativeHumidity")
        wind_series = collect_series("風速") or collect_series("WindSpeed")
        uv_series = collect_series("紫外線指數") or collect_series("UVIndex")
        desc_series = collect_series("天氣預報綜合描述") or collect_series("WeatherDescription")

        # 以 StartTime 作為分桶鍵（12 小時一筆）
        day_bucket: Dict[date, Dict[str, Any]] = {}

        def bucket_by_date(series: List[Dict[str, Any]], kind: str):
            for it in series:
                st = it.get("StartTime") or it.get("DataTime")
                if not st:
                    continue
                dt = _parse_dt(st)
                d0 = dt.date()
                b = day_bucket.setdefault(d0, {"wx": [], "tmax": [], "tmin": [], "atmax": [], "atmin": [], "pop": [], "dew": [], "rh": [], "wind": [], "uv": [], "desc": []})
                b[kind].append(it)

        bucket_by_date(wx_series, "wx")
        bucket_by_date(tmax_series, "tmax")
        bucket_by_date(tmin_series, "tmin")
        bucket_by_date(atmax_series, "atmax")
        bucket_by_date(atmin_series, "atmin")
        bucket_by_date(pop_series, "pop")
        bucket_by_date(dew_series, "dew")
        bucket_by_date(rh_series, "rh")
        bucket_by_date(wind_series, "wind")
        bucket_by_date(uv_series, "uv")
        bucket_by_date(desc_series, "desc")

        # 依日期排序
        days = sorted(day_bucket.keys())
        out: List[DailyForecast] = []

        for d0 in days[:7]:
            b = day_bucket[d0]

            # 天氣：選當日第一筆 Weather
            condition = None
            weather_code = None
            if b["wx"]:
                ev = (b["wx"][0].get("ElementValue") or [{}])[0]
                condition = ev.get("Weather") or ev.get("value") or ev.get("Wx") or None
                weather_code = parse_weather_code(ev.get("WeatherCode", ev.get("WxCode")))
            condition = condition or "—"

            # 最高/最低溫：取當日所有值的 max/min
            def extract_float(items: List[Dict[str, Any]], key: str) -> List[float]:
                vals = []
                for it in items:
                    ev = (it.get("ElementValue") or [{}])[0]
                    v = ev.get(key)
                    if v is None:
                        continue
                    try:
                        vals.append(float(v))
                    except Exception:
                        continue
                return vals

            tmax_vals = extract_float(b["tmax"], "MaxTemperature") or extract_float(b["tmax"], "Temperature")
            tmin_vals = extract_float(b["tmin"], "MinTemperature") or extract_float(b["tmin"], "Temperature")
            atmax_vals = extract_float(b["atmax"], "MaxApparentTemperature") or extract_float(b["atmax"], "ApparentTemperature")
            atmin_vals = extract_float(b["atmin"], "MinApparentTemperature") or extract_float(b["atmin"], "ApparentTemperature")
            dew_vals = extract_float(b["dew"], "DewPoint")

            # 降雨機率：取最大
            pop_vals = []
            for it in b["pop"]:
                ev = (it.get("ElementValue") or [{}])[0]
                v = ev.get("ProbabilityOfPrecipitation")
                if v is None:
                    continue
                try:
                    pop_vals.append(int(float(v)))
                except Exception:
                    continue

            # 濕度：取平均
            rh_vals = []
            for it in b["rh"]:
                ev = (it.get("ElementValue") or [{}])[0]
                v = ev.get("RelativeHumidity")
                if v is None:
                    continue
                try:
                    rh_vals.append(float(v))
                except Exception:
                    continue

            # 風速：取最大，CWA 鄉鎮預報風速為 m/s，轉成 km/h
            wind_vals = []
            for it in b["wind"]:
                ev = (it.get("ElementValue") or [{}])[0]
                v = ev.get("WindSpeed")
                if v is None:
                    continue
                try:
                    wind_vals.append(float(v) * 3.6)
                except Exception:
                    continue

            # 紫外線：取最大
            uv_vals = []
            for it in b["uv"]:
                ev = (it.get("ElementValue") or [{}])[0]
                v = ev.get("UVIndex")
                if v is None:
                    continue
                try:
                    uv_vals.append(float(v))
                except Exception:
                    continue

            # 描述：選當日第一筆
            desc = None
            if b["desc"]:
                ev = (b["desc"][0].get("ElementValue") or [{}])[0]
                desc = ev.get("WeatherDescription") or ev.get("value")

            cwa_tmax = max(tmax_vals) if tmax_vals else None
            cwa_pop = max(pop_vals) if pop_vals else None
            cwa_uv = max(uv_vals) if uv_vals else None
            cwa_shade_factor = _estimate_shade_factor(None, cwa_pop)
            cwa_mrt = _estimate_mrt(cwa_tmax, None, cwa_uv, cwa_pop, None, cwa_shade_factor, None)

            out.append(
                DailyForecast(
                    d=d0,
                    condition=condition,
                    tmax=cwa_tmax,
                    tmin=min(tmin_vals) if tmin_vals else None,
                    feel_day=max(atmax_vals) if atmax_vals else None,
                    feel_night=min(atmin_vals) if atmin_vals else None,
                    pop=cwa_pop,
                    humidity=float(np.mean(rh_vals)) if rh_vals else None,
                    wind_kmh=max(wind_vals) if wind_vals else None,
                    solar_radiation_mj=None,
                    uv_index=cwa_uv,
                    dew_point=float(np.mean(dew_vals)) if dew_vals else None,
                    cloud_cover=None,
                    surface_temp=None,
                    shade_factor=cwa_shade_factor,
                    mrt=cwa_mrt,
                    desc=desc,
                    cwa_weather_code=weather_code,
                )
            )

        target[name] = out

    return target


# ==========================================
# 近三天（F-D0047-069）用於「今日概況/風力提醒」
# ==========================================

@dataclass
class ShortTermSnapshot:
    today_desc: Optional[str]
    wind_warning: Optional[str]


def build_today_snapshot_and_wind_warning(
    data_069: Dict[str, Any],
    city: str,
    townships: List[str],
) -> Dict[str, ShortTermSnapshot]:
    """
    回傳每個鄉鎮：
    - today_desc：取「天氣預報綜合描述」中，最接近現在的一個 3 小時區間文字
    - wind_warning：取未來 24 小時最大風速（m/s -> km/h）作為警示依據
    """
    now = datetime.now()
    locations_list = _ensure_records_locations(data_069)
    city_blk = _find_city_block(locations_list, city)
    locs = city_blk.get("Location") or []

    out: Dict[str, ShortTermSnapshot] = {}

    for loc in locs:
        name = loc.get("LocationName")
        if name not in townships:
            continue

        idx = _index_weather_elements(loc)

        # 風速（3小時）
        wind_series = (idx.get("風速") or idx.get("WindSpeed") or {}).get("Time") or []
        # 綜合描述（3小時）
        desc_series = (idx.get("天氣預報綜合描述") or idx.get("WeatherDescription") or {}).get("Time") or []

        # 1) today_desc：找離 now 最近的 StartTime
        best_desc = None
        best_dt_diff = None
        for it in desc_series:
            st = it.get("StartTime") or it.get("DataTime")
            if not st:
                continue
            dt0 = _parse_dt(st)
            diff = abs((dt0 - now).total_seconds())
            if best_dt_diff is None or diff < best_dt_diff:
                ev = (it.get("ElementValue") or [{}])[0]
                best_desc = ev.get("WeatherDescription") or ev.get("value")
                best_dt_diff = diff

        # 2) wind_warning：未來 24 小時最大風速
        max_wind_ms = None
        horizon = now + timedelta(hours=24)
        for it in wind_series:
            st = it.get("DataTime") or it.get("StartTime")
            if not st:
                continue
            dt0 = _parse_dt(st)
            if dt0 < now or dt0 > horizon:
                continue
            ev = (it.get("ElementValue") or [{}])[0]
            ws = ev.get("WindSpeed")
            if ws is None:
                continue
            try:
                ws_ms = float(ws)
            except Exception:
                continue
            if max_wind_ms is None or ws_ms > max_wind_ms:
                max_wind_ms = ws_ms

        wind_warning = None
        if max_wind_ms is not None:
            wind_kmh = max_wind_ms * 3.6
            wind_warning = WindWarningSystem.get_warning(wind_kmh) or None

        out[name] = ShortTermSnapshot(today_desc=best_desc, wind_warning=wind_warning)

    return out


def build_open_meteo_weekly_daily_forecast(data: Dict[str, Any]) -> List[DailyForecast]:
    daily = data.get("daily") or {}
    hourly = data.get("hourly") or {}
    times = daily.get("time") or []
    weather_codes = daily.get("weather_code") or []
    tmax = daily.get("temperature_2m_max") or []
    tmin = daily.get("temperature_2m_min") or []
    feel_max = daily.get("apparent_temperature_max") or []
    feel_min = daily.get("apparent_temperature_min") or []
    pop_max = daily.get("precipitation_probability_max") or []
    wind_max = daily.get("wind_speed_10m_max") or []
    solar_radiation = daily.get("shortwave_radiation_sum") or []
    uv_max = daily.get("uv_index_max") or []
    hourly_by_date = _aggregate_open_meteo_hourly_by_date(hourly)

    out: List[DailyForecast] = []
    for i, day_str in enumerate(times[:FORECAST_DAYS]):
        d0 = datetime.fromisoformat(day_str).date()
        code = parse_weather_code(weather_codes[i]) if i < len(weather_codes) else None
        pop = pop_max[i] if i < len(pop_max) else None
        wind = wind_max[i] if i < len(wind_max) else None
        solar = solar_radiation[i] if i < len(solar_radiation) else None
        uv = uv_max[i] if i < len(uv_max) else None
        hourly_stats = hourly_by_date.get(d0, {})
        om_tmax = float(tmax[i]) if i < len(tmax) and tmax[i] is not None else None
        om_pop = int(round(float(pop))) if pop is not None else None
        om_solar = float(solar) if solar is not None else None
        om_uv = float(uv) if uv is not None else None
        om_cloud = hourly_stats.get("cloud_cover")
        om_surface = hourly_stats.get("surface_temp")
        om_shade_factor = _estimate_shade_factor(om_cloud, om_pop)
        om_mrt = _estimate_mrt(om_tmax, om_solar, om_uv, om_pop, om_cloud, om_shade_factor, om_surface)
        out.append(
            DailyForecast(
                d=d0,
                condition=open_meteo_description(code),
                tmax=om_tmax,
                tmin=float(tmin[i]) if i < len(tmin) and tmin[i] is not None else None,
                feel_day=float(feel_max[i]) if i < len(feel_max) and feel_max[i] is not None else None,
                feel_night=float(feel_min[i]) if i < len(feel_min) and feel_min[i] is not None else None,
                pop=om_pop,
                humidity=None,
                wind_kmh=float(wind) if wind is not None else None,
                solar_radiation_mj=om_solar,
                uv_index=om_uv,
                dew_point=hourly_stats.get("dew_point"),
                cloud_cover=om_cloud,
                surface_temp=om_surface,
                shade_factor=om_shade_factor,
                mrt=om_mrt,
                desc=_describe_open_meteo_day(
                    code,
                    om_pop,
                    float(wind) if wind is not None else None,
                ),
                open_meteo_weather_code=code,
            )
        )
    return out


def _aggregate_open_meteo_hourly_by_date(hourly: Dict[str, Any]) -> Dict[date, Dict[str, Optional[float]]]:
    times = hourly.get("time") or []
    dew_points = hourly.get("dew_point_2m") or []
    cloud_covers = hourly.get("cloud_cover") or []
    surface_temps = hourly.get("soil_temperature_0cm") or []

    buckets: Dict[date, Dict[str, List[float]]] = {}
    for i, ts in enumerate(times):
        try:
            dt0 = datetime.fromisoformat(ts)
        except Exception:
            continue

        b = buckets.setdefault(dt0.date(), {"dew": [], "cloud": [], "surface": []})

        if i < len(dew_points) and dew_points[i] is not None:
            b["dew"].append(float(dew_points[i]))
        if i < len(cloud_covers) and cloud_covers[i] is not None:
            b["cloud"].append(float(cloud_covers[i]))
        if 8 <= dt0.hour <= 17 and i < len(surface_temps) and surface_temps[i] is not None:
            b["surface"].append(float(surface_temps[i]))

    out: Dict[date, Dict[str, Optional[float]]] = {}
    for d0, b in buckets.items():
        out[d0] = {
            "dew_point": float(np.mean(b["dew"])) if b["dew"] else None,
            "cloud_cover": float(np.mean(b["cloud"])) if b["cloud"] else None,
            "surface_temp": max(b["surface"]) if b["surface"] else None,
        }
    return out


def build_open_meteo_snapshot(data: Dict[str, Any]) -> ShortTermSnapshot:
    hourly = data.get("hourly") or {}
    times = hourly.get("time") or []
    weather_codes = hourly.get("weather_code") or []
    wind_speeds = hourly.get("wind_speed_10m") or []
    now = datetime.now()
    horizon = now + timedelta(hours=24)

    best_desc = None
    best_dt_diff = None
    max_wind_kmh = None

    for i, ts in enumerate(times):
        try:
            dt0 = datetime.fromisoformat(ts)
        except Exception:
            continue

        code = parse_weather_code(weather_codes[i]) if i < len(weather_codes) else None
        wind = wind_speeds[i] if i < len(wind_speeds) else None

        diff = abs((dt0 - now).total_seconds())
        if best_dt_diff is None or diff < best_dt_diff:
            description = open_meteo_description(code)
            best_desc = None if description == "—" else description
            best_dt_diff = diff

        if now <= dt0 <= horizon and wind is not None:
            wind_kmh = float(wind)
            if max_wind_kmh is None or wind_kmh > max_wind_kmh:
                max_wind_kmh = wind_kmh

    wind_warning = WindWarningSystem.get_warning(max_wind_kmh) if max_wind_kmh is not None else None
    return ShortTermSnapshot(today_desc=best_desc, wind_warning=wind_warning or None)


# ==========================================
# CWA + Open-Meteo 資料合併
# ==========================================

def _forecast_lead_days(d0: date) -> int:
    return max(0, (d0 - date.today()).days)


def _cwa_weight_for_day(d0: date) -> float:
    lead_days = _forecast_lead_days(d0)
    if lead_days <= 2:
        return 0.68
    if lead_days <= 4:
        return 0.60
    return 0.55


def _weighted_optional(
    cwa_value: Optional[float],
    om_value: Optional[float],
    cwa_weight: float,
) -> Optional[float]:
    if cwa_value is not None and om_value is not None:
        return (float(cwa_value) * cwa_weight) + (float(om_value) * (1.0 - cwa_weight))
    return cwa_value if cwa_value is not None else om_value


def _weighted_pop(cwa_pop: Optional[int], om_pop: Optional[int], cwa_weight: float) -> Optional[int]:
    if cwa_pop is None:
        return om_pop
    if om_pop is None:
        return cwa_pop

    cwa_val = float(cwa_pop)
    om_val = float(om_pop)
    weighted = (cwa_val * cwa_weight) + (om_val * (1.0 - cwa_weight))
    high = max(cwa_val, om_val)
    low = min(cwa_val, om_val)

    if high >= 70 and high - low >= 30:
        weighted = max(weighted, high - 10)
    elif high >= 40 and low >= 40:
        weighted = max(weighted, high)

    return int(round(min(100.0, max(0.0, weighted))))


def _water_vapor_pressure_hpa(temp_c: float, humidity: float) -> float:
    saturation_hpa = 6.105 * math.exp((17.27 * temp_c) / (237.7 + temp_c))
    return saturation_hpa * min(100.0, max(0.0, humidity)) / 100.0


def _steadman_apparent_temperature(temp_c: float, humidity: float, wind_kmh: Optional[float]) -> float:
    wind_ms = max(0.1, float(wind_kmh) / 3.6) if wind_kmh is not None else 1.0
    vapor_pressure = _water_vapor_pressure_hpa(temp_c, humidity)
    return temp_c + (0.33 * vapor_pressure) - (0.70 * wind_ms) - 4.0


def _wind_chill_celsius(temp_c: float, wind_kmh: float) -> float:
    return (
        13.12
        + 0.6215 * temp_c
        - 11.37 * (wind_kmh ** 0.16)
        + 0.3965 * temp_c * (wind_kmh ** 0.16)
    )


def _relative_humidity_from_dew_point(temp_c: float, dew_point_c: float) -> float:
    temp_vapor = math.exp((17.625 * temp_c) / (243.04 + temp_c))
    dew_vapor = math.exp((17.625 * dew_point_c) / (243.04 + dew_point_c))
    return min(100.0, max(0.0, 100.0 * dew_vapor / temp_vapor))


def _estimate_shade_factor(cloud_cover: Optional[float], rain_probability: Optional[int]) -> float:
    shade_factor = 1.0
    if cloud_cover is not None:
        shade_factor -= min(0.65, max(0.0, float(cloud_cover)) / 140.0)
    if rain_probability is not None:
        shade_factor -= min(0.25, max(0.0, float(rain_probability) - 30.0) / 220.0)
    return min(1.0, max(0.15, shade_factor))


def _estimate_mrt(
    temp_c: Optional[float],
    solar_radiation_mj: Optional[float],
    uv_index: Optional[float],
    rain_probability: Optional[int],
    cloud_cover: Optional[float],
    shade_factor: Optional[float],
    surface_temp: Optional[float],
) -> Optional[float]:
    if temp_c is None:
        return None

    radiant = _solar_exposure_adjustment(
        solar_radiation_mj,
        uv_index,
        rain_probability,
        cloud_cover,
        shade_factor,
    )
    surface_radiant = 0.0
    if surface_temp is not None:
        surface_radiant = max(0.0, float(surface_temp) - float(temp_c)) * 0.10
    return float(temp_c) + radiant + surface_radiant


def _physics_apparent_temperature(
    temp_c: Optional[float],
    humidity: Optional[float],
    wind_kmh: Optional[float],
    dew_point: Optional[float] = None,
    solar_radiation_mj: Optional[float] = None,
    uv_index: Optional[float] = None,
    rain_probability: Optional[int] = None,
    cloud_cover: Optional[float] = None,
    surface_temp: Optional[float] = None,
    shade_factor: Optional[float] = None,
    mrt: Optional[float] = None,
    include_solar: bool = False,
) -> Optional[float]:
    if temp_c is None:
        return None

    temp = float(temp_c)
    humidity_val = float(humidity) if humidity is not None else None
    if humidity_val is None and dew_point is not None:
        humidity_val = _relative_humidity_from_dew_point(temp, float(dew_point))
    wind = float(wind_kmh) if wind_kmh is not None else None
    radiant_adjustment = 0.0
    if include_solar:
        if mrt is not None:
            radiant_adjustment = max(0.0, float(mrt) - temp) * 0.18
        else:
            radiant_adjustment = _solar_exposure_adjustment(
                solar_radiation_mj,
                uv_index,
                rain_probability,
                cloud_cover,
                shade_factor,
            )
            if surface_temp is not None:
                radiant_adjustment += max(0.0, float(surface_temp) - temp) * 0.03
        radiant_adjustment = min(2.0, radiant_adjustment)

    if humidity_val is not None and temp >= 24.0:
        apparent = _steadman_apparent_temperature(temp, humidity_val, wind)
        if include_solar:
            apparent += radiant_adjustment
        return apparent

    if wind is not None and temp <= 10.0 and wind >= 4.8:
        apparent = _wind_chill_celsius(temp, wind)
        if include_solar:
            apparent += radiant_adjustment * 0.4
        return apparent

    apparent = temp
    if wind is not None and temp < 24.0:
        apparent -= min(2.0, max(0.0, wind - 10.0) * 0.05)
    if include_solar:
        apparent += radiant_adjustment
    return apparent


def _solar_exposure_adjustment(
    solar_radiation_mj: Optional[float],
    uv_index: Optional[float],
    rain_probability: Optional[int],
    cloud_cover: Optional[float] = None,
    shade_factor: Optional[float] = None,
) -> float:
    solar_score = 0.0
    if solar_radiation_mj is not None:
        solar_score = max(solar_score, min(1.0, max(0.0, (float(solar_radiation_mj) - 8.0) / 14.0)))
    if uv_index is not None:
        solar_score = max(solar_score, min(1.0, max(0.0, float(uv_index) / 11.0)))

    if rain_probability is not None:
        cloud_factor = 1.0 - min(0.55, max(0.0, (float(rain_probability) - 30.0) / 100.0))
        solar_score *= cloud_factor
    if cloud_cover is not None:
        solar_score *= 1.0 - min(0.65, max(0.0, float(cloud_cover)) / 140.0)
    if shade_factor is not None:
        solar_score *= min(1.0, max(0.0, float(shade_factor)))

    return min(2.0, solar_score * 2.0)


def _weighted_feel_temperature(
    cwa_feel: Optional[float],
    om_feel: Optional[float],
    temp_c: Optional[float],
    humidity: Optional[float],
    wind_kmh: Optional[float],
    dew_point: Optional[float],
    solar_radiation_mj: Optional[float],
    uv_index: Optional[float],
    rain_probability: Optional[int],
    cloud_cover: Optional[float],
    surface_temp: Optional[float],
    shade_factor: Optional[float],
    mrt: Optional[float],
    cwa_weight: float,
    include_solar: bool = False,
) -> Optional[float]:
    source_feel = _weighted_optional(cwa_feel, om_feel, cwa_weight)
    physics_feel = _physics_apparent_temperature(
        temp_c,
        humidity,
        wind_kmh,
        dew_point=dew_point,
        solar_radiation_mj=solar_radiation_mj,
        uv_index=uv_index,
        rain_probability=rain_probability,
        cloud_cover=cloud_cover,
        surface_temp=surface_temp,
        shade_factor=shade_factor,
        mrt=mrt,
        include_solar=include_solar,
    )

    if source_feel is None:
        return physics_feel
    if physics_feel is None:
        return source_feel

    physics_weight = 0.68
    if humidity is not None or dew_point is not None:
        physics_weight += 0.06
    if wind_kmh is not None:
        physics_weight += 0.04
    if include_solar and (solar_radiation_mj is not None or uv_index is not None):
        physics_weight += 0.05
    if include_solar and (cloud_cover is not None or surface_temp is not None or mrt is not None):
        physics_weight += 0.04
    physics_weight = min(0.87, physics_weight)

    return (float(source_feel) * (1.0 - physics_weight)) + (float(physics_feel) * physics_weight)


def merge_daily_forecast(cwa: DailyForecast, om: DailyForecast) -> DailyForecast:
    """
    合併單日 CWA 與 Open-Meteo 預報：
    - 溫度 / 體感：依預報天數加權（近程較信 CWA，遠程稍提高 Open-Meteo）
    - 降雨機率：加權後做保守修正，避免漏報明顯降雨風險
    - 天氣描述 / 文字：優先保留 CWA（有中文本地描述）
    - 濕度：僅 CWA 提供，直接沿用
    """
    use_cwa_weather = bool(cwa.condition and cwa.condition.strip() not in ("", "-", "—"))
    condition = cwa.condition if use_cwa_weather else om.condition
    cwa_weight = _cwa_weight_for_day(cwa.d)
    pop = _weighted_pop(cwa.pop, om.pop, cwa_weight)
    tmax = _weighted_optional(cwa.tmax, om.tmax, cwa_weight)
    tmin = _weighted_optional(cwa.tmin, om.tmin, cwa_weight)
    humidity = cwa.humidity
    wind_kmh = _weighted_optional(cwa.wind_kmh, om.wind_kmh, cwa_weight)
    solar_radiation_mj = _weighted_optional(cwa.solar_radiation_mj, om.solar_radiation_mj, cwa_weight)
    uv_index = cwa.uv_index if cwa.uv_index is not None else om.uv_index
    dew_point = _weighted_optional(cwa.dew_point, om.dew_point, cwa_weight)
    cloud_cover = _weighted_optional(cwa.cloud_cover, om.cloud_cover, cwa_weight)
    surface_temp = _weighted_optional(cwa.surface_temp, om.surface_temp, cwa_weight)
    shade_factor = _estimate_shade_factor(cloud_cover, pop)
    mrt = _estimate_mrt(tmax, solar_radiation_mj, uv_index, pop, cloud_cover, shade_factor, surface_temp)

    return DailyForecast(
        d=cwa.d,
        condition=condition,
        tmax=tmax,
        tmin=tmin,
        feel_day=_weighted_feel_temperature(
            cwa.feel_day,
            om.feel_day,
            tmax,
            humidity,
            wind_kmh,
            dew_point,
            solar_radiation_mj,
            uv_index,
            pop,
            cloud_cover,
            surface_temp,
            shade_factor,
            mrt,
            cwa_weight,
            include_solar=True,
        ),
        feel_night=_weighted_feel_temperature(
            cwa.feel_night,
            om.feel_night,
            tmin,
            humidity,
            wind_kmh,
            dew_point,
            solar_radiation_mj,
            uv_index,
            pop,
            cloud_cover,
            surface_temp,
            shade_factor,
            mrt,
            cwa_weight,
            include_solar=False,
        ),
        pop=pop,
        humidity=humidity,
        wind_kmh=wind_kmh,
        solar_radiation_mj=solar_radiation_mj,
        uv_index=uv_index,
        dew_point=dew_point,
        cloud_cover=cloud_cover,
        surface_temp=surface_temp,
        shade_factor=shade_factor,
        mrt=mrt,
        desc=cwa.desc,
        cwa_weather_code=cwa.cwa_weather_code if use_cwa_weather else None,
        open_meteo_weather_code=om.open_meteo_weather_code,
    )


def merge_daily_forecasts(
    cwa_list: List[DailyForecast],
    om_list: List[DailyForecast],
) -> List[DailyForecast]:
    """依日期對齊，逐日合併 CWA 與 Open-Meteo 預報列表。"""
    cwa_by_date = {f.d: f for f in cwa_list}
    om_by_date = {f.d: f for f in om_list}
    dates = sorted(cwa_by_date.keys() | om_by_date.keys())[:FORECAST_DAYS]
    merged = []
    for day in dates:
        cwa = cwa_by_date.get(day)
        om = om_by_date.get(day)
        if cwa is not None and om is not None:
            merged.append(merge_daily_forecast(cwa, om))
        elif cwa is not None:
            merged.append(cwa)
        elif om is not None:
            merged.append(om)
    return merged


def merge_snapshots(cwa_snap: ShortTermSnapshot, om_snap: ShortTermSnapshot) -> ShortTermSnapshot:
    """
    合併今日快照：
    - 描述：優先 CWA（本地文字）
    - 風力警示：取兩者都有時較嚴的那個
    """
    desc = cwa_snap.today_desc or om_snap.today_desc
    warning = cwa_snap.wind_warning or om_snap.wind_warning
    return ShortTermSnapshot(today_desc=desc, wind_warning=warning)


# ==========================================
# 主流程
# ==========================================

def main() -> None:
    logger.info("=" * 60)
    logger.info("CWA 天氣預報系統啟動")
    logger.info("=" * 60)

    cfg = Config.load_from_yaml(CONFIG_PATH)

    env_settings = load_cwa_env_settings(ENV_PATH)
    api_key = env_settings.get("CWA_AUTHORIZATION", "").strip()
    if not api_key:
        raise ValueError(f"授權碼內容無值：{ENV_PATH}")

    skip_ssl_verify = _parse_bool_env_value(env_settings.get("CWA_SKIP_SSL_VERIFY"), default=False)
    if skip_ssl_verify:
        logger.warning("已啟用 CWA_SKIP_SSL_VERIFY，將直接跳過 CWA HTTPS 憑證驗證")

    client = CWAClient(api_key, skip_ssl_verify=skip_ssl_verify)
    open_meteo_client = OpenMeteoClient()

    def fetch_dataset_with_cache(dataset_id: str, params: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        try:
            data = client.get(dataset_id, params=params)
            save_dataset_cache(dataset_id, data)
            return data
        except requests.exceptions.RequestException as exc:
            logger.error("取得 %s 失敗：%s", dataset_id, exc)
            cached = load_dataset_cache(dataset_id)
            if cached is not None:
                return cached
            return None

    def fetch_open_meteo_by_town() -> Tuple[Dict[str, List[DailyForecast]], Dict[str, ShortTermSnapshot]]:
        weekly: Dict[str, List[DailyForecast]] = {}
        snapshots: Dict[str, ShortTermSnapshot] = {}

        for town in cfg.townships:
            coord = cfg.open_meteo_coords.get(town) if cfg.open_meteo_coords else None
            if not coord:
                logger.warning("找不到 %s 的 Open-Meteo 座標設定，略過", town)
                continue

            latitude = coord.get("latitude")
            longitude = coord.get("longitude")
            if latitude is None or longitude is None:
                logger.warning("%s 的 Open-Meteo 座標不完整，略過", town)
                continue

            try:
                logger.info("正在取得 Open-Meteo 資料：%s", town)
                om_data = open_meteo_client.get_forecast(float(latitude), float(longitude))
            except requests.exceptions.RequestException as exc:
                logger.error("取得 Open-Meteo 資料失敗（%s）：%s", town, exc)
                continue

            weekly[town] = build_open_meteo_weekly_daily_forecast(om_data)
            snapshots[town] = build_open_meteo_snapshot(om_data)

        return weekly, snapshots

    # 1) 拉資料：3 天（3 小時） + 1 週（12 小時）
    data_069: Optional[Dict[str, Any]] = None
    logger.info("正在取得 F-D0047-069（3天/3小時）資料...")
    # requests params 以 list 帶多個同名 key：
    # LocationName=...&LocationName=...
    data_069 = fetch_dataset_with_cache(
        cfg.dataset_3day,
        params={
            "LocationsName": cfg.city,
            "LocationName": cfg.townships,  # list -> LocationName=...&LocationName=...
        },
    )
    if data_069 is None:
        logger.error("取得 F-D0047-069 失敗，且無可用快取，將以降級模式繼續執行")

    logger.info("正在取得 F-D0047-071（1週/12小時）資料...")
    data_071 = fetch_dataset_with_cache(
        cfg.dataset_1week,
        params={
            "LocationsName": cfg.city,
            "LocationName": cfg.townships,
        },
    )
    # 永遠同時拉取 Open-Meteo（與 CWA 合併使用，提升準確性）
    logger.info("正在取得 Open-Meteo 資料（與 CWA 合併使用）...")
    open_meteo_weekly, open_meteo_snapshots = fetch_open_meteo_by_town()

    if data_071 is None and not open_meteo_weekly:
        logger.error("取得 F-D0047-071 失敗，且 Open-Meteo 也不可用，無法產生新報表")
        logger.info("保留既有輸出檔案不變")
        return

    # 1.5) 輸出原始資料 CSV（僅 CWA 資料可輸出）
    if data_071 is not None:
        raw_071_long = build_cwa_raw_csv_rows(
            cfg.dataset_1week,
            "未來1週預報（逐12小時）",
            data_071,
            cfg.city,
            cfg.townships,
        )
        export_cwa_raw_csv(OUTPUT_DIR / "weather_raw_071_long.csv", raw_071_long)
    else:
        logger.warning("略過 weather_raw_071_long.csv，因為 F-D0047-071 無法取得")

    if data_069 is not None:
        raw_069_long = build_cwa_raw_csv_rows(
            cfg.dataset_3day,
            "未來3天預報（逐3小時）",
            data_069,
            cfg.city,
            cfg.townships,
        )
        export_cwa_raw_csv(OUTPUT_DIR / "weather_raw_069_long.csv", raw_069_long)
    else:
        logger.warning("略過 weather_raw_069_long.csv，因為 F-D0047-069 無法取得")

    if data_071 is not None:
        raw_071_wide_rows, raw_071_wide_fields = build_cwa_raw_wide_rows(
            cfg.dataset_1week,
            "未來1週預報（逐12小時）",
            data_071,
            cfg.city,
            cfg.townships,
        )
        export_cwa_raw_wide_csv(OUTPUT_DIR / "weather_raw_071.csv", raw_071_wide_rows, raw_071_wide_fields)
    else:
        logger.warning("略過 weather_raw_071.csv，因為 F-D0047-071 無法取得")

    if data_069 is not None:
        raw_069_wide_rows, raw_069_wide_fields = build_cwa_raw_wide_rows(
            cfg.dataset_3day,
            "未來3天預報（逐3小時）",
            data_069,
            cfg.city,
            cfg.townships,
        )
        export_cwa_raw_wide_csv(OUTPUT_DIR / "weather_raw_069.csv", raw_069_wide_rows, raw_069_wide_fields)
    else:
        logger.warning("略過 weather_raw_069.csv，因為 F-D0047-069 無法取得")

    if open_meteo_weekly:
        export_open_meteo_csv(OUTPUT_DIR / "weather_raw_open_meteo.csv", open_meteo_weekly)
    else:
        logger.warning("略過 weather_raw_open_meteo.csv，因為 Open-Meteo 資料不可用")

    # 2) 彙整：週報（每日） + 今日概況/風力提醒
    #    CWA 與 Open-Meteo 同時可用時：合併；僅單一來源時：直接使用
    if data_071 is not None:
        cwa_weekly = build_weekly_daily_forecast(data_071, cfg.city, cfg.townships)
        if open_meteo_weekly:
            weekly_by_town = {
                town: merge_daily_forecasts(cwa_weekly.get(town, []), open_meteo_weekly.get(town, []))
                for town in cfg.townships
            }
            logger.info("已合併 CWA + Open-Meteo 週預報資料")
        else:
            weekly_by_town = cwa_weekly
    else:
        weekly_by_town = open_meteo_weekly

    if data_069 is not None:
        cwa_snapshots = build_today_snapshot_and_wind_warning(data_069, cfg.city, cfg.townships)
        if open_meteo_snapshots:
            snapshot_by_town = {
                town: merge_snapshots(cwa_snapshots.get(town, ShortTermSnapshot(None, None)),
                                      open_meteo_snapshots.get(town, ShortTermSnapshot(None, None)))
                for town in cfg.townships
            }
        else:
            snapshot_by_town = cwa_snapshots
    elif open_meteo_snapshots:
        snapshot_by_town = open_meteo_snapshots
    else:
        snapshot_by_town = {
            town: ShortTermSnapshot(today_desc=None, wind_warning=None)
            for town in cfg.townships
        }

    # 決定圖表顯示的資料來源
    using_cwa = data_071 is not None
    using_om = bool(open_meteo_weekly)
    if using_cwa and using_om:
        chart_source = "CWA + Open-Meteo"
    elif using_om:
        chart_source = "Open-Meteo"
    else:
        chart_source = "CWA"

    # 3) 產生輸出（每個鄉鎮一份文字報告；圖表以第一個鄉鎮為主）
    #    你若要把兩個鄉鎮都畫成圖，可擴充為多張圖或合併圖。
    if not cfg.townships:
        raise ValueError("config.json 未設定任何 townships")

    primary = cfg.townships[0]
    daily = weekly_by_town.get(primary, [])[:FORECAST_DAYS]
    if not daily:
        raise RuntimeError(f"未取得 {primary} 的每日預報資料，請檢查 LocationName 是否正確")

    if __package__:
        from .report_image import render_dashboard
    else:
        from report_image import render_dashboard

    render_dashboard(
        OUTPUT_DIR / "weather_report.png",
        daily,
        location=f"{cfg.city} {primary}",
        source=chart_source,
        as_of=date.today(),
        font_path=cfg.font_path,
        fallback_fonts=cfg.fallback_fonts,
    )

    # 文字（每個鄉鎮一份；同名覆蓋可以自行改檔名）
    for town in cfg.townships:
        dlist = weekly_by_town.get(town, [])
        snap = snapshot_by_town.get(town, ShortTermSnapshot(today_desc=None, wind_warning=None))

        txt_path = OUTPUT_DIR / f"weather_analysis_{town}.txt"
        StructuredTextReportGenerator.generate(
            txt_path,
            township=town,
            today_desc=snap.today_desc,
            wind_warning=snap.wind_warning,
            daily=dlist,
        )

    # 兼容：仍輸出原檔名（用 primary 代表）
    (OUTPUT_DIR / "weather_analysis.txt").write_text(
        (OUTPUT_DIR / f"weather_analysis_{primary}.txt").read_text(encoding="utf-8"),
        encoding="utf-8",
    )

    logger.info("=" * 60)
    logger.info("執行完成")
    logger.info("=" * 60)


if __name__ == "__main__":
    main()
