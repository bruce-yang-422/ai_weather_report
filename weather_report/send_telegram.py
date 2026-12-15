"""依收件設定將指定的天氣報告發送到 Telegram。

這是 `python -m weather_report` 的第二步，也可用
`python -m weather_report.send_telegram` 單獨執行。預設讀取
`config/telegram_send_list.yaml` 的收件人與報告清單，Bot Token 優先取自環境變數。
依報告類型格式化文字或準備圖片、文件，再交由 `telegram_client.py` 發送。
執行時加上 `--dry-run` 可檢查設定與報告檔案而略過 Telegram API 呼叫。
"""

import argparse
import os
import re
import sys
from html import escape
from pathlib import Path
from typing import Any
from unicodedata import east_asian_width

import requests
import yaml

from .telegram_client import send_file, send_message


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = ROOT / "config" / "telegram_send_list.yaml"


def load_dotenv(path: Path) -> dict[str, str]:
    """讀取簡單的 KEY=VALUE 檔案；作業系統環境變數仍有最高優先權。"""
    values: dict[str, str] = {}
    if not path.is_file():
        return values
    for raw_line in path.read_text(encoding="utf-8-sig").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        values[key.strip()] = value.strip().strip("\"'")
    return values


def load_config(path: Path) -> dict[str, Any]:
    try:
        config = yaml.safe_load(path.read_text(encoding="utf-8-sig"))
    except yaml.YAMLError as error:
        raise ValueError(f"Telegram 設定 YAML 格式錯誤：{path}") from error
    if not isinstance(config, dict):
        raise ValueError("Telegram 設定必須是欄位對照表")
    if not isinstance(config.get("recipients"), list):
        raise ValueError("Telegram 設定必須包含 recipients 清單")
    if not isinstance(config.get("reports"), list) or not config["reports"]:
        raise ValueError("Telegram 設定必須包含至少一筆 reports")
    return config


def compact_lines(text: str, width: int = 32) -> str:
    """依字元顯示寬度換行，中文和全形字元以兩欄計算。"""
    lines = []
    line = ""
    columns = 0
    for character in text:
        size = 2 if east_asian_width(character) in {"W", "F"} else 1
        if columns + size > width:
            lines.append(line.rstrip())
            line = ""
            columns = 0
        if line or not character.isspace():
            line += character
            columns += size
    lines.append(line.rstrip())
    return "\n".join(lines)


def format_line(line: str, title: bool) -> str:
    if title or line.startswith(("🌤️ 今日概況", "🛵 風力提醒", "📅 ", "💡 貼心提醒")):
        return f"<b>{escape(compact_lines(line), quote=False)}</b>"

    forecast = re.fullmatch(r"- (週.\(\d{2}-\d{2}\))：\s*(.*?) 氣溫 (.*?) / 體感 (.*?) / 降雨 ([^（]+)(?:（(.*)）)?", line)
    if forecast:
        day, icon, temperature, feels_like, rain, detail = forecast.groups()
        day, icon, temperature, feels_like, rain = (
            escape(value.strip(), quote=False) for value in (day, icon, temperature, feels_like, rain)
        )
        summary = f"<b>{day}　{icon}</b>\n氣溫 <b>{temperature}</b>　降雨 <b>{rain}</b>\n體感 {feels_like}"
        if detail:
            summary += f"\n<i>{escape(compact_lines(detail), quote=False)}</i>"
        return summary + "\n"

    label, separator, value = line.partition("：")
    if separator and label in {"氣溫", "體感", "降雨機率"}:
        return f"{label}：<b>{escape(compact_lines(value), quote=False)}</b>"
    return escape(compact_lines(line), quote=False)


def format_messages(path: Path) -> list[str]:
    content = path.read_text(encoding="utf-8-sig").strip()
    if not content:
        raise ValueError(f"Telegram 文字報告是空的：{path}")
    messages = []
    lines = []
    length = 0
    for index, line in enumerate(content.splitlines()):
        # 先拆特長的原始行，再依實際 HTML 長度分則，避免截斷標籤。
        for start in range(0, max(1, len(line)), 300):
            part = format_line(line[start:start + 300], index == 0)
            part_length = len(part.encode("utf-16-le")) // 2
            if length + part_length + 1 > 4096:
                if message := "\n".join(lines).strip():
                    messages.append(message)
                lines = []
                length = 0
            lines.append(part)
            length += part_length + 1
    if message := "\n".join(lines).strip():
        messages.append(message)
    return messages


def report_source(report: dict[str, Any]) -> tuple[str, Path]:
    relative_path = report.get("path")
    report_type = report.get("type", "document")
    if not isinstance(relative_path, str) or not relative_path.strip():
        raise ValueError("每筆 report 都必須設定 path")
    if report_type not in {"photo", "document", "text"}:
        raise ValueError(f"不支援的 report type：{report_type}")

    path = Path(relative_path)
    if not path.is_absolute():
        path = ROOT / path
    if not path.is_file():
        raise FileNotFoundError(f"找不到 Telegram 報告檔案：{path}")
    return report_type, path


def send_report(token: str, chat_id: str | int, report: dict[str, Any], timeout: int) -> None:
    report_type, path = report_source(report)
    if report_type == "text":
        for message in format_messages(path):
            send_message(token, chat_id, message, parse_mode="HTML", timeout=timeout)
        return
    send_file(token, chat_id, path, photo=report_type == "photo",
              caption=str(report.get("caption") or ""), timeout=timeout)


def run(config_path: Path, dry_run: bool = False) -> int:
    config = load_config(config_path)
    recipients = []
    for index, recipient in enumerate(config["recipients"], start=1):
        if not isinstance(recipient, dict):
            raise ValueError(f"第 {index} 位 Telegram 收件人格式錯誤")
        if recipient.get("active", True) is False:
            continue
        chat_id = recipient.get("chat_id")
        if chat_id is None or isinstance(chat_id, bool) or not str(chat_id).strip():
            raise ValueError(f"第 {index} 位 Telegram 收件人缺少 chat_id")
        recipients.append(recipient)

    if not recipients:
        print("Telegram：沒有啟用的收件人，略過發送。")
        return 0

    token_env = config.get("bot_token_env", "TELEGRAM_BOT_TOKEN")
    env_file = ROOT / str(config.get("env_file", "telegram_bot.env"))
    token = os.environ.get(token_env) or load_dotenv(env_file).get(token_env)
    if not token:
        raise ValueError(f"缺少 Telegram Bot Token：請在 {env_file.name} 或環境變數中設定 {token_env}")

    timeout = int(config.get("timeout_seconds", 60))
    print(f"Telegram：{len(recipients)} 位收件人，{len(config['reports'])} 份報告。")
    if dry_run:
        for report in config["reports"]:
            report_type, path = report_source(report)
            if report_type == "text":
                format_messages(path)
        print("Telegram 預覽完成，未呼叫 API。")
        return 0

    failures = 0
    for recipient in recipients:
        name = recipient.get("name") or str(recipient["chat_id"])
        try:
            for report in config["reports"]:
                send_report(token, recipient["chat_id"], report, timeout)
            print(f"Telegram / {name}：已發送")
        except requests.RequestException:
            # requests 的例外可能包含帶有 Bot Token 的 API URL，不直接輸出。
            failures += 1
            print(f"Telegram / {name}：API 發送失敗", file=sys.stderr)
        except (OSError, ValueError) as error:
            failures += 1
            print(f"Telegram / {name}：發送失敗（{error}）", file=sys.stderr)
    return 1 if failures else 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--dry-run", action="store_true", help="只驗證設定和檔案，不呼叫 Telegram API")
    args = parser.parse_args()
    try:
        return run(args.config, args.dry_run)
    except (OSError, ValueError, TypeError, requests.RequestException) as error:
        print(f"Telegram 發送停止：{error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
