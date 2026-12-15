"""封裝 Telegram Bot API 的文字、圖片與文件發送。

`send_telegram.py` 已選好收件人與報告後，把 Bot Token、chat ID 與內容傳入本模組。
`send_message` 呼叫 `sendMessage` 並支援文字格式設定。`send_file` 依類型呼叫
`sendPhoto` 或 `sendDocument`，並可附上說明文字。
API 失敗時拋出 `RequestException`，訊息只包含失敗的 API 方法，避免洩漏 Bot Token。
"""

from pathlib import Path

import requests


def _post(token, method, data, timeout, files=None):
    try:
        response = requests.post(
            f"https://api.telegram.org/bot{token}/{method}",
            data=data,
            files=files,
            timeout=(10, timeout),
        )
        response.raise_for_status()
        if response.json().get("ok"):
            return
    except requests.RequestException:
        # 避免例外帶出含有 Bot Token 的 API 網址。
        pass
    raise requests.RequestException(f"Telegram {method} 發送失敗")


def send_message(token: str, chat_id: str | int, text: str, *,
                 parse_mode: str | None = None, timeout: int = 60) -> None:
    data = {"chat_id": str(chat_id), "text": text}
    if parse_mode:
        data["parse_mode"] = parse_mode
    _post(token, "sendMessage", data, timeout)


def send_file(token: str, chat_id: str | int, path: Path, *,
              photo: bool = False, caption: str = "", timeout: int = 60) -> None:
    method, field = ("sendPhoto", "photo") if photo else ("sendDocument", "document")
    data = {"chat_id": str(chat_id)}
    if caption:
        data["caption"] = caption
    with path.open("rb") as file:
        _post(token, method, data, timeout, files={field: (path.name, file)})
