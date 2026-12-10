"""提供各流程共用的 Telegram Bot API 發送函式。

呼叫端提供 Bot Token、chat ID 與內容。send_message 可傳純文字或指定
parse_mode，send_file 可傳圖片或文件。API 失敗時會拋出 RequestException，
錯誤訊息不含 Bot Token。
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
