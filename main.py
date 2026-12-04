"""每日天氣報告流程入口。

執行方式：python main.py
依序產生天氣報告並發送 Telegram。
任一步驟失敗即停止，並回傳該步驟的結束碼。
"""

import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parent
WORKFLOW_MODULES = (
    "scripts.weather_report.generate_report",
    "scripts.weather_report.send_telegram",
)


def main() -> int:
    for index, module in enumerate(WORKFLOW_MODULES, start=1):
        name = module.rsplit(".", 1)[-1]
        print(f"\n[{index}/{len(WORKFLOW_MODULES)}] 執行 {name}", flush=True)
        try:
            result = subprocess.run(
                [sys.executable, "-m", module],
                cwd=ROOT,
            )
        except OSError as error:
            print(f"無法執行 {name}：{error}", file=sys.stderr)
            return 1
        if result.returncode != 0:
            print(f"{name} 執行失敗，停止後續步驟。", file=sys.stderr)
            return result.returncode
    print("\n天氣報告產生與 Telegram 發送流程已完成。")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        print("\n已取消執行。", file=sys.stderr)
        raise SystemExit(130)
