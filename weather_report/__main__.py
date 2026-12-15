"""Python 每日天氣報告的執行入口。

手動在專案根目錄執行 `python -m weather_report`。Windows 手動腳本與排程
透過 `scripts/windows/Invoke-DailyReport.ps1` 執行同一個指令。
本入口使用目前的 Python 直譯器，在專案根目錄依序啟動兩個子程序。

1. `python -m weather_report.generate_report` 產生報告
   - 讀取地區、字型與中央氣象署憑證。依序取得 CWA 三天預報、CWA 一週預報
     和 Open-Meteo 預報。CWA 下載失敗時嘗試讀取快取。
   - 將可用來源的原始資料寫成 CSV，再依日期合併預報成 `DailyForecast`。
   - 呼叫 `report_image.render_dashboard`，輸出第一個設定地區的
     `output/weather_report.png`。圖示與配色由 `weather_conditions` 判讀。
   - 呼叫 `report_text.StructuredTextReportGenerator.generate`，逐區輸出
     `output/weather_analysis_<區名>.txt`，再複製第一區為 `weather_analysis.txt`。

2. `python -m weather_report.send_telegram` 發送報告
   - 讀取 `config/telegram_send_list.yaml`，依其中的收件人與報告清單逐一處理。
   - 將指定檔案整理成文字、圖片或文件，交由 `telegram_client` 呼叫 Telegram Bot API。

執行控制
   - 第一步回傳 0 才會啟動第二步。子程序回傳非零時，入口會停止後續步驟，
     並傳回該結束碼。子程序無法啟動時回傳 1，使用者中斷時回傳 130。
   - 是否繼續取決於結束碼。如果第一步因預報暫缺而保留舊檔並回傳 0，第二步
     仍會讀取發送設定指定的檔案。
"""

import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
WORKFLOW_MODULES = (
    "weather_report.generate_report",
    "weather_report.send_telegram",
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
