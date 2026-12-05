# 天氣報告（機車通勤族專用）

[![GitHub license](https://img.shields.io/github/license/bruce-yang-422/ai_weather_report)](LICENSE)
[![GitHub last commit](https://img.shields.io/github/last-commit/bruce-yang-422/ai_weather_report)](https://github.com/bruce-yang-422/ai_weather_report/commits/main)
[![Python](https://img.shields.io/badge/Python-3.10%2B-blue)](https://www.python.org/)

同時整合**中央氣象署（CWA）**與**Open-Meteo**兩個資料來源，交叉比對合併後產出圖表與文字報告，針對機車通勤族設計。

---

## 功能特色

- **雙資料源合併**：CWA + Open-Meteo 同時取得，依預報天數加權合併，提升 7 日預報穩定性
- **多區域同時查詢**：可設定多個行政區（如蘆洲區、泰山區），各自產出獨立報告
- **進階體感溫度**：日間 / 夜間分開估算，融合官方體感、Open-Meteo、露點、濕度、風速、日照、雲量、地表溫度、陰影估算、MRT、熱指數與風寒修正
- **圖像化天氣報表**：未來 7 日溫度折線 + 降雨機率長條雙軸圖（`weather_report.png`）
- **文字報告**：逐區天氣日報，含今日概況、未來一週預覽、機車通勤貼心提醒
- **API 金鑰保護**：CWA 憑證存於 `cwa_api.env`，已列入 `.gitignore` 不會上傳 GitHub

---

## 專案結構

```text
ai_weather_report/
├── config/
│   ├── config.json                    # 地點、字型設定
│   └── telegram_send_list.yaml       # Telegram 收件名單與報告設定（本地）
├── output/                            # 執行後自動產出（不納入版控）
│   ├── weather_report.png             # 7 日圖表
│   ├── weather_analysis_蘆洲區.txt
│   ├── weather_analysis_泰山區.txt
│   ├── weather_analysis.txt           # 主要區域的報告（向下相容）
│   ├── weather_raw_069.csv            # CWA 3天逐3小時（寬表）
│   ├── weather_raw_069_long.csv       # CWA 3天逐3小時（長表）
│   ├── weather_raw_071.csv            # CWA 1週逐12小時（寬表）
│   ├── weather_raw_071_long.csv       # CWA 1週逐12小時（長表）
│   ├── weather_raw_open_meteo.csv     # Open-Meteo 7日每日資料
│   └── weather.log
├── scripts/
│   ├── telegram_client.py            # 共用 Telegram API
│   └── weather_report/               # main.py 的每日報告流程
│       ├── generate_report.py        # 產生報告
│       └── send_telegram.py          # 發送 Telegram
├── cwa_api.env                        # CWA API 金鑰（本地，不納入版控）
├── enable_daily_report.ps1           # 開啟 Windows 每日排程
├── disable_daily_report.ps1          # 關閉 Windows 每日排程
├── run_daily_report.ps1              # 手動執行與排程共用入口
└── requirements.txt
```

---

## 環境需求

- Python 3.10+

```bash
pip install -r requirements.txt
```

---

## 設定步驟

### 1. 設定 CWA API 金鑰

在專案根目錄建立 `cwa_api.env`：

```env
CWA_AUTHORIZATION=CWA-xxxxxxxx-xxxx-xxxx-xxxx-xxxxxxxxxxxx
CWA_SKIP_SSL_VERIFY=true   # 若遇到 SSL 驗證失敗可啟用
```

> API 金鑰可至 [CWA 開放資料平台](https://opendata.cwa.gov.tw/) 免費申請。

### 2. 設定查詢地點與字型

編輯 `config/config.json`：

```json
{
  "location": {
    "city": "新北市",
    "townships": ["蘆洲區", "泰山區"],
    "open_meteo_coords": {
      "蘆洲區": { "latitude": 25.076134881491722, "longitude": 121.47669968399556 },
      "泰山區": { "latitude": 25.04696465891518, "longitude": 121.42661936526125 }
    }
  },
  "font": {
    "path": "C:\\Windows\\Fonts\\msjh.ttc",
    "fallback": ["Microsoft JhengHei", "SimHei"]
  }
}
```

> `townships` 為 CWA 鄉鎮名稱，同時用於 Open-Meteo 座標對應，新增區域時兩處需一併設定。

---

## 使用方式

### C# Windows 免安裝版

C# 版位於 `WeatherReport.CSharp/`，桌面介面使用 Avalonia UI，可獨立執行。Windows x64 的單檔輸出位置是
`WeatherReport.CSharp/publish/WeatherReport.exe`。開發機可用 .NET 10 SDK 重新封裝：

```powershell
dotnet publish .\WeatherReport.CSharp\WeatherReport.csproj -c Release -r win-x64 --self-contained true -p:PublishSingleFile=true -p:IncludeNativeLibrariesForSelfExtract=true -p:DebugType=None -p:DebugSymbols=false -o .\WeatherReport.CSharp\publish
```

1. 從「預報地區」選擇縣市、勾選行政區，再指定圖表主區。程式內建臺灣 22 縣市、368 個鄉鎮市區及官方預報點座標，並依縣市選擇天氣資料集。座標和縣市資料集來自[中央氣象署鄉鎮天氣預報資料](https://opendata.cwa.gov.tw/opendatadoc/Forecast/F-D0047-001_093.pdf)。也可從「匯入／匯出」沿用原有 `config/config.json` 或參考 `WeatherReport.CSharp/settings.example.json`。
2. 從「API 憑證」輸入金鑰，再到「Telegram 收件人」新增個人或群組。個人 ID 為正整數，群組 ID 為負整數，例如 `-1001234567890`。可填自訂名稱辨識收件人，匯入匯出時使用選填的 `name` 欄位。憑證留空會嘗試讀取 `CWA_AUTHORIZATION`、`TELEGRAM_BOT_TOKEN` 環境變數或資料目錄、目前工作目錄、EXE 目錄下的對應 `.env` 檔。尚未建立收件人清單時，仍可讀取舊的逗號分隔 ID 設定或 `TELEGRAM_CHAT_IDS`。
3. 從「排程時間」新增或移除每日執行時間，預設 08:00，可設定多個 24 小時制時間。「總覽」顯示目前排程，並提供「開啟排程」、「關閉排程」及「產生並發送報告」。排程以 Windows 本地時間執行，需登入 Windows。若要切換到 C# 版排程，先停用原 Python 排程，避免重複發送。

側欄底部可切換亮色或暗色，選擇會保存。底部狀態列用綠色表示就緒或完成、黃色表示處理中或需要確認、紅色表示操作失敗，並附文字說明。

設定保存在 `%LOCALAPPDATA%\WeatherReport.CSharp\settings.sqlite`。首頁的「開啟報告資料夾」會開啟同一資料夾下的 `output`，其中有圖表、文字、CSV 和快取。請將 EXE 放在固定位置再啟用排程。匯入會更新同名設定並保留其他欄位。CSV 以 UTF-8 BOM 輸出，可用 Excel 開啟。表頭和固定值使用英文，例如 `recipient_type`、`person`、`group`，地名和自訂名稱保留原文。匯入請使用新版 CSV 或 JSON 設定檔。SQLite 內的憑證是明文，匯出時預設排除 API Key 和 Bot Token。

C# 版重新實作中央氣象署與 Open-Meteo 預報、輸出與 Telegram 圖片發送。圖表版面參考 Python 版，體感合併算法與 CSV 欄位仍有差異。原有 Python 版仍可獨立執行。

### Python 版

在 `config/telegram_send_list.yaml` 填入收件人的 `chat_id`，以 `active: true` 啟用。Bot Token 可設為環境變數 `TELEGRAM_BOT_TOKEN`，或填入專案根目錄的 `telegram_bot.env`。名單和憑證檔都由 Git 忽略。

```bash
python -m scripts.weather_report.send_telegram --dry-run
```

```bash
python -m scripts.weather_report.generate_report
```

在 Windows 上手動執行主流程。它會產生報告、發送 Telegram，並在結束後顯示日誌：

```powershell
.\run_daily_report.ps1
```

執行 `.\enable_daily_report.ps1` 開啟每日 08:00 排程，工作不存在時會建立。執行 `.\disable_daily_report.ps1` 暫停排程，手動執行仍可使用。每次執行的日誌存於 `output/scheduled/`。

執行完成後，`output/` 資料夾會產出：

| 檔案 | 說明 |
|------|------|
| `weather_report.png` | 未來 7 日圖像化天氣報表（850px） |
| `weather_analysis_<區名>.txt` | 各區文字日報 |
| `weather_raw_069.csv` / `weather_raw_071.csv` | CWA 原始資料（寬表） |
| `weather_raw_069_long.csv` / `weather_raw_071_long.csv` | CWA 原始資料（長表） |
| `weather_raw_open_meteo.csv` | Open-Meteo 7 日每日資料 |
| `weather.log` | 執行紀錄（每次覆蓋） |

---

## 資料來源與合併策略

| 資料項目 | 合併方式 |
|----------|----------|
| 最高 / 最低溫 | 依預報天數加權，近程較信 CWA，遠程稍提高 Open-Meteo 權重 |
| 體感溫度（日 / 夜） | 來源加權後，以 Steadman 水氣壓/風速體感公式為核心，再依短波輻射、紫外線、雲量、地表溫度、陰影係數與估算 MRT 做日照修正 |
| 降雨機率 | 加權後保守修正，避免漏報明顯降雨風險 |
| 天氣描述 | 優先使用 CWA（本地中文描述） |
| 濕度 | 僅 CWA 提供 |

- **CWA**：[中央氣象署開放資料平台](https://opendata.cwa.gov.tw/)
  - `F-D0047-069`：3 天逐 3 小時鄉鎮預報
  - `F-D0047-071`：1 週逐 12 小時鄉鎮預報
- **Open-Meteo**：[Open-Meteo Forecast API](https://open-meteo.com/en/docs)（免費、無需金鑰）

---

## 授權條款

本專案採用 MIT 授權條款，詳見 [`LICENSE`](LICENSE)。
