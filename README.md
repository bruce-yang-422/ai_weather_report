# 天氣報告（機車通勤族專用）

[![GitHub license](https://img.shields.io/github/license/bruce-yang-422/ai_weather_report)](LICENSE)
[![GitHub last commit](https://img.shields.io/github/last-commit/bruce-yang-422/ai_weather_report)](https://github.com/bruce-yang-422/ai_weather_report/commits/main)
[![Python](https://img.shields.io/badge/Python-3.11%2B-blue)](https://www.python.org/)

同時整合**中央氣象署（CWA）**與**Open-Meteo**兩個資料來源，交叉比對合併後產出圖表與文字報告，針對機車通勤族設計。

---

## 功能特色

- **雙資料源合併**　依日期整合 CWA 與 Open-Meteo。Python 版最多 10 天，C# 版可設定 3 至 15 天，兩者都包含今天。
- **多區域預報**　Python 版產生第一個設定地區的圖表與各區文字日報，C# 版可為每個地區產生圖表與文字日報。
- **天氣儀表板**　今日／明日天氣卡依天況選用 SVG，氣溫與降雨趨勢共用日期與星期，下方列出逐日明細。
- **體感溫度**　報告分別呈現日間與夜間體感。Python 版使用兩個來源的體感、風速、濕度、日照等資料估算。
- **自動發送**　支援 Telegram 收件清單與 Windows 排程。

---

## 專案結構

```text
ai_weather_report/
├── config/              # Python 設定、收件名單與桌面版設定範例
├── weather_report/      # Python 套件、報告產生與 Telegram 發送
├── src/WeatherReport/   # Avalonia 桌面專案及 Assets/
├── scripts/windows/     # Windows 工作排程與手動執行腳本
├── tools/               # 目錄樹產生器
├── output/              # 本機報告、快取與日誌
├── release/             # 發佈版執行檔
└── requirements.txt
```

---

## 環境需求

Python 版需要 Python 3.11 以上。在 Windows 專案根目錄建立虛擬環境並安裝套件。

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

C# 單檔版可直接使用 `release/WeatherReport.exe`。只有從原始碼重新封裝時需要 .NET 10 SDK。

---

## 設定步驟

### 1. 設定 CWA API 金鑰

在專案根目錄建立 `cwa_api.env`：

```env
CWA_AUTHORIZATION=CWA-xxxxxxxx-xxxx-xxxx-xxxx-xxxxxxxxxxxx
# CWA_SKIP_SSL_VERIFY=true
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

C# 版位於 `src/WeatherReport/`，桌面介面使用 Avalonia UI，可獨立執行。Windows x64 的單檔輸出位置是
`release/WeatherReport.exe`。開發機可用 .NET 10 SDK 重新封裝：

```powershell
dotnet publish .\src\WeatherReport\WeatherReport.csproj -c Release -r win-x64 --self-contained true -p:PublishSingleFile=true -p:IncludeNativeLibrariesForSelfExtract=true -p:DebugType=None -p:DebugSymbols=false -o .\release
```

1. 從「預報地區」選擇縣市並勾選多個行政區。每區各產生一張帶有地區名稱的圖片，並逐張發送給每位 Telegram 收件人。程式內建臺灣 22 縣市、368 個鄉鎮市區及官方預報點座標，並依縣市選擇天氣資料集。座標和縣市資料集來自[中央氣象署鄉鎮天氣預報資料](https://opendata.cwa.gov.tw/opendatadoc/Forecast/F-D0047-001_093.pdf)。也可從「匯入／匯出」沿用原有 `config/config.json` 或參考 `config/desktop-settings.example.json`。
2. 從「API 憑證」輸入金鑰，再到「Telegram 收件人」新增個人或群組。個人 ID 為正整數，群組 ID 為負整數，例如 `-1001234567890`。可填自訂名稱辨識收件人，匯入匯出時使用選填的 `name` 欄位。憑證留空會嘗試讀取 `CWA_AUTHORIZATION`、`TELEGRAM_BOT_TOKEN` 環境變數或資料目錄、目前工作目錄、EXE 目錄下的對應 `.env` 檔。尚未建立收件人清單時，仍可讀取舊的逗號分隔 ID 設定或 `TELEGRAM_CHAT_IDS`。
3. 從「排程時間」新增或移除每日執行時間，預設 08:00，可設定多個 24 小時制時間。「總覽」顯示目前排程，並提供「開啟排程」、「關閉排程」及「產生並發送報告」。排程以 Windows 本地時間執行，需登入 Windows。若要切換到 C# 版排程，先停用原 Python 排程，避免重複發送。

側欄底部的太陽或月亮圖示可切換亮色與暗色，選擇會保存。底部狀態列用綠色表示就緒或完成、黃色表示處理中或需要確認、紅色表示操作失敗，並附文字說明。

關閉視窗時，桌面版預設縮到 Windows 工作列通知區。點通知區圖示可重新開啟，右鍵選「離開程式」可結束。可在「一般設定」關閉此功能。Windows 工作排程仍會獨立執行。

設定保存在 `%LOCALAPPDATA%\WeatherReport.CSharp\settings.sqlite`。首頁的「開啟報告資料夾」會開啟同一資料夾下的 `output`，其中有圖表、文字、CSV 和快取。請將 EXE 放在固定位置再啟用排程。匯入會更新同名設定並保留其他欄位。CSV 以 UTF-8 BOM 輸出，可用 Excel 開啟。表頭和固定值使用英文，例如 `recipient_type`、`person`、`group`，地名和自訂名稱保留原文。匯入請使用新版 CSV 或 JSON 設定檔。SQLite 內的憑證是明文，匯出時預設排除 API Key 和 Bot Token。

C# 版的「一般設定」可選擇每份報告的預報天數，包含今天，範圍為 3 至 15 天，預設 7 天。長程日期由 Open-Meteo 補齊，資料較少時會標示實際取得的天數。此設定以 `forecast_days` 保存在 SQLite，並支援 JSON 與 CSV 匯入／匯出。

每區的圖表存為 `weather_report_<縣市><行政區>.png`。PNG 寬 2160 像素，高度最多 3240 像素。3 至 15 天皆使用同一張趨勢卡，氣溫折線與降雨長條共用日期及星期標示。C# 與 Python 共用天氣代碼對照、配色及 SVG。

C# 報告以今日預報最高氣溫自動選擇主題。今日最高氣溫暫缺時採用舒適配色。

| 今日最高氣溫 | 主題 |
| --- | --- |
| 低於 5°C | 末世冰霜，冰脊 SVG 橫幅 |
| 5°C 至 12°C | 寒冷 |
| 超過 12°C、未滿 26°C | 舒適 |
| 26°C 至未滿 32°C | 炎熱 |
| 32°C 至 38°C | 酷熱 |
| 高於 38°C | 末世焦土，日蝕 SVG 橫幅 |

也可從 PowerShell 使用命令列。`--generate` 只產出報告，`--offline` 從本機快取產出報告，`--run` 則產出報告並發送 Telegram。

```powershell
.\release\WeatherReport.exe --generate
```

### Python 版

#### 執行流程

在專案根目錄執行完整流程。

```bash
python -m weather_report
```

入口 [`weather_report/__main__.py`](weather_report/__main__.py) 使用同一個 Python 直譯器，在專案根目錄依序啟動兩個模組。

1. `python -m weather_report.generate_report` 依序取得 CWA 三天預報、CWA 一週預報和 Open-Meteo 預報，輸出原始 CSV，依日期合併資料，再產出 PNG 和文字日報。
2. `python -m weather_report.send_telegram` 讀取 `config/telegram_send_list.yaml`，逐一發送指定的報告檔案給已啟用的收件人。

| 模組 | 工作 |
| --- | --- |
| [`generate_report.py`](weather_report/generate_report.py) | 讀取設定、下載與快取、合併預報、輸出 CSV、呼叫報表模組 |
| [`forecast_data.py`](weather_report/forecast_data.py) | 定義產報與輸出模組共用的每日預報資料 |
| [`report_image.py`](weather_report/report_image.py) | 選用字型、排版及輸出主地區的 PNG |
| [`report_text.py`](weather_report/report_text.py) | 格式化並輸出各區的文字日報 |
| [`weather_conditions.py`](weather_report/weather_conditions.py) | 對照天氣代碼、圖示與配色 |
| [`send_telegram.py`](weather_report/send_telegram.py) | 選取收件人、讀取檔案及格式化發送內容 |
| [`telegram_client.py`](weather_report/telegram_client.py) | 呼叫 Telegram Bot API 傳送文字、圖片或文件 |

第一步回傳 `0` 才會進入第二步。任一步驟回傳非零時，入口會停止後續流程並傳回該結束碼。如果產報模組因預報來源暫時無法取得而保留舊報告並正常結束，發送模組仍會讀取收件設定指定的既有檔案。

#### 單獨執行與 Windows 排程

若只需要產出報告，可直接執行產報模組。

```bash
python -m weather_report.generate_report
```

在 `config/telegram_send_list.yaml` 填入收件人的 `chat_id`，以 `active: true` 啟用，並在 `reports` 設定要發送的檔案。Bot Token 可設為環境變數 `TELEGRAM_BOT_TOKEN`，或填入專案根目錄的 `telegram_bot.env`。名單和憑證檔都由 Git 忽略。可先使用 `--dry-run` 檢查設定與檔案。

```bash
python -m weather_report.send_telegram --dry-run
```

Windows 手動執行與預設排程都透過 `Invoke-DailyReport.ps1` 呼叫 `.venv` 裡的 `python -m weather_report`。腳本會在結束後顯示日誌。

```powershell
.\scripts\windows\Invoke-DailyReport.ps1
```

執行 `.\scripts\windows\Enable-DailyReport.ps1` 開啟每日 08:00 排程，工作不存在時會建立。執行 `.\scripts\windows\Disable-DailyReport.ps1` 暫停排程，手動執行仍可使用。每次執行的日誌存於 `output/scheduled/`。

更新目錄樹可執行 `python -X utf8 tools/generate_project_tree.py`。

執行完成後，`output/` 資料夾會產出：

| 檔案 | 說明 |
|------|------|
| `weather_report.png` | 最多 10 天的天氣儀表板（2160 像素寬） |
| `weather_analysis_<區名>.txt` | 各區文字日報 |
| `weather_raw_069.csv` / `weather_raw_071.csv` | CWA 原始資料（寬表） |
| `weather_raw_069_long.csv` / `weather_raw_071_long.csv` | CWA 原始資料（長表） |
| `weather_raw_open_meteo.csv` | Open-Meteo 10 天每日資料 |
| `weather.log` | 執行紀錄（每次覆蓋） |

天氣卡保留中央氣象署的天況描述與 `WeatherCode`。氣象署只提供一般雨況時，會用 Open-Meteo 的 `weather_code` 補充可辨識的雨勢。Open-Meteo 文件列出的每個代碼都有對應的 SVG，包含毛毛雨、小雨、中雨、大雨、劇烈陣雨、凍雨、降雪和冰雹。降雨機率單獨以百分比顯示。 [專案代碼對照](weather_report/weather_conditions.py) · [中央氣象署代碼表](https://opendata.cwa.gov.tw/opendatadoc/MFC/A0012-001.pdf) · [Open-Meteo 天氣代碼](https://open-meteo.com/en/docs#weather-variable-documentation)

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
