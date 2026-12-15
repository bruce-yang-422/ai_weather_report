using System.Globalization;
using System.Text;
using System.Text.Json;
using Microsoft.VisualBasic.FileIO;

namespace WeatherReport;

internal static class SettingsCsv
{
    private static readonly string[] Header =
        ["category", "name", "recipient_type", "telegram_id", "city", "district", "is_primary", "latitude", "longitude", "run_time", "value"];
    private static readonly string[] Options = ["cwa_api_key", "telegram_bot_token", "ui_theme", ForecastDays.Key];

    internal static void Write(string path, Dictionary<string, JsonElement> values)
    {
        using var writer = new StreamWriter(path, false, new UTF8Encoding(true));
        WriteRow(Header);
        var location = values.GetValueOrDefault("location");
        var coordinates = location.Get("open_meteo_coords");
        int index = 0;
        foreach (var item in location.Get("townships").Items())
        {
            string town = item.Str();
            var point = coordinates.Get(town);
            WriteRow(["location", "", "", "", location.Get("city").Str(), town, index++ == 0 ? "yes" : "no",
                point.Get("latitude").Str(), point.Get("longitude").Str(), "", ""]);
        }
        if (values.ContainsKey(Recipients.Key))
        {
            var rows = Recipients.Read(values).ToArray();
            if (rows.Length == 0) WriteRow(["recipient", "", "", "", "", "", "", "", "", "", ""]);
            foreach (var recipient in rows)
                WriteRow(["recipient", recipient.Name, recipient.Type,
                    recipient.Id, "", "", "", "", "", "", ""]);
        }
        if (values.TryGetValue(DailySchedule.Key, out var times))
            foreach (var time in DailySchedule.Parse(times))
                WriteRow(["schedule", "", "", "", "", "", "", "", "", DailySchedule.Format(time), ""]);
        var font = values.GetValueOrDefault("font");
        if (font.Get("path").ValueKind == JsonValueKind.String)
            WriteRow(["font", "path", "", "", "", "", "", "", "", "", font.Get("path").Str()]);
        foreach (var fallback in font.Get("fallback").Items())
            WriteRow(["font", "fallback", "", "", "", "", "", "", "", "", fallback.Str()]);
        foreach (var key in Options)
        {
            if (!values.TryGetValue(key, out var value)) continue;
            WriteRow(["system", key, "", "", "", "", "", "", "", "", value.Str()]);
        }
        return;

        void WriteRow(string[] row) => writer.WriteLine(string.Join(",", row.Select((value, column) =>
        {
            bool numeric = column is 7 or 8 || column == 3 && value.Length - (value.StartsWith('-') ? 1 : 0) <= 15;
            return "\"" + SafeCell(value, numeric).Replace("\"", "\"\"") + "\"";
        })));
    }

    internal static Dictionary<string, JsonElement> Read(string path)
    {
        using var csv = new TextFieldParser(path, Encoding.UTF8) { HasFieldsEnclosedInQuotes = true, TrimWhiteSpace = false };
        csv.SetDelimiters(",");
        var header = (csv.ReadFields() ?? []).Select(Token).ToArray();
        if (header.Length != Header.Length || Header.Except(header).Any())
            throw new InvalidDataException("CSV 欄位不符合格式，請使用新版程式匯出的英文表頭。");
        var order = Header.Select(name => Array.IndexOf(header, name)).ToArray();

        var result = new Dictionary<string, JsonElement>();
        var recipients = new List<Recipient>();
        var times = new List<TimeOnly>();
        var towns = new List<string>();
        var coordinates = new Dictionary<string, object>();
        var font = new Dictionary<string, object>();
        var fallback = new List<string>();
        string? city = null, primary = null;
        bool hasRecipients = false;
        while (!csv.EndOfData)
        {
            long line = csv.LineNumber;
            if (csv.ReadFields() is not { } raw || raw.Length != Header.Length) throw Invalid(line, "欄位數量不符。");
            var row = order.Select(column => ReadCell(raw[column])).ToArray();
            switch (Token(row[0]))
            {
                case "location":
                    if (row[4].Length == 0 || row[5].Length == 0 || city is not null && row[4] != city || towns.Contains(row[5]))
                        throw Invalid(line, "縣市須一致，行政區不得空白或重複。");
                    city = row[4];
                    towns.Add(row[5]);
                    if (Token(row[6]) == "yes")
                    {
                        if (primary is not null) throw Invalid(line, "圖表主區只能有一個。");
                        primary = row[5];
                    }
                    else if (Token(row[6]) is not ("" or "no")) throw Invalid(line, "is_primary 請填 yes 或 no。");
                    if (row[7].Length != 0 || row[8].Length != 0)
                    {
                        if (!double.TryParse(row[7], NumberStyles.Float, CultureInfo.InvariantCulture, out double lat) || !(lat >= -90 && lat <= 90) ||
                            !double.TryParse(row[8], NumberStyles.Float, CultureInfo.InvariantCulture, out double lon) || !(lon >= -180 && lon <= 180))
                            throw Invalid(line, "緯度或經度無效。");
                        coordinates[row[5]] = new { latitude = lat, longitude = lon };
                    }
                    break;
                case "recipient":
                    hasRecipients = true;
                    if (row[1].Length == 0 && row[2].Length == 0 && row[3].Length == 0) break;
                    string type = Token(row[2]);
                    if (type is not ("person" or "group")) throw Invalid(line, "recipient_type 請填 person 或 group。");
                    recipients.Add(new Recipient(type, row[3], row[1]));
                    break;
                case "schedule":
                    if (!TimeOnly.TryParseExact(row[9], ["H:mm", "HH:mm", "H:mm:ss", "HH:mm:ss", "h:mm tt", "hh:mm tt"],
                        CultureInfo.InvariantCulture, DateTimeStyles.AllowWhiteSpaces, out var time) || time.Second != 0)
                        throw Invalid(line, "執行時間請填 24 小時制的時分，例如 08:00。");
                    times.Add(time);
                    break;
                case "font":
                    if (Token(row[1]) == "fallback") fallback.Add(row[10]);
                    else if (Token(row[1]) == "path" && font.TryAdd("path", row[10])) { }
                    else throw Invalid(line, "字型名稱無效或重複。");
                    break;
                case "system":
                    var key = Token(row[1]);
                    if (!Options.Contains(key)) throw Invalid(line, "系統設定名稱不支援。");
                    string value = key == "ui_theme" ? Token(row[10]) : row[10];
                    if (key == "ui_theme" && value is not ("light" or "dark"))
                        throw Invalid(line, "ui_theme 請填 light 或 dark。");
                    if (key == ForecastDays.Key && !ForecastDays.TryParse(value, out _))
                        throw Invalid(line, ForecastDays.RangeMessage);
                    if (!result.TryAdd(key, JsonSerializer.SerializeToElement(value))) throw Invalid(line, "設定名稱重複。");
                    break;
                default: throw Invalid(line, "不支援的設定類別。");
            }
        }
        if (city is not null)
        {
            if (primary is not null) { towns.Remove(primary); towns.Insert(0, primary); }
            result["location"] = JsonSerializer.SerializeToElement(new { city, townships = towns, open_meteo_coords = coordinates });
        }
        if (hasRecipients) result[Recipients.Key] = JsonSerializer.SerializeToElement(recipients);
        if (times.Count > 0) result[DailySchedule.Key] = DailySchedule.ToJson(times);
        if (fallback.Count > 0) font["fallback"] = fallback;
        if (font.Count > 0) result["font"] = JsonSerializer.SerializeToElement(font);
        return result;
    }

    private static string Token(string value) => value.Trim().ToLowerInvariant();
    private static InvalidDataException Invalid(long line, string message) => new($"CSV 第 {line} 列：{message}");
    private static string ReadCell(string value) => value.StartsWith('\'') ? value[1..] : value;
    private static string SafeCell(string value, bool numeric)
    {
        if (value.Length == 0) return value;
        if (numeric && double.TryParse(value, NumberStyles.Float, CultureInfo.InvariantCulture, out _)) return value;
        string trimmed = value.TrimStart();
        bool formula = trimmed.Length > 0 && "=+-@'".Contains(trimmed[0]) || value[0] is '\t' or '\r' or '\n';
        bool largeInteger = value.Length >= 16 && value.All(char.IsAsciiDigit);
        return formula || largeInteger ? "'" + value : value;
    }
}
