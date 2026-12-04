using System.Drawing;
using System.Drawing.Drawing2D;
using System.Drawing.Imaging;
using System.Globalization;
using System.Net.Http.Headers;
using System.Text;
using System.Text.Json;

namespace WeatherReport;

internal sealed class WeatherJob
{
    private static readonly CultureInfo Invariant = CultureInfo.InvariantCulture;
    private readonly Dictionary<string, JsonElement> settings = Settings.Read();
    private readonly string output = Path.Combine(Program.Data, "output");
    private static readonly HttpClient Http = new() { Timeout = TimeSpan.FromSeconds(25) };
    private static DateOnly Today => DateOnly.FromDateTime(DateTimeOffset.UtcNow.ToOffset(TimeSpan.FromHours(8)).Date);
    private sealed record Day(DateOnly Date, double? High, double? Low, double? FeelHigh, double? FeelLow,
        double? Rain, double? Humidity, double? Wind, string Condition, string Detail);
    private sealed record Point(string Town, string Start, string End, string Field, string Value);

    internal async Task Run(bool send, bool offline = false)
    {
        using var executionLock = OpenExecutionLock();
        var location = settings.GetValueOrDefault("location");
        var city = location.Get("city").Str();
        var towns = location.Get("townships").Items().Select(x => x.Str()).Where(x => x.Length > 0).ToArray();
        if (city.Length == 0 || towns.Length == 0)
            throw new InvalidOperationException("請先匯入含 location.city 與 location.townships 的 JSON。");
        if (towns.Any(t => t.IndexOfAny(Path.GetInvalidFileNameChars()) >= 0 || t is "." or ".."))
            throw new InvalidDataException("鄉鎮名稱包含無法用於報告檔名的字元。");
        string token = Credential("telegram_bot_token", "TELEGRAM_BOT_TOKEN", "telegram_bot.env");
        var chats = send ? Recipients.Read(settings).Select(recipient => recipient.Id).ToArray() : [];
        if (send && (token.Length == 0 || chats.Length == 0))
            throw new InvalidOperationException("請先設定 Telegram Bot Token 和收件 Chat ID。");

        Directory.CreateDirectory(output);
        var cwaKey = Credential("cwa_api_key", "CWA_AUTHORIZATION", "cwa_api.env");
        var cwa = await Task.WhenAll(FetchCwa("F-D0047-069", city, towns, cwaKey, offline),
            FetchCwa("F-D0047-071", city, towns, cwaKey, offline));
        var shortPoints = Points(cwa[0], city, towns);
        var weekPoints = Points(cwa[1], city, towns);
        var coords = location.Get("open_meteo_coords");
        var meteo = await Task.WhenAll(towns.Select(t => FetchMeteo(t, coords.Get(t), offline)));
        var rawMeteo = meteo.SelectMany((data, index) => ReadMeteo(data).Select(day => (Town: towns[index], Day: day))).ToList();
        var reports = new Dictionary<string, List<Day>>();
        for (int i = 0; i < towns.Length; i++)
        {
            string town = towns[i];
            var cwaDays = ReadCwa(weekPoints.Where(p => p.Town == town));
            var meteoDays = rawMeteo.Where(row => row.Town == town).Select(row => row.Day);
            reports[town] = cwaDays.Concat(meteoDays).Where(d => offline || d.Date >= Today)
                .GroupBy(d => d.Date).OrderBy(g => g.Key).Take(7)
                .Select(g => g.Count() == 1 ? g.First() : Blend(g.First(), g.Last())).ToList();
        }
        var primary = reports[towns[0]];
        if (primary.Count == 0) throw new InvalidOperationException($"無法取得 {towns[0]} 的有效預報。未發送舊報告。");

        WriteCwaCsv("069", shortPoints);
        WriteCwaCsv("071", weekPoints);
        if (rawMeteo.Count > 0)
            Csv("weather_raw_open_meteo.csv", ["地區", "日期", "最高氣溫", "最低氣溫", "最高體感", "最低體感", "降雨機率", "風速", "天氣"],
                rawMeteo.Select(x => new[] { x.Town, x.Day.Date.ToString("yyyy-MM-dd"), Number(x.Day.High), Number(x.Day.Low),
                    Number(x.Day.FeelHigh), Number(x.Day.FeelLow), Number(x.Day.Rain), Number(x.Day.Wind), x.Day.Condition }));
        string image = Path.Combine(output, "weather_report.png");
        Draw(image, towns[0], primary, weekPoints.Count > 0, rawMeteo.Count > 0);
        foreach (var (town, days) in reports)
        {
            string report = Report(town, days, shortPoints.Where(p => p.Town == town));
            File.WriteAllText(Path.Combine(output, $"weather_analysis_{town}.txt"), report);
            if (town == towns[0]) File.WriteAllText(Path.Combine(output, "weather_analysis.txt"), report);
        }
        if (send)
        {
            var failures = new List<string>();
            foreach (string chat in chats)
            {
                try { await SendPhoto(token, chat, image); }
                catch (InvalidOperationException error) { failures.Add(error.Message); }
            }
            if (failures.Count > 0)
                throw new InvalidOperationException($"Telegram 有 {failures.Count} 位收件人發送失敗：{failures[0]}");
        }
        Program.Log($"完成 {primary.Count} 天的報告。Telegram：{(send ? chats.Length : 0)} 位收件人。");
    }

    private static FileStream OpenExecutionLock()
    {
        try { return new FileStream(Path.Combine(Program.Data, "run.lock"), FileMode.OpenOrCreate, FileAccess.Write, FileShare.None); }
        catch (IOException) { throw new InvalidOperationException("目前已有報告流程在執行，請稍後再試。"); }
    }

    private string Credential(string key, string env, string file)
    {
        string stored = settings.GetValueOrDefault(key).Str().Trim();
        if (stored.Length > 0) return stored;
        if (Environment.GetEnvironmentVariable(env)?.Trim() is { Length: > 0 } value) return value;
        var bases = new[] { Program.Data, Directory.GetCurrentDirectory(), AppContext.BaseDirectory };
        foreach (string directory in bases.Distinct())
        {
            string path = Path.Combine(directory, file);
            if (!File.Exists(path)) continue;
            foreach (string line in File.ReadLines(path))
            {
                var parts = line.Split('=', 2, StringSplitOptions.TrimEntries);
                if (parts.Length == 2 && parts[0] == env) return parts[1].Trim('"', '\'');
            }
        }
        return "";
    }

    private Task<JsonElement> FetchCwa(string dataset, string city, string[] towns, string key, bool offline)
    {
        var parameters = new List<(string, string)> { ("Authorization", key), ("LocationsName", city) };
        parameters.AddRange(towns.Select(t => ("LocationName", t)));
        return Load("https://opendata.cwa.gov.tw/api/v1/rest/datastore/" + dataset, parameters, dataset, offline || key.Length == 0);
    }

    private Task<JsonElement> FetchMeteo(string town, JsonElement coords, bool offline)
    {
        if (coords.Get("latitude").Num() is not double lat || coords.Get("longitude").Num() is not double lon)
            return Task.FromResult(default(JsonElement));
        return Load("https://api.open-meteo.com/v1/forecast",
            [("latitude", lat.ToString(Invariant)), ("longitude", lon.ToString(Invariant)),
             ("timezone", "Asia/Taipei"), ("forecast_days", "7"),
             ("daily", "weather_code,temperature_2m_max,temperature_2m_min,apparent_temperature_max,apparent_temperature_min,precipitation_probability_max,wind_speed_10m_max")],
            "open-meteo-" + town, offline);
    }

    private async Task<JsonElement> Load(string source, IEnumerable<(string Key, string Value)> parameters, string name, bool offline)
    {
        string cache = Path.Combine(output, "cache");
        Directory.CreateDirectory(cache);
        string path = Path.Combine(cache, name + ".json");
        if (!offline)
        {
            string url = source + "?" + string.Join("&", parameters.Select(x => $"{x.Key}={Uri.EscapeDataString(x.Value)}"));
            for (int attempt = 1; attempt <= 3; attempt++)
            {
                try
                {
                    string text = await Http.GetStringAsync(url);
                    using var document = JsonDocument.Parse(text);
                    var root = document.RootElement;
                    if (root.Get("daily").ValueKind != JsonValueKind.Object && root.Get("records").ValueKind != JsonValueKind.Object)
                        throw new InvalidDataException("回應缺少預報資料。");
                    string temporary = path + "." + Guid.NewGuid().ToString("N") + ".tmp";
                    try { File.WriteAllText(temporary, text); File.Move(temporary, path, true); }
                    finally { if (File.Exists(temporary)) File.Delete(temporary); }
                    return root.Clone();
                }
                catch (Exception error) when (error is HttpRequestException or TaskCanceledException or JsonException or InvalidDataException)
                {
                    Program.Log($"{name} 下載失敗（第 {attempt} 次）。");
                    if (attempt < 3) await Task.Delay(500 * attempt);
                }
            }
        }
        if (!File.Exists(path)) return default;
        try
        {
            using var document = JsonDocument.Parse(File.ReadAllText(path));
            var root = document.RootElement;
            return (root.Get("data").ValueKind == JsonValueKind.Object ? root.Get("data") : root).Clone();
        }
        catch (JsonException) { Program.Log($"{name} 的快取無法解析。"); return default; }
    }

    private static List<Point> Points(JsonElement data, string city, string[] towns) =>
        (from area in data.Get("records").Get("Locations").Items()
         where area.Get("LocationsName").Str() == city
         from town in area.Get("Location").Items()
         let name = town.Get("LocationName").Str()
         where towns.Contains(name)
         from element in town.Get("WeatherElement").Items()
         from time in element.Get("Time").Items()
         let start = time.Get("StartTime").Str() is { Length: > 0 } s ? s : time.Get("DataTime").Str()
         from entry in time.Get("ElementValue").Items()
         where entry.ValueKind == JsonValueKind.Object
         from value in entry.EnumerateObject()
         select new Point(name, start, time.Get("EndTime").Str(), value.Name, value.Value.Str())).ToList();

    private static IEnumerable<Day> ReadCwa(IEnumerable<Point> rows)
    {
        foreach (var group in rows.Where(p => p.Start.Length >= 10 && DateOnly.TryParseExact(p.Start[..10], "yyyy-MM-dd", Invariant, DateTimeStyles.None, out _))
                     .GroupBy(p => DateOnly.ParseExact(p.Start[..10], "yyyy-MM-dd", Invariant)))
        {
            double? Value(string field, bool minimum = false)
            {
                var values = group.Where(p => p.Field == field).Select(p => double.TryParse(p.Value, Invariant, out var value) && value != -99 ? (double?)value : null);
                return minimum ? values.Min() : values.Max();
            }
            string Text(string field) => group.FirstOrDefault(p => p.Field == field)?.Value ?? "";
            yield return new Day(group.Key, Value("MaxTemperature"), Value("MinTemperature", true),
                Value("MaxApparentTemperature"), Value("MinApparentTemperature", true), Value("ProbabilityOfPrecipitation"),
                Value("RelativeHumidity"), Value("WindSpeed") * 3.6, Text("Weather"), Text("WeatherDescription"));
        }
    }

    private static IEnumerable<Day> ReadMeteo(JsonElement root)
    {
        var daily = root.Get("daily");
        int index = -1;
        foreach (var time in daily.Get("time").Items())
        {
            index++;
            if (!DateOnly.TryParseExact(time.Str(), "yyyy-MM-dd", Invariant, DateTimeStyles.None, out var date)) continue;
            double? Value(string field)
            {
                var array = daily.Get(field);
                return array.ValueKind == JsonValueKind.Array && index < array.GetArrayLength() ? array[index].Num() : null;
            }
            string condition = Value("weather_code") switch
            {
                0 => "晴", 1 or 2 => "晴時多雲", 3 => "陰", 45 or 48 => "霧",
                >= 51 and <= 57 => "毛毛雨", >= 61 and <= 67 => "雨", >= 71 and <= 77 => "雪",
                >= 80 and <= 82 => "陣雨", >= 95 => "雷雨", _ => "—"
            };
            yield return new Day(date, Value("temperature_2m_max"), Value("temperature_2m_min"),
                Value("apparent_temperature_max"), Value("apparent_temperature_min"),
                Value("precipitation_probability_max"), null, Value("wind_speed_10m_max"), condition, "");
        }
    }

    private static Day Blend(Day cwa, Day meteo)
    {
        double weight = (cwa.Date.DayNumber - Today.DayNumber) switch { <= 2 => .68, <= 4 => .60, _ => .55 };
        double? Mix(double? a, double? b) => a is double x && b is double y ? x * weight + y * (1 - weight) : a ?? b;
        return cwa with
        {
            High = Mix(cwa.High, meteo.High), Low = Mix(cwa.Low, meteo.Low),
            FeelHigh = Mix(cwa.FeelHigh, meteo.FeelHigh), FeelLow = Mix(cwa.FeelLow, meteo.FeelLow),
            Rain = Mix(cwa.Rain, meteo.Rain), Wind = Mix(cwa.Wind, meteo.Wind),
            Condition = cwa.Condition.Length > 0 ? cwa.Condition : meteo.Condition
        };
    }

    private void WriteCwaCsv(string id, List<Point> points)
    {
        if (points.Count == 0) return;
        Csv($"weather_raw_{id}_long.csv", ["地區", "開始時間", "結束時間", "欄位", "值"],
            points.Select(p => new[] { p.Town, p.Start, p.End, p.Field, p.Value }));
        var fields = points.Select(p => p.Field).Distinct().Order().ToArray();
        Csv($"weather_raw_{id}.csv", new[] { "地區", "開始時間", "結束時間" }.Concat(fields),
            points.GroupBy(p => (p.Town, p.Start, p.End)).Select(group =>
            {
                var values = group.ToLookup(p => p.Field, p => p.Value);
                return new[] { group.Key.Town, group.Key.Start, group.Key.End }.Concat(fields.Select(f => values[f].FirstOrDefault() ?? ""));
            }));
    }

    private void Csv(string name, IEnumerable<string> header, IEnumerable<IEnumerable<string>> rows)
    {
        using var writer = new StreamWriter(Path.Combine(output, name), false, new UTF8Encoding(true));
        foreach (var row in rows.Prepend(header))
            writer.WriteLine(string.Join(",", row.Select(value => "\"" + value.Replace("\"", "\"\"") + "\"")));
    }

    private static string Number(double? value) => value?.ToString("0", Invariant) ?? "—";
    private static string Report(string town, List<Day> days, IEnumerable<Point> shortPoints)
    {
        var report = new StringBuilder($"氣象日報 · {town}{Environment.NewLine}");
        if (days.FirstOrDefault() is not Day first) return report.AppendLine("目前無可用預報。").ToString();
        var current = shortPoints.Where(point => point.Start.StartsWith(first.Date.ToString("yyyy-MM-dd"))).ToArray();
        string detail = current.FirstOrDefault(p => p.Field == "WeatherDescription")?.Value ?? first.Detail;
        report.AppendLine($"今日 {first.Date:MM-dd}：{first.Condition}").AppendLine(detail);
        var speeds = current.Where(p => p.Field == "WindSpeed").Select(p =>
            double.TryParse(p.Value, Invariant, out var wind) ? (double?)wind * 3.6 : null);
        if ((speeds.Max() ?? first.Wind) >= 39) report.AppendLine("風力提醒：留意強風，高架及橋面請減速。");
        report.AppendLine().AppendLine("未來一週");
        foreach (var day in days)
            report.AppendLine($"{day.Date:MM-dd} {day.Condition}　氣溫 {Number(day.Low)}–{Number(day.High)}°C　體感 {Number(day.FeelLow)}–{Number(day.FeelHigh)}°C　降雨 {Number(day.Rain)}%");
        return report.AppendLine().AppendLine("通勤提醒：雨天注意視線，強風時減速，低溫時留意保暖。").ToString();
    }

    private void Draw(string path, string town, List<Day> days, bool cwa, bool meteo)
    {
        using var bitmap = new Bitmap(970, 760);
        using var graphic = Graphics.FromImage(bitmap);
        graphic.Clear(Color.White);
        graphic.SmoothingMode = SmoothingMode.AntiAlias;
        string fontPath = settings.GetValueOrDefault("font").Get("path").Str();
        var fonts = new System.Drawing.Text.PrivateFontCollection();
        using var systemFamily = new FontFamily("Microsoft JhengHei");
        using (fonts)
        {
            if (fontPath.Length > 0 && File.Exists(fontPath) &&
                Path.GetExtension(fontPath).Equals(".ttf", StringComparison.OrdinalIgnoreCase))
                fonts.AddFontFile(fontPath);
            var family = fonts.Families.FirstOrDefault() ?? systemFamily;
            using var titleFont = new Font(family, 21, FontStyle.Bold);
            using var font = new Font(family, 12);
            using var blue = new SolidBrush(Color.FromArgb(35, 79, 118));
            using var ink = new SolidBrush(Color.FromArgb(23, 45, 62));
            using var pale = new SolidBrush(Color.FromArgb(233, 243, 251));
            using var rainBrush = new SolidBrush(Color.FromArgb(148, 197, 231));
            using var grid = new Pen(Color.Gainsboro);
            void Text(string text, Font f, Brush brush, float x, float y) => graphic.DrawString(text, f, brush, x, y);
            string source = cwa && meteo ? "CWA + Open-Meteo" : cwa ? "CWA" : "Open-Meteo";
            Text($"{town}｜未來 7 天天氣預報", titleFont, ink, 38, 25);
            Text(source, font, ink, 42, 68);
            string[] headers = ["日期", "天氣", "最高 °C", "最低 °C", "體感 °C 日／夜", "降雨 %", "濕度 %"];
            int[] columns = [44, 157, 318, 420, 524, 723, 837];
            graphic.FillRectangle(blue, 36, 108, 898, 35);
            for (int i = 0; i < headers.Length; i++) Text(headers[i], font, Brushes.White, columns[i], 116);
            for (int row = 0; row < days.Count; row++)
            {
                int y = 143 + 34 * row;
                if (row % 2 == 0) graphic.FillRectangle(pale, 36, y, 898, 34);
                var day = days[row];
                string[] values = [day.Date.ToString("MM-dd"), day.Condition, Number(day.High), Number(day.Low),
                    $"{Number(day.FeelHigh)}／{Number(day.FeelLow)}", Number(day.Rain), Number(day.Humidity)];
                for (int i = 0; i < values.Length; i++) Text(values[i], font, ink, columns[i], y + 6);
            }
            Text("氣溫走勢與降雨機率", titleFont, ink, 38, 397);
            float X(int index) => 116 + 124 * index;
            var temperatures = days.SelectMany(d => new[] { d.High, d.Low, d.FeelHigh, d.FeelLow }).OfType<double>().ToArray();
            double min = temperatures.Length == 0 ? 0 : Math.Floor(temperatures.Min() / 5) * 5 - 5;
            double max = temperatures.Length == 0 ? 40 : Math.Ceiling(temperatures.Max() / 5) * 5 + 5;
            float Y(double value) => 692 - (float)((value - min) / (max - min) * 215);
            for (int step = 0; step <= 5; step++)
            {
                double value = min + (max - min) / 5 * step;
                graphic.DrawLine(grid, 80, Y(value), 918, Y(value));
                Text($"{value:0}°", font, ink, 39, Y(value) - 11);
                Text($"{step * 20}%", font, ink, 922, Y(value) - 11);
            }
            for (int i = 0; i < days.Count; i++)
            {
                float h = (float)Math.Clamp(days[i].Rain ?? 0, 0, 100) * 2.15f;
                graphic.FillRectangle(rainBrush, X(i) - 17, 692 - h, 34, h);
                Text(days[i].Date.ToString("MM-dd"), font, ink, X(i) - 23, 702);
            }
            Plot(d => d.High, Color.Firebrick, "最高", 55);
            Plot(d => d.Low, Color.SteelBlue, "最低", 178);
            Plot(d => d.FeelHigh, Color.DarkOrange, "日體感", 301);
            Plot(d => d.FeelLow, Color.SeaGreen, "夜體感", 446);
            Text("■ 降雨機率", font, blue, 610, 440);
            void Plot(Func<Day, double?> select, Color color, string label, int legendX)
            {
                using var pen = new Pen(color, 2.5f);
                using var brush = new SolidBrush(color);
                graphic.DrawLine(pen, legendX, 451, legendX + 22, 451);
                Text(label, font, ink, legendX + 26, 440);
                PointF? last = null;
                for (int i = 0; i < days.Count; i++)
                {
                    if (select(days[i]) is not double value) { last = null; continue; }
                    var point = new PointF(X(i), Y(value));
                    if (last is PointF previous) graphic.DrawLine(pen, previous, point);
                    graphic.FillEllipse(brush, point.X - 3, point.Y - 3, 6, 6);
                    last = point;
                }
            }
        }
        bitmap.Save(path, ImageFormat.Png);
    }

    private static async Task SendPhoto(string token, string chat, string image)
    {
        try
        {
            using var file = File.OpenRead(image);
            using var request = new MultipartFormDataContent();
            using var photo = new StreamContent(file);
            photo.Headers.ContentType = new MediaTypeHeaderValue("image/png");
            request.Add(photo, "photo", Path.GetFileName(image));
            request.Add(new StringContent(chat), "chat_id");
            request.Add(new StringContent("每日天氣報告"), "caption");
            using var response = await Http.PostAsync($"https://api.telegram.org/bot{token}/sendPhoto", request);
            if (!response.IsSuccessStatusCode) throw new InvalidOperationException($"HTTP {(int)response.StatusCode}");
            using var result = JsonDocument.Parse(await response.Content.ReadAsStringAsync());
            if (result.RootElement.Get("ok").ValueKind != JsonValueKind.True)
                throw new InvalidOperationException("Telegram 拒絕圖片。");
        }
        catch (Exception error) when (error is HttpRequestException or TaskCanceledException or JsonException or UriFormatException)
        { throw new InvalidOperationException("無法確認 Telegram 是否收到了圖片。"); }
    }
}

internal static class JsonValues
{
    internal static JsonElement Get(this JsonElement value, string key) =>
        value.ValueKind == JsonValueKind.Object && value.TryGetProperty(key, out var result) ? result : default;
    internal static IEnumerable<JsonElement> Items(this JsonElement value) =>
        value.ValueKind == JsonValueKind.Array ? value.EnumerateArray() : Enumerable.Empty<JsonElement>();
    internal static string Str(this JsonElement value) => value.ValueKind switch
    {
        JsonValueKind.String => value.GetString() ?? "",
        JsonValueKind.Number => value.GetRawText(),
        _ => ""
    };
    internal static double? Num(this JsonElement value) =>
        double.TryParse(value.Str(), NumberStyles.Float, CultureInfo.InvariantCulture, out var number) ? number : null;
}
