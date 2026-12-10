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
        var towns = location.Get("townships").Items().Select(x => x.Str()).Where(x => x.Length > 0).Distinct().ToArray();
        if (city.Length == 0 || towns.Length == 0)
            throw new InvalidOperationException("請先到「預報地區」選擇縣市與行政區，或匯入含預報地區的設定。");
        if (towns.Append(city).Any(name => name.IndexOfAny(Path.GetInvalidFileNameChars()) >= 0 || name is "." or ".."))
            throw new InvalidDataException("縣市或行政區名稱包含無法用於報告檔名的字元。");
        string token = Credential("telegram_bot_token", "TELEGRAM_BOT_TOKEN", "telegram_bot.env");
        var chats = send ? Recipients.Read(settings).Select(recipient => recipient.Id).ToArray() : [];
        if (send && (token.Length == 0 || chats.Length == 0))
            throw new InvalidOperationException("請先設定 Telegram Bot Token 和收件 Chat ID。");

        Directory.CreateDirectory(output);
        var cwaKey = Credential("cwa_api_key", "CWA_AUTHORIZATION", "cwa_api.env");
        var forecastCity = DistrictCatalog.FindCity(city);
        District? DistrictFor(string name) => forecastCity?.Districts.FirstOrDefault(district => DistrictCatalog.SameName(district.Name, name));
        var shortPoints = new List<Point>();
        var weekPoints = new List<Point>();
        if (forecastCity is not null)
        {
            var queryTowns = towns.Select(town => DistrictFor(town)?.Name ?? town).ToArray();
            var cwa = await Task.WhenAll(FetchCwa(forecastCity.ShortDataset, forecastCity.Name, queryTowns, cwaKey, offline),
                FetchCwa(forecastCity.WeekDataset, forecastCity.Name, queryTowns, cwaKey, offline));
            shortPoints = Points(cwa[0], forecastCity.Name, towns);
            weekPoints = Points(cwa[1], forecastCity.Name, towns);
        }
        var coords = location.Get("open_meteo_coords");
        var meteo = await Task.WhenAll(towns.Select(t => FetchMeteo(city, t, coords.Get(t), DistrictFor(t), offline)));
        var rawMeteo = meteo.SelectMany((data, index) => ReadMeteo(data).Select(day => (Town: towns[index], Day: day))).ToList();
        var reports = new Dictionary<string, List<Day>>();
        var sources = new Dictionary<string, (bool Cwa, bool Meteo)>();
        for (int i = 0; i < towns.Length; i++)
        {
            string town = towns[i];
            var cwaDays = ReadCwa(weekPoints.Where(p => p.Town == town)).Where(d => offline || d.Date >= Today).ToList();
            var meteoDays = rawMeteo.Where(row => row.Town == town && (offline || row.Day.Date >= Today)).Select(row => row.Day).ToList();
            sources[town] = (cwaDays.Count > 0, meteoDays.Count > 0);
            reports[town] = cwaDays.Concat(meteoDays)
                .GroupBy(d => d.Date).OrderBy(g => g.Key).Take(7)
                .Select(g => g.Count() == 1 ? g.First() : Blend(g.First(), g.Last())).ToList();
        }
        var missing = towns.Where(town => reports[town].Count == 0).ToArray();
        if (missing.Length > 0)
            throw new InvalidOperationException($"無法取得 {string.Join("、", missing)} 的有效預報。未發送報告。");

        if (forecastCity is not null)
        {
            WriteCwaCsv(forecastCity.ShortDataset[^3..], shortPoints);
            WriteCwaCsv(forecastCity.WeekDataset[^3..], weekPoints);
        }
        if (rawMeteo.Count > 0)
            Csv("weather_raw_open_meteo.csv", ["地區", "日期", "最高氣溫", "最低氣溫", "最高體感", "最低體感", "降雨機率", "風速", "天氣"],
                rawMeteo.Select(x => new[] { x.Town, x.Day.Date.ToString("yyyy-MM-dd"), Number(x.Day.High), Number(x.Day.Low),
                    Number(x.Day.FeelHigh), Number(x.Day.FeelLow), Number(x.Day.Rain), Number(x.Day.Wind), x.Day.Condition }));
        var images = new List<(string Region, string Path)>();
        foreach (var (town, days) in reports)
        {
            string region = $"{city}{town}";
            string image = Path.Combine(output, $"weather_report_{region}.png");
            var (cwa, meteoSource) = sources[town];
            Draw(image, region, days, cwa, meteoSource);
            images.Add((region, image));
            string report = Report(town, days, shortPoints.Where(p => p.Town == town));
            File.WriteAllText(Path.Combine(output, $"weather_analysis_{town}.txt"), report);
            if (town == towns[0]) File.WriteAllText(Path.Combine(output, "weather_analysis.txt"), report);
        }
        if (send)
        {
            var failures = new List<string>();
            foreach (string chat in chats)
            {
                foreach (var (region, image) in images)
                {
                    try { await SendPhoto(token, chat, image, region); }
                    catch (InvalidOperationException error) { failures.Add($"{region}：{error.Message}"); }
                }
            }
            if (failures.Count > 0)
                throw new InvalidOperationException($"Telegram 有 {failures.Count} 次圖片發送失敗：{failures[0]}");
        }
        Program.Log($"完成 {images.Count} 個行政區的報告。Telegram：{(send ? chats.Length : 0)} 位收件人。");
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

    private Task<JsonElement> FetchMeteo(string city, string town, JsonElement coords, District? district, bool offline)
    {
        if ((coords.Get("latitude").Num() ?? district?.Latitude) is not double lat ||
            (coords.Get("longitude").Num() ?? district?.Longitude) is not double lon)
            return Task.FromResult(default(JsonElement));
        return Load("https://api.open-meteo.com/v1/forecast",
            [("latitude", lat.ToString(Invariant)), ("longitude", lon.ToString(Invariant)),
             ("timezone", "Asia/Taipei"), ("forecast_days", "7"),
             ("daily", "weather_code,temperature_2m_max,temperature_2m_min,apparent_temperature_max,apparent_temperature_min,precipitation_probability_max,wind_speed_10m_max")],
            "open-meteo-" + city + "-" + town, offline);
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
         where DistrictCatalog.SameName(area.Get("LocationsName").Str(), city)
         from town in area.Get("Location").Items()
         let name = towns.FirstOrDefault(target => DistrictCatalog.SameName(target, town.Get("LocationName").Str()))
         where name is not null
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

    private void Draw(string path, string region, List<Day> days, bool cwa, bool meteo)
    {
        const float left = 56, right = 787, chartTop = 378, chartBottom = 965;
        const float width = right - left;
        using var bitmap = new Bitmap(851, 998);
        using var g = Graphics.FromImage(bitmap);
        Color Hex(string hex) => ColorTranslator.FromHtml(hex);
        g.Clear(Hex("#F5F7FA"));
        g.SmoothingMode = SmoothingMode.AntiAlias;
        g.TextRenderingHint = System.Drawing.Text.TextRenderingHint.AntiAliasGridFit;
        using var customFonts = new System.Drawing.Text.PrivateFontCollection();
        var fontSettings = settings.GetValueOrDefault("font");
        string fontPath = fontSettings.Get("path").Str();
        if (File.Exists(fontPath))
        {
            try { customFonts.AddFontFile(fontPath); }
            catch (Exception error) when (error is ArgumentException or System.Runtime.InteropServices.ExternalException)
            { Program.Log("無法載入指定字型，改用 Windows 字型。"); }
        }
        using var systemFamily = new FontFamily("Microsoft JhengHei");
        using var customFamily = customFonts.Families.FirstOrDefault();
        var family = customFamily ?? systemFamily;
        using var title = new Font(family, 20, FontStyle.Bold, GraphicsUnit.Pixel);
        using var heading = new Font(family, 16, FontStyle.Bold, GraphicsUnit.Pixel);
        using var normal = new Font(family, 14, FontStyle.Regular, GraphicsUnit.Pixel);
        using var bold = new Font(family, 14, FontStyle.Bold, GraphicsUnit.Pixel);
        using var small = new Font(family, 12, FontStyle.Regular, GraphicsUnit.Pixel);
        using var tableBorder = new Pen(Hex("#CCCCCC"), .6f);
        using var grid = new Pen(Hex("#E3E6E9"), 1) { DashStyle = DashStyle.Dash };
        using var axis = new Pen(Hex("#222222"), 1);
        Color navy = Hex("#1A1A2E"), ink = Hex("#222222"), rainBlue = Hex("#2980B9");
        Color high = Hex("#E74C3C"), low = rainBlue, dayColor = Hex("#F39C12"), nightColor = Hex("#1ABC9C");
        using var centered = new StringFormat { Alignment = StringAlignment.Center, LineAlignment = StringAlignment.Center };
        using var near = new StringFormat { Alignment = StringAlignment.Near, LineAlignment = StringAlignment.Center };
        using var far = new StringFormat { Alignment = StringAlignment.Far, LineAlignment = StringAlignment.Center };
        string DayLabel(Day day) => $"{day.Date:MM-dd}({"日一二三四五六"[(int)day.Date.DayOfWeek]})";
        string Cell(double? value) => value?.ToString("0", Invariant) ?? "-";
        string source = cwa && meteo ? "CWA + Open-Meteo" : cwa ? "CWA" : "Open-Meteo";
        Text($"{region} · {days.Count} 天天氣預報 ({source})", title, navy, 425, 20);

        string[] headers = ["日期", "天氣", "最高\n°C", "最低\n°C", "體感°C\n日/夜", "雨%", "濕%"];
        float[] columns = [56, 188, 336, 418, 500, 640, 713, 787];
        const float tableTop = 52, headerHeight = 62, tableBottom = 327;
        float rowHeight = (tableBottom - tableTop - headerHeight) / days.Count;
        Fill(Hex("#2C5F8A"), left, tableTop, width, headerHeight);
        for (int column = 0; column < headers.Length; column++)
            Text(headers[column], bold, Color.White, Center(column), tableTop + headerHeight / 2);
        for (int row = 0; row < days.Count; row++)
        {
            var day = days[row];
            float y = tableTop + headerHeight + rowHeight * row;
            Fill(row == 0 ? Hex("#FFF8DC") : row % 2 == 1 ? Hex("#EEF2F7") : Color.White, left, y, width, rowHeight);
            g.DrawLine(tableBorder, left, y, right, y);
            string[] values = [DayLabel(day), day.Condition, Cell(day.High), Cell(day.Low),
                $"{Cell(day.FeelHigh)}/{Cell(day.FeelLow)}", Cell(day.Rain), Cell(day.Humidity)];
            for (int column = 0; column < values.Length; column++)
            {
                Color color = column switch
                {
                    2 => Hex("#C0392B"), 3 => Hex("#2471A3"),
                    5 when day.Rain >= 70 => Hex("#C0392B"), 5 when day.Rain >= 40 => Hex("#B95600"), _ => ink
                };
                Text(values[column], column == 5 && day.Rain >= 40 ? bold : normal, color, Center(column), y + rowHeight / 2);
            }
        }
        g.DrawLine(tableBorder, left, tableTop, right, tableTop);
        g.DrawLine(tableBorder, left, tableBottom, right, tableBottom);
        foreach (float x in columns) g.DrawLine(tableBorder, x, tableTop, x, tableBottom);

        Text("氣溫走勢與降雨機率", heading, navy, (left + right) / 2, 363);
        Fill(Color.White, left, chartTop, width, chartBottom - chartTop);
        var temperatures = days.SelectMany(d => new[] { d.High, d.Low, d.FeelHigh, d.FeelLow }).OfType<double>().ToArray();
        int month = Today.Month;
        bool warmScale = month is >= 5 and <= 10 || temperatures.Any(value => value >= 35)
            || (temperatures.Length > 0 && temperatures.Min() >= 15);
        double min = warmScale ? 15 : 0, max = warmScale ? 50 : 35;
        if (temperatures.Length > 0)
        {
            min = Math.Min(min, Math.Floor(temperatures.Min() / 5) * 5);
            max = Math.Max(max, Math.Ceiling(temperatures.Max() / 5) * 5);
        }
        float spacing = width / days.Count;
        float X(int i) => left + (i + .5f) * spacing;
        float Y(double value) => chartBottom - (float)((value - min) / (max - min) * (chartBottom - chartTop));
        float RainY(double value) => chartBottom - (float)(value / 130 * (chartBottom - chartTop));
        for (double tick = min; tick <= max; tick += 5)
        {
            float y = Y(tick);
            g.DrawLine(grid, left, y, right, y);
            g.DrawLine(axis, left - 5, y, left, y);
            Text(tick.ToString("0", Invariant), normal, ink, left - 10, y, far);
        }
        for (int tick = 0; tick <= 120; tick += 20)
        {
            float y = RainY(tick);
            g.DrawLine(axis, right, y, right + 5, y);
            Text(tick.ToString(Invariant), normal, rainBlue, right + 10, y, near);
        }
        for (int i = 0; i < days.Count; i++)
        {
            g.DrawLine(grid, X(i), chartTop, X(i), chartBottom);
            g.DrawLine(axis, X(i), chartBottom, X(i), chartBottom + 5);
            Text(DayLabel(days[i]), small, ink, X(i), chartBottom + 16);
            double rain = Math.Clamp(days[i].Rain ?? 0, 0, 100);
            if (rain == 0) continue;
            Color rainColor = rain < 40 ? rainBlue : rain < 70 ? Hex("#E67E22") : Hex("#C0392B");
            float y = RainY(rain), barWidth = spacing * .4f;
            Fill(Color.FromArgb(64, rainColor), X(i) - barWidth / 2, y, barWidth, chartBottom - y);
            Text($"{rain:0}%", small, Hex("#2C5F8A"), X(i), y - 15);
        }
        Plot(d => d.High, high, DashStyle.Solid, 0);
        Plot(d => d.Low, low, DashStyle.Solid, 0);
        Plot(d => d.FeelHigh, dayColor, DashStyle.Dash, -1);
        Plot(d => d.FeelLow, nightColor, DashStyle.Dot, 1);
        g.DrawLine(axis, left, chartTop, left, chartBottom);
        g.DrawLine(axis, right, chartTop, right, chartBottom);
        g.DrawLine(axis, left, chartBottom, right, chartBottom);
        Vertical("溫度 (°C)", ink, 16, -90);
        Vertical("降雨機率 (%)", rainBlue, 830, -90);

        const float legendX = 480, legendY = 384;
        Fill(Color.FromArgb(246, Color.White), legendX, legendY, 301, 42);
        g.DrawRectangle(tableBorder, legendX, legendY, 301, 42);
        Legend(legendX + 5, legendY + 11, high, "最高溫", DashStyle.Solid, 0);
        Legend(legendX + 5, legendY + 30, low, "最低溫", DashStyle.Solid, 0);
        Legend(legendX + 102, legendY + 11, dayColor, "白天體感", DashStyle.Dash, -1);
        Legend(legendX + 102, legendY + 30, nightColor, "夜間體感", DashStyle.Dot, 1);
        Fill(Color.FromArgb(104, rainBlue), legendX + 211, legendY + 6, 24, 9);
        Text("降雨機率", small, ink, legendX + 245, legendY + 11, near);
        bitmap.Save(path, ImageFormat.Png);

        float Center(int column) => (columns[column] + columns[column + 1]) / 2;
        void Fill(Color color, float x, float y, float w, float h)
        {
            using var brush = new SolidBrush(color);
            g.FillRectangle(brush, x, y, w, h);
        }
        void Text(string text, Font font, Color color, float x, float y, StringFormat? align = null)
        {
            using var brush = new SolidBrush(color);
            g.DrawString(text, font, brush, x, y, align ?? centered);
        }
        void Vertical(string text, Color color, float x, float rotation)
        {
            var previous = g.Save();
            g.TranslateTransform(x, (chartTop + chartBottom) / 2);
            g.RotateTransform(rotation);
            Text(text, normal, color, 0, 0);
            g.Restore(previous);
        }
        void Marker(Color color, PointF point, int direction)
        {
            using var brush = new SolidBrush(color);
            if (direction == 0) g.FillEllipse(brush, point.X - 4, point.Y - 4, 8, 8);
            else g.FillPolygon(brush, [new PointF(point.X, point.Y + 4 * direction),
                new PointF(point.X - 4, point.Y - 3 * direction), new PointF(point.X + 4, point.Y - 3 * direction)]);
        }
        void Plot(Func<Day, double?> select, Color color, DashStyle dash, int marker)
        {
            using var pen = new Pen(color, marker == 0 ? 2.6f : 2) { DashStyle = dash };
            PointF? previous = null;
            for (int i = 0; i < days.Count; i++)
            {
                if (select(days[i]) is not double value) { previous = null; continue; }
                var point = new PointF(X(i), Y(value));
                if (previous is PointF last) g.DrawLine(pen, last, point);
                Marker(color, point, marker);
                previous = point;
            }
        }
        void Legend(float x, float y, Color color, string label, DashStyle dash, int marker)
        {
            using var pen = new Pen(color, 2) { DashStyle = dash };
            g.DrawLine(pen, x, y, x + 25, y);
            Marker(color, new PointF(x + 12, y), marker);
            Text(label, small, ink, x + 34, y, near);
        }
    }

    private static async Task SendPhoto(string token, string chat, string image, string region)
    {
        try
        {
            using var file = File.OpenRead(image);
            using var request = new MultipartFormDataContent();
            using var photo = new StreamContent(file);
            photo.Headers.ContentType = new MediaTypeHeaderValue("image/png");
            request.Add(photo, "photo", Path.GetFileName(image));
            request.Add(new StringContent(chat), "chat_id");
            request.Add(new StringContent($"{region} 每日天氣報告"), "caption");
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
