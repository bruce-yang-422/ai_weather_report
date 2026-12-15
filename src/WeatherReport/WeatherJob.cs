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
    private sealed record Point(string Town, string Start, string End, string Field, string Value);

    internal async Task Run(bool send, bool offline = false)
    {
        using var executionLock = OpenExecutionLock();
        int forecastDays = ForecastDays.Read(settings);
        DateOnly today = Today;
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
        var meteo = await Task.WhenAll(towns.Select(t => FetchMeteo(city, t, coords.Get(t), DistrictFor(t), forecastDays, offline)));
        var rawMeteo = meteo.SelectMany((data, index) => ReadMeteo(data).Select(day => (Town: towns[index], Day: day))).ToList();
        var reports = new Dictionary<string, (DateOnly Start, ForecastDay[] Days, bool Cwa, bool Meteo)>();
        foreach (string town in towns)
        {
            var cwaDays = ReadCwa(weekPoints.Where(p => p.Town == town)).Where(d => d.HasForecast).ToArray();
            var meteoDays = rawMeteo.Where(row => row.Town == town && row.Day.HasForecast).Select(row => row.Day).ToArray();
            var start = offline ? cwaDays.Concat(meteoDays).Select(day => day.Date).DefaultIfEmpty(today).Min() : today;
            var end = start.AddDays(forecastDays);
            bool InRange(ForecastDay day) => day.Date >= start && day.Date < end;
            var cwaByDate = cwaDays.Where(InRange).ToDictionary(day => day.Date);
            var meteoByDate = meteoDays.Where(InRange).GroupBy(day => day.Date).ToDictionary(group => group.Key, group => group.First());
            int span = cwaByDate.Keys.Concat(meteoByDate.Keys).Select(date => date.DayNumber - start.DayNumber + 1).DefaultIfEmpty().Max();
            var days = Enumerable.Range(0, span).Select(offset =>
            {
                var date = start.AddDays(offset);
                var cwaDay = cwaByDate.GetValueOrDefault(date);
                var meteoDay = meteoByDate.GetValueOrDefault(date);
                return cwaDay is not null && meteoDay is not null ? Blend(cwaDay, meteoDay, start)
                    : cwaDay ?? meteoDay ?? ForecastDay.Missing(date);
            }).ToArray();
            reports[town] = (start, days, cwaByDate.Count > 0, meteoByDate.Count > 0);
        }
        var missing = towns.Where(town => reports[town].Days.Length == 0).ToArray();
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
        foreach (var (town, forecast) in reports)
        {
            string region = $"{city}{town}";
            string image = Path.Combine(output, $"weather_report_{region}.png");
            var (start, days, cwa, meteoSource) = forecast;
            string source = cwa && meteoSource ? "CWA + Open-Meteo" : cwa ? "CWA" : "Open-Meteo";
            WeatherDashboard.Draw(image, $"{city} {town}", days, start, forecastDays, source, settings.GetValueOrDefault("font").Get("path").Str());
            images.Add((region, image));
            string report = Report(town, days, start, forecastDays, shortPoints.Where(p => p.Town == town));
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

    private Task<JsonElement> FetchMeteo(string city, string town, JsonElement coords, District? district, int forecastDays, bool offline)
    {
        if ((coords.Get("latitude").Num() ?? district?.Latitude) is not double lat ||
            (coords.Get("longitude").Num() ?? district?.Longitude) is not double lon)
            return Task.FromResult(default(JsonElement));
        return Load("https://api.open-meteo.com/v1/forecast",
            [("latitude", lat.ToString(Invariant)), ("longitude", lon.ToString(Invariant)),
             ("timezone", "Asia/Taipei"), ("forecast_days", forecastDays.ToString(Invariant)),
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

    private static IEnumerable<ForecastDay> ReadCwa(IEnumerable<Point> rows)
    {
        foreach (var group in rows.Where(p => p.Start.Length >= 10 && DateOnly.TryParseExact(p.Start[..10], "yyyy-MM-dd", Invariant, DateTimeStyles.None, out _))
                     .GroupBy(p => DateOnly.ParseExact(p.Start[..10], "yyyy-MM-dd", Invariant)))
        {
            double? Value(string field, bool minimum = false)
            {
                var values = group.Where(p => p.Field == field).Select(p => double.TryParse(p.Value, Invariant, out var value) && double.IsFinite(value) && value != -99 ? (double?)value : null);
                return minimum ? values.Min() : values.Max();
            }
            string Text(string field) => group.FirstOrDefault(p => p.Field == field)?.Value ?? "";
            var weather = group.Where(p => p.Field is "Weather" or "WeatherCode" or "WxCode")
                .GroupBy(p => (p.Start, p.End)).OrderBy(period => period.Key.Start, StringComparer.Ordinal).FirstOrDefault();
            string condition = weather?.FirstOrDefault(p => p.Field == "Weather")?.Value ?? "";
            int? weatherCode = WeatherConditions.Code(weather?.FirstOrDefault(p => p.Field is "WeatherCode" or "WxCode")?.Value);
            yield return new ForecastDay(group.Key, Value("MaxTemperature"), Value("MinTemperature", true),
                Value("MaxApparentTemperature"), Value("MinApparentTemperature", true), Value("ProbabilityOfPrecipitation"),
                Value("RelativeHumidity"), Value("WindSpeed") * 3.6, condition, Text("WeatherDescription"), CwaCode: weatherCode);
        }
    }

    private static IEnumerable<ForecastDay> ReadMeteo(JsonElement root)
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
                return array.ValueKind == JsonValueKind.Array && index < array.GetArrayLength() &&
                    array[index].Num() is double value && double.IsFinite(value) ? value : null;
            }
            int? code = WeatherConditions.Code(Value("weather_code")?.ToString(Invariant));
            yield return new ForecastDay(date, Value("temperature_2m_max"), Value("temperature_2m_min"),
                Value("apparent_temperature_max"), Value("apparent_temperature_min"),
                Value("precipitation_probability_max"), null, Value("wind_speed_10m_max"), WeatherConditions.OpenMeteoDescription(code), "", MeteoCode: code);
        }
    }

    private static ForecastDay Blend(ForecastDay cwa, ForecastDay meteo, DateOnly start)
    {
        double weight = (cwa.Date.DayNumber - start.DayNumber) switch { <= 2 => .68, <= 4 => .60, _ => .55 };
        double? Mix(double? a, double? b) => a is double x && b is double y ? x * weight + y * (1 - weight) : a ?? b;
        bool preferCwa = WeatherConditions.HasDescription(cwa.Condition) || cwa.CwaCode is not null;
        return cwa with
        {
            High = Mix(cwa.High, meteo.High), Low = Mix(cwa.Low, meteo.Low),
            FeelHigh = Mix(cwa.FeelHigh, meteo.FeelHigh), FeelLow = Mix(cwa.FeelLow, meteo.FeelLow),
            Rain = Mix(cwa.Rain, meteo.Rain), Wind = Mix(cwa.Wind, meteo.Wind),
            Condition = preferCwa ? cwa.Condition : meteo.Condition,
            MeteoCode = meteo.MeteoCode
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
    private static string Report(string town, IReadOnlyList<ForecastDay> days, DateOnly start, int requested, IEnumerable<Point> shortPoints)
    {
        var report = new StringBuilder($"氣象日報 · {town}{Environment.NewLine}");
        var first = days.FirstOrDefault(day => day.Date == start && day.HasForecast);
        var current = shortPoints.Where(point => point.Start.StartsWith(start.ToString("yyyy-MM-dd", Invariant), StringComparison.Ordinal)).ToArray();
        string detail = current.FirstOrDefault(p => p.Field == "WeatherDescription")?.Value ?? first?.Detail ?? "";
        report.AppendLine($"今日 {start:MM-dd}：{first?.Condition ?? "暫無預報"}").AppendLine(detail);
        var speeds = current.Where(p => p.Field == "WindSpeed").Select(p =>
            double.TryParse(p.Value, Invariant, out var wind) ? (double?)wind * 3.6 : null);
        if ((speeds.Max() ?? first?.Wind) >= 39) report.AppendLine("風力提醒：留意強風，高架及橋面請減速。");
        report.AppendLine().AppendLine(WeatherDashboard.HorizonLabel(days.Count(day => day.HasForecast), requested));
        foreach (var day in days)
            report.AppendLine(day.HasForecast
                ? $"{WeatherDashboard.DayLabel(day.Date)} {day.Condition}　氣溫 {Number(day.Low)}–{Number(day.High)}°C　體感 {Number(day.FeelLow)}–{Number(day.FeelHigh)}°C　降雨 {Number(day.Rain)}%"
                : $"{WeatherDashboard.DayLabel(day.Date)} 暫無預報");
        return report.AppendLine().AppendLine("通勤提醒：雨天注意視線，強風時減速，低溫時留意保暖。").ToString();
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
