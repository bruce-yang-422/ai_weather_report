using System.Drawing;
using System.Globalization;
using System.Text.Json;

namespace WeatherReport;

internal static class WeatherConditions
{
    internal sealed record Appearance(string Art, string Detail, Color Background, Color Decoration, Color Accent);
    private sealed record Weather(string Text, string Art);
    private sealed record Rule(string[] Words, string Art);
    private sealed record Palette(Color Background, Color Decoration, Color Accent);

    private static readonly Dictionary<int, Weather> Wmo;
    private static readonly Dictionary<int, string> Cwa;
    private static readonly Dictionary<string, Palette> Palettes;
    private static readonly HashSet<int> RainIntensity;
    private static readonly HashSet<string> GenericRain;
    private static readonly Rule[] Rules;

    static WeatherConditions()
    {
        using var stream = typeof(WeatherConditions).Assembly.GetManifestResourceStream("WeatherReport.WeatherConditions")
            ?? throw new InvalidOperationException("找不到內建天氣代碼對照表。");
        using var document = JsonDocument.Parse(stream);
        var catalog = document.RootElement;
        Wmo = catalog.GetProperty("wmo").EnumerateObject().ToDictionary(
            entry => int.Parse(entry.Name, CultureInfo.InvariantCulture),
            entry => new Weather(entry.Value[0].GetString()!, entry.Value[1].GetString()!));
        Cwa = catalog.GetProperty("cwa").EnumerateObject().SelectMany(entry =>
            entry.Value.EnumerateArray().Select(code => (Code: code.GetInt32(), Art: entry.Name)))
            .ToDictionary(entry => entry.Code, entry => entry.Art);
        Palettes = catalog.GetProperty("palettes").EnumerateObject().ToDictionary(entry => entry.Name,
            entry => new Palette(ColorAt(entry.Value, 0), ColorAt(entry.Value, 1), ColorAt(entry.Value, 2)));
        RainIntensity = catalog.GetProperty("rainIntensityCodes").EnumerateArray().Select(value => value.GetInt32()).ToHashSet();
        GenericRain = catalog.GetProperty("genericRainArt").EnumerateArray().Select(value => value.GetString()!).ToHashSet();
        Rules = catalog.GetProperty("explicitWeather").EnumerateArray().Select(entry =>
            new Rule(entry[0].EnumerateArray().Select(word => word.GetString()!).ToArray(), entry[1].GetString()!)).ToArray();

        static Color ColorAt(JsonElement values, int index) => ColorTranslator.FromHtml(values[index].GetString()!);
    }

    internal static int? Code(string? value) =>
        double.TryParse(value, NumberStyles.Float, CultureInfo.InvariantCulture, out double code) &&
        double.IsFinite(code) && code is >= 0 and <= int.MaxValue && code == Math.Truncate(code) ? (int)code : null;

    internal static string OpenMeteoDescription(int? code) => code is int value && Wmo.TryGetValue(value, out var weather)
        ? weather.Text : "—";

    internal static bool HasDescription(string condition) => condition.Trim() is not ("" or "-" or "—");

    internal static Appearance For(string condition, int? cwaCode, int? meteoCode)
    {
        condition = condition.Trim();
        var model = meteoCode is int value ? Wmo.GetValueOrDefault(value) : null;
        if (cwaCode is null && model is not null && (!HasDescription(condition) || condition == model.Text))
            return Describe(model.Art);

        if (condition.Contains("冰雹"))
            return Describe(ContainsAny(condition, "大冰雹", "強冰雹") ? "severe-hail-storm" : "hail-storm");
        if (condition.Contains('雷'))
        {
            if (condition.Contains('霧')) return Describe("storm-fog");
            return Describe(ContainsAny(condition, "大雷", "強雷", "劇烈雷", "暴雨", "豪雨", "強降雨") ? "severe-storm" : "storm");
        }
        foreach (var rule in Rules)
            if (ContainsAny(condition, rule.Words)) return Describe(rule.Art);

        var art = cwaCode is int cwa ? Cwa.GetValueOrDefault(cwa) : null;
        if (cwaCode == 23 && condition.Contains('雪') && !condition.Contains('雨')) art = "snow";
        art ??= TextArt(condition);
        return model is not null && meteoCode is int code && GenericRain.Contains(art) && RainIntensity.Contains(code)
            ? Describe(model.Art, model.Text) : Describe(art);
    }

    private static string TextArt(string condition)
    {
        if (condition.Contains('霧')) return condition.Contains('雨') ? "showers-fog" : condition.Contains('晴') ? "sun-fog" : "fog";
        if (condition.Contains('雪')) return "snow";
        if (condition.Contains('雨')) return condition.Contains('晴') ? "sun-showers" : condition.Contains("局部") ? "local-showers" : "rain";
        if (condition.Contains('晴')) return condition.Contains('雲') || condition.Contains('陰') ? "partly-cloudy" : "sunny";
        if (condition.StartsWith('陰') || condition.Contains('陰') && !condition.Contains('雲')) return "overcast";
        return condition.Contains('雲') ? "cloudy" : "unknown";
    }

    private static bool ContainsAny(string condition, params string[] words) =>
        words.Any(word => condition.Contains(word, StringComparison.Ordinal));

    private static Appearance Describe(string art, string detail = "")
    {
        var palette = Palettes[art];
        return new Appearance(art, detail, palette.Background, palette.Decoration, palette.Accent);
    }
}
