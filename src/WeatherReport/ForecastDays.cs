using System.Globalization;
using System.Text.Json;

namespace WeatherReport;

internal static class ForecastDays
{
    internal const string Key = "forecast_days";
    internal const int Minimum = 3;
    internal const int Maximum = 15;
    internal const int Default = 7;
    internal const string RangeMessage = "預報天數請填 3 至 15 之間的整數。";

    internal static int Read(Dictionary<string, JsonElement> settings) =>
        TryParse(settings.GetValueOrDefault(Key).Str(), out int days) ? days : Default;

    internal static bool TryParse(string text, out int days) =>
        int.TryParse(text, NumberStyles.Integer, CultureInfo.InvariantCulture, out days) && days is >= Minimum and <= Maximum;
}
