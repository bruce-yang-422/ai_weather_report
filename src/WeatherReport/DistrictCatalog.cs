using System.Text.Json;
using System.Text.Json.Serialization;

namespace WeatherReport;

internal sealed record District(
    [property: JsonPropertyName("name")] string Name,
    [property: JsonPropertyName("latitude")] double Latitude,
    [property: JsonPropertyName("longitude")] double Longitude);

internal sealed record ForecastCity(
    [property: JsonPropertyName("name")] string Name,
    [property: JsonPropertyName("short")] string ShortDataset,
    [property: JsonPropertyName("week")] string WeekDataset,
    [property: JsonPropertyName("districts")] District[] Districts)
{
    public override string ToString() => Name;
}

internal static class DistrictCatalog
{
    private const string CityOrder = "臺北市 新北市 基隆市 桃園市 新竹市 新竹縣 苗栗縣 臺中市 彰化縣 南投縣 雲林縣 嘉義市 嘉義縣 臺南市 高雄市 屏東縣 宜蘭縣 花蓮縣 臺東縣 澎湖縣 金門縣 連江縣";
    internal static IReadOnlyList<ForecastCity> Cities { get; } = Load();

    internal static bool SameName(string left, string right) =>
        string.Equals(left.Replace('台', '臺'), right.Replace('台', '臺'), StringComparison.Ordinal);

    internal static ForecastCity? FindCity(string name) => Cities.FirstOrDefault(city => SameName(city.Name, name));

    private static ForecastCity[] Load()
    {
        using var stream = typeof(DistrictCatalog).Assembly.GetManifestResourceStream("WeatherReport.DistrictCatalog")
            ?? throw new InvalidDataException("找不到臺灣行政區資料。");
        var cities = JsonSerializer.Deserialize<ForecastCity[]>(stream)
            ?? throw new InvalidDataException("無法讀取臺灣行政區資料。");
        var names = CityOrder.Split(' ');
        return cities.OrderBy(city => Array.IndexOf(names, city.Name)).ToArray();
    }
}
