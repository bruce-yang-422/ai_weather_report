namespace WeatherReport;

internal sealed record ForecastDay(DateOnly Date, double? High, double? Low, double? FeelHigh, double? FeelLow,
    double? Rain, double? Humidity, double? Wind, string Condition, string Detail, int? CwaCode = null, int? MeteoCode = null)
{
    internal bool HasForecast => High.HasValue || Low.HasValue || FeelHigh.HasValue || FeelLow.HasValue || Rain.HasValue ||
        Humidity.HasValue || Wind.HasValue || CwaCode.HasValue || WeatherConditions.HasDescription(Condition);

    internal static ForecastDay Missing(DateOnly date) => new(date, null, null, null, null, null, null, null, "", "");
}
