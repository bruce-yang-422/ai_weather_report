using System.Drawing;
using System.Drawing.Drawing2D;
using System.Drawing.Imaging;
using System.Drawing.Text;
using System.Globalization;
using SkiaSharp;
using Svg.Skia;

namespace WeatherReport;

internal sealed class WeatherDashboard(Graphics graphics, FontFamily family, WeatherReportTheme theme) : IDisposable
{
    internal const int Width = 1080;
    internal const int Scale = 2;
    private const int Margin = 44, ContentWidth = Width - 2 * Margin, RowHeight = 36;
    private const string Weekdays = "日一二三四五六";
    private static readonly CultureInfo Invariant = CultureInfo.InvariantCulture;
    private static readonly Color CardMuted = Color.FromArgb(223, 234, 242);
    private readonly Dictionary<(float Size, bool Bold), Font> fonts = [];
    private WeatherReportDataColors Data => theme.Data;

    internal sealed record Layout(int ChartTop, int ChartHeight, int TableTop, int TableBottom, int ImageHeight);

    internal static Layout Arrange(int count)
    {
        const int chartTop = 396;
        const int chartGap = 22, tableHeader = 97, footer = 61;
        int tableHeight = tableHeader + RowHeight * Math.Max(1, count);
        int chartHeight = Math.Min(count <= 5 ? 394 : count <= 10 ? 454 : 476,
            Width * 3 / 2 - chartTop - chartGap - tableHeight - footer);
        int tableTop = chartTop + chartHeight + chartGap;
        int tableBottom = tableTop + tableHeight;
        return new Layout(chartTop, chartHeight, tableTop, tableBottom, tableBottom + footer);
    }

    internal static string DayLabel(DateOnly date) => $"{date:MM/dd}（{Weekdays[(int)date.DayOfWeek]}）";

    internal static string HorizonLabel(int available, int requested) => available == requested
        ? $"{available} 天預報" : $"{requested} 天預報・取得 {available} 天";

    internal static void Draw(string path, string region, IReadOnlyList<ForecastDay> days, DateOnly start,
        int requested, string source, string fontPath, string? previewLabel = null)
    {
        var layout = Arrange(days.Count);
        var today = days.FirstOrDefault(day => day.Date == start);
        var theme = WeatherReportTheme.For(today?.High);
        using var bitmap = new Bitmap(Width * Scale, layout.ImageHeight * Scale, PixelFormat.Format32bppArgb);
        using var graphics = Graphics.FromImage(bitmap);
        graphics.Clear(theme.Background);
        graphics.ScaleTransform(Scale, Scale);
        graphics.SmoothingMode = SmoothingMode.AntiAlias;
        graphics.PixelOffsetMode = PixelOffsetMode.HighQuality;
        graphics.InterpolationMode = InterpolationMode.HighQualityBicubic;
        graphics.TextRenderingHint = TextRenderingHint.AntiAliasGridFit;

        using var customFonts = new PrivateFontCollection();
        if (File.Exists(fontPath))
        {
            try { customFonts.AddFontFile(fontPath); }
            catch (Exception error) when (error is ArgumentException or System.Runtime.InteropServices.ExternalException)
            { Program.Log("無法載入指定字型，改用 Windows 字型。"); }
        }
        using var customFamily = customFonts.Families.FirstOrDefault();
        using var systemFamily = new FontFamily("Microsoft JhengHei");
        using var report = new WeatherDashboard(graphics, customFamily ?? systemFamily, theme);
        report.Header(previewLabel ?? "天氣預報", region, start, days.Count(day => day.HasForecast), requested, today?.High);

        var tomorrow = start.AddDays(1);
        report.WeatherCard(Margin, start, today, "今日");
        report.WeatherCard(Width / 2 + 10, tomorrow, days.FirstOrDefault(day => day.Date == tomorrow), "明日");
        var temperatures = days.SelectMany(day => new[] { day.High, day.Low, day.FeelHigh, day.FeelLow }).OfType<double>().ToArray();
        var range = TemperatureScale(temperatures);
        report.Trends(days, layout.ChartTop, layout.ChartHeight, range);
        report.DailyTable(layout.TableTop, layout.TableBottom, days, start);
        report.Text($"資料來源  {source}", Margin + 4, layout.TableBottom + 28, 17, theme.Data.Muted);
        report.Text("氣溫 °C　／　機率與濕度 %", Width - Margin - 4, layout.TableBottom + 28, 16, theme.Data.Muted, align: StringAlignment.Far);

        string temporary = path + "." + Guid.NewGuid().ToString("N") + ".tmp";
        try
        {
            bitmap.Save(temporary, ImageFormat.Png);
            File.Move(temporary, path, overwrite: true);
        }
        finally { if (File.Exists(temporary)) File.Delete(temporary); }
    }

    private void Header(string title, string region, DateOnly date, int available, int requested, double? maximum)
    {
        var banner = new Rectangle(0, 0, Width, 112);
        using var gradient = new LinearGradientBrush(banner, theme.HeaderStart, theme.HeaderEnd, LinearGradientMode.Horizontal);
        graphics.FillRectangle(gradient, banner);
        if (theme.HeaderArt is string art)
        {
            DrawSvg($"WeatherReport.ReportArt.{art}.svg", 380, 0, 552, banner.Height);
            Line(0, banner.Height - 1, Width, banner.Height - 1, theme.Grid, 2);
        }
        Text(title, Margin, 34, 20, theme.HeaderAccent, bold: true);
        if (maximum is double high && double.IsFinite(high))
        {
            Box(146, 21, 65, 26, Color.FromArgb(34, Color.White), 13);
            Text(theme.Label, 178.5f, 34, 15, Color.White, bold: true, align: StringAlignment.Center);
        }
        Text(region, Margin, 78, 43, Color.White, bold: true, width: 670);
        Text($"{date:yyyy/MM/dd}（{Weekdays[(int)date.DayOfWeek]}）", Width - Margin, 40, 23,
            Color.White, bold: true, align: StringAlignment.Far);
        Text(HorizonLabel(available, requested), Width - Margin, 78, 18, theme.HeaderAccent, align: StringAlignment.Far);
    }

    private void WeatherCard(float x, DateOnly date, ForecastDay? day, string title)
    {
        const float top = 128, width = (ContentWidth - 20) / 2, height = 246;
        string condition = day?.Condition.Trim() ?? "";
        var appearance = WeatherConditions.For(condition, day?.CwaCode, day?.MeteoCode);
        Box(x, top, width, height, appearance.Background, 21, theme.HeaderArt is null ? null : theme.Grid);
        if (appearance.Art != "unknown")
            DrawSvg($"WeatherReport.WeatherArt.{appearance.Art}.svg", x + width - 200, top + 55, 180, 136);
        Box(x + 26, top + 21, 71, 32, appearance.Decoration, 16);
        Text(title, x + 62, top + 37, 18, appearance.Accent, bold: true, align: StringAlignment.Center);
        Text(DayLabel(date), x + width - 26, top + 37, 17, CardMuted, align: StringAlignment.Far);

        string description = WeatherConditions.HasDescription(condition) ? condition
            : day?.HasForecast == true ? "暫無天氣描述" : "暫無預報";
        Text(description, x + 26, top + 84, 25, Color.White, bold: true, width: 305);
        string temperature = day?.Low is null && day?.High is null ? "—" : $"{Number(day?.Low)} / {HighNumber(day?.High)}°C";
        Text(temperature, x + 24, top + 138, temperature.Length > 11 ? 43 : 52, Color.White, bold: true, width: 290);
        Text("最低 / 最高氣溫", x + 27, top + 175, 16, CardMuted);
        if (appearance.Detail.Length > 0)
            Text($"雨勢 {appearance.Detail}", x + 164, top + 175, 16, appearance.Accent, bold: true);
        Line(x + 26, top + 195, x + width - 26, top + 195, appearance.Decoration, 2);
        Text("降雨機率", x + 26, top + 220, 17, CardMuted);
        Text(Number(day?.Rain, "%"), x + 111, top + 220, 24, appearance.Accent, bold: true);
        Line(x + 211, top + 208, x + 211, top + 232, appearance.Decoration, 2);
        Text("日夜體感", x + 232, top + 220, 17, CardMuted);
        Text(TemperaturePair(day?.FeelHigh, day?.FeelLow, "°C"), x + 315, top + 220, 22, Color.White, bold: true);
    }

    private void Trends(IReadOnlyList<ForecastDay> days, int top, int height,
        (double Minimum, double Maximum, double Step) range)
    {
        const float left = 119, right = 1003;
        int bottom = top + height;
        int count = days.Count;
        float spacing = (right - left) / Math.Max(1, count);
        float X(int i) => left + (i + .5f) * spacing;
        Box(Margin, top, ContentWidth, height, theme.Panel, 22, theme.Grid);
        Text("氣溫趨勢", 70, top + 33, 26, theme.Accent, bold: true);
        Text("°C", 191, top + 34, 16, Data.Muted);
        Legend(482, "最高溫", Data.High, DashStyle.Solid);
        Legend(601, "最低溫", Data.Low, DashStyle.Solid);
        Legend(720, "日間體感", Data.DayFeel, DashStyle.Dash);
        Legend(859, "夜間體感", Data.NightFeel, DashStyle.Dot);

        float tempTop = top + 70, tempBottom = bottom - 210;
        float Y(double value) => tempBottom - (float)((value - range.Minimum) / (range.Maximum - range.Minimum)) * (tempBottom - tempTop);
        for (double tick = range.Minimum; tick <= range.Maximum + range.Step / 100; tick += range.Step)
        {
            float y = Y(tick);
            Line(left, y, right, y, theme.Grid);
            Text(tick.ToString("0.#", Invariant), left - 13, y, 16, Data.Muted, align: StringAlignment.Far);
        }

        if (count > 0)
        {
            using var band = new SolidBrush(theme.Band);
            var highPoints = new List<PointF>();
            var lowPoints = new List<PointF>();
            for (int i = 0; i < count; i++)
            {
                var day = days[i];
                if (day.High is double high && day.Low is double low)
                {
                    highPoints.Add(new PointF(X(i), Y(high)));
                    lowPoints.Add(new PointF(X(i), Y(low)));
                }
                else FillBand();
            }
            FillBand();
            Plot(day => day.FeelHigh, Data.DayFeel, DashStyle.Dash, 2.2f);
            Plot(day => day.FeelLow, Data.NightFeel, DashStyle.Dot, 2.2f);
            Plot(day => day.High, Data.High, DashStyle.Solid, 3);
            Plot(day => day.Low, Data.Low, DashStyle.Solid, 3);

            void FillBand()
            {
                if (highPoints.Count >= 2)
                {
                    lowPoints.Reverse();
                    graphics.FillPolygon(band, [.. highPoints, .. lowPoints]);
                }
                highPoints.Clear();
                lowPoints.Clear();
            }
        }

        Line(70, bottom - 188, right, bottom - 188, theme.Grid);
        Text("降雨機率", 70, bottom - 166, 24, theme.Accent, bold: true);
        Text("%", 178, bottom - 166, 16, Data.Muted);
        float rainBottom = bottom - 57;
        const float rainHeight = 86;
        for (int tick = 0; tick <= 100; tick += 25)
        {
            float y = rainBottom - tick * rainHeight / 100;
            Line(left, y, right, y, theme.Grid);
            Text(tick.ToString(Invariant), left - 13, y, 16, Data.Muted, align: StringAlignment.Far);
        }
        float barWidth = Math.Min(52, spacing * .48f);
        for (int i = 0; i < count; i++)
        {
            var day = days[i];
            float x = X(i);
            double? rain = day.Rain is double value ? Math.Clamp(value, 0, 100) : null;
            float bar = (float)(rain ?? 0) * rainHeight / 100;
            if (bar > 0) Box(x - barWidth / 2, rainBottom - bar, barWidth, bar, Data.Rain, Math.Min(5, bar / 2));
            Text(Number(rain, "%"), x, rainBottom - bar - 11, 16, rain.HasValue ? Data.Rain : Data.Muted, bold: rain.HasValue, align: StringAlignment.Center);
            Text($"{day.Date:MM/dd}", x, bottom - 38, 17, Data.Muted, align: StringAlignment.Center);
            Text($"週{Weekdays[(int)day.Date.DayOfWeek]}", x, bottom - 17, 15, Data.Muted, align: StringAlignment.Center);
        }

        void Legend(float x, string label, Color color, DashStyle style)
        {
            Line(x, top + 33, x + 26, top + 33, color, 3, style);
            Text(label, x + 34, top + 33, 17, Data.Muted);
        }

        void Plot(Func<ForecastDay, double?> measure, Color color, DashStyle dash, float width)
        {
            using var pen = new Pen(color, width) { DashStyle = dash, StartCap = LineCap.Round, EndCap = LineCap.Round };
            using var brush = new SolidBrush(color);
            PointF? previous = null;
            for (int i = 0; i < count; i++)
            {
                if (measure(days[i]) is not double value) { previous = null; continue; }
                var point = new PointF(X(i), Y(value));
                if (previous is PointF last) graphics.DrawLine(pen, last, point);
                float radius = dash == DashStyle.Solid ? 2.4f : 1.6f;
                graphics.FillEllipse(brush, point.X - radius, point.Y - radius, radius * 2, radius * 2);
                previous = point;
            }
        }
    }

    private void DailyTable(int top, int bottom, IReadOnlyList<ForecastDay> days, DateOnly today)
    {
        Box(Margin, top, ContentWidth, bottom - top, theme.Panel, 22, theme.Grid);
        Text("逐日預報", 70, top + 33, 26, theme.Accent, bold: true);
        Box(62, top + 59, 956, 32, theme.Band, 7);
        var headings = new (string Label, float X, StringAlignment Align)[]
        {
            ("日期", 74, StringAlignment.Near), ("天氣", 235, StringAlignment.Near),
            ("最高溫", 498, StringAlignment.Center), ("最低溫", 604, StringAlignment.Center),
            ("體感（日/夜）", 721, StringAlignment.Center), ("降雨", 851, StringAlignment.Center),
            ("濕度", 971, StringAlignment.Center)
        };
        foreach (var (label, x, align) in headings) Text(label, x, top + 75, 17, Data.Muted, bold: true, align: align);
        for (int i = 0; i < days.Count; i++)
        {
            var day = days[i];
            bool current = day.Date == today;
            float y = top + 108 + i * RowHeight;
            if (current || i % 2 == 1)
                Box(62, y - 15, 956, 31, current ? theme.Band : theme.Stripe, 7);
            Text(DayLabel(day.Date), 74, y, 17, current ? theme.Accent : Data.Ink, bold: current);
            Text(WeatherConditions.HasDescription(day.Condition) ? day.Condition : day.HasForecast ? "—" : "暫無預報",
                235, y, 18, Data.Ink, width: 214);
            Text(HighNumber(day.High, "°"), 498, y, 18, Data.High, bold: true, align: StringAlignment.Center);
            Text(Number(day.Low, "°"), 604, y, 18, Data.Low, bold: true, align: StringAlignment.Center);
            Text(TemperaturePair(day.FeelHigh, day.FeelLow, "°"), 721, y, 17, Data.Muted, align: StringAlignment.Center);
            if (day.Rain is double rain)
            {
                Box(807, y - 3, 50, 6, Data.RainTrack, 3);
                float fill = (float)Math.Clamp(rain, 0, 100) / 2;
                if (fill > 0) Box(807, y - 3, fill, 6, Data.Rain, Math.Min(3, fill / 2));
            }
            Text(Number(day.Rain, "%"), 916, y, 17, Data.Rain, bold: true, align: StringAlignment.Far);
            Text(Number(day.Humidity, "%"), 971, y, 17, Data.Muted, align: StringAlignment.Center);
        }
    }

    private static (double Minimum, double Maximum, double Step) TemperatureScale(double[] values)
    {
        if (values.Length == 0) return (0, 40, 10);
        double minimum = values.Min(), maximum = values.Max();
        double padding = Math.Max(1, (maximum - minimum) * .09);
        double ideal = (maximum - minimum + 2 * padding) / 5;
        double magnitude = Math.Pow(10, Math.Floor(Math.Log10(ideal)));
        double step = new[] { 1, 2, 2.5, 5, 10 }.Select(factor => factor * magnitude).First(candidate => candidate >= ideal);
        return (Math.Floor((minimum - padding) / step) * step, Math.Ceiling((maximum + padding) / step) * step, step);
    }

    private void DrawSvg(string resourceName, float x, float y, int width, int height)
    {
        using var resource = typeof(WeatherDashboard).Assembly.GetManifestResourceStream(resourceName)
            ?? throw new InvalidOperationException($"找不到內建圖示 {resourceName}。");
        using var svg = new SKSvg();
        var picture = svg.Load(resource) ?? throw new InvalidOperationException($"無法載入圖示 {resourceName}。");
        using var pixels = new SKBitmap(width * Scale, height * Scale, SKColorType.Bgra8888, SKAlphaType.Premul);
        using var canvas = new SKCanvas(pixels);
        canvas.Clear(SKColors.Transparent);
        canvas.Scale(Scale);
        canvas.DrawPicture(picture);
        canvas.Flush();
        using var image = SKImage.FromBitmap(pixels);
        using var encoded = image.Encode(SKEncodedImageFormat.Png, 100);
        using var png = encoded.AsStream();
        using var bitmap = new Bitmap(png);
        graphics.DrawImage(bitmap, new RectangleF(x, y, width, height));
    }

    private void Text(string value, float x, float y, float size, Color color, bool bold = false,
        StringAlignment align = StringAlignment.Near, float width = 0)
    {
        if (!fonts.TryGetValue((size, bold), out var font))
            fonts[(size, bold)] = font = new Font(family, size, bold ? FontStyle.Bold : FontStyle.Regular, GraphicsUnit.Pixel);
        using var brush = new SolidBrush(color);
        using var format = new StringFormat { Alignment = align, LineAlignment = StringAlignment.Center,
            Trimming = StringTrimming.EllipsisCharacter, FormatFlags = StringFormatFlags.NoWrap };
        if (width > 0) graphics.DrawString(value, font, brush, new RectangleF(x, y - size, width, size * 2), format);
        else graphics.DrawString(value, font, brush, new PointF(x, y), format);
    }

    private void Box(float x, float y, float width, float height, Color color, float radius, Color? border = null)
    {
        using var brush = new SolidBrush(color);
        using var box = new GraphicsPath();
        float size = Math.Min(radius * 2, Math.Min(width, height));
        box.AddArc(x, y, size, size, 180, 90);
        box.AddArc(x + width - size, y, size, size, 270, 90);
        box.AddArc(x + width - size, y + height - size, size, size, 0, 90);
        box.AddArc(x, y + height - size, size, size, 90, 90);
        box.CloseFigure();
        graphics.FillPath(brush, box);
        if (border is Color outline)
        {
            using var pen = new Pen(outline);
            graphics.DrawPath(pen, box);
        }
    }

    private void Line(float x1, float y1, float x2, float y2, Color color, float width = 1, DashStyle dash = DashStyle.Solid)
    {
        using var pen = new Pen(color, width) { StartCap = LineCap.Round, EndCap = LineCap.Round, DashStyle = dash };
        graphics.DrawLine(pen, x1, y1, x2, y2);
    }

    private static string Number(double? value, string unit = "") => value?.ToString("0", Invariant) is { } text ? text + unit : "—";
    private static string HighNumber(double? value, string unit = "")
    {
        // Keep the visible maximum on the same side of the cutoff as its theme.
        if (value is double high && WeatherReportTheme.For(high) != WeatherReportTheme.For(Math.Round(high, MidpointRounding.AwayFromZero)))
            return high.ToString("0.###", Invariant) + unit;
        return Number(value, unit);
    }
    private static string TemperaturePair(double? first, double? second, string unit) => first is null && second is null
        ? "—" : $"{Number(first)} / {Number(second)}{unit}";

    public void Dispose()
    {
        foreach (var font in fonts.Values) font.Dispose();
    }
}
