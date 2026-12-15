using System.Drawing;

namespace WeatherReport;

internal sealed record WeatherReportDataColors(Color Ink, Color Muted, Color High, Color Low,
    Color DayFeel, Color NightFeel, Color Rain, Color RainTrack);

internal sealed record WeatherReportTheme(string Label, Color HeaderStart, Color HeaderEnd, Color HeaderAccent,
    Color Background, Color Panel, Color Grid, Color Accent, Color Band, Color Stripe,
    WeatherReportDataColors Data, string? HeaderArt)
{
    private static readonly WeatherReportDataColors StandardData = DataColors("#142A40", "#465F76", "#BD461F",
        "#19629A", "#855316", "#4B527F", "#137C91", "#D9E9F0");

    private static readonly WeatherReportTheme Frost = Palette("末世",
        headerStart: "#081925", headerEnd: "#163349", headerAccent: "#CCF5FF",
        background: "#0B1521", panel: "#111F2C", grid: "#344C60", accent: "#A9EBF7", band: "#203849", stripe: "#172B39",
        data: DataColors("#ECF7FF", "#ADC5D6", "#FFAD85", "#75DDF1", "#FFE6A9", "#D4BDFF", "#7ED7EE", "#395669"),
        headerArt: "frost");

    private static readonly WeatherReportTheme Cold = Palette("寒冷",
        headerStart: "#153D69", headerEnd: "#236087", headerAccent: "#C8EDFF",
        background: "#EAF3FA", panel: "#FBFDFF", grid: "#CFDFED", accent: "#205E90", band: "#E0EDF9", stripe: "#F2F7FD");

    private static readonly WeatherReportTheme Comfortable = Palette("舒適",
        headerStart: "#16473F", headerEnd: "#236957", headerAccent: "#C6F6DF",
        background: "#ECF5EF", panel: "#FCFEFC", grid: "#D2E4D9", accent: "#17634F", band: "#E1F1E8", stripe: "#F2F8F4");

    private static readonly WeatherReportTheme Hot = Palette("炎熱",
        headerStart: "#683617", headerEnd: "#96511E", headerAccent: "#FFE7B5",
        background: "#FFF1DC", panel: "#FFFCF7", grid: "#EADBC2", accent: "#86460F", band: "#F8E8CD", stripe: "#FBF3E4");

    private static readonly WeatherReportTheme Scorching = Palette("酷熱",
        headerStart: "#611F39", headerEnd: "#922949", headerAccent: "#FFDAE3",
        background: "#FDECF0", panel: "#FFFBFC", grid: "#EED5DD", accent: "#95284C", band: "#F7E1E8", stripe: "#FCF0F3");

    private static readonly WeatherReportTheme Ember = Palette("末世",
        headerStart: "#2A1412", headerEnd: "#552519", headerAccent: "#FFDBB8",
        background: "#1C1110", panel: "#281815", grid: "#5C3B34", accent: "#FFC091", band: "#4A2B24", stripe: "#341F1A",
        data: DataColors("#FFF3E8", "#DCC0B2", "#FF9774", "#86DCEC", "#FFDA9A", "#E5B6F5", "#86DBE1", "#62483F"),
        headerArt: "ember");

    internal static WeatherReportTheme For(double? maximum) => maximum switch
    {
        null => Comfortable,
        double value when !double.IsFinite(value) => Comfortable,
        < 5 => Frost,
        <= 12 => Cold,
        < 26 => Comfortable,
        < 32 => Hot,
        > 38 => Ember,
        _ => Scorching
    };

    private static WeatherReportTheme Palette(string label, string headerStart, string headerEnd, string headerAccent,
        string background, string panel, string grid, string accent, string band, string stripe,
        WeatherReportDataColors? data = null, string? headerArt = null) =>
        new(label, Hex(headerStart), Hex(headerEnd), Hex(headerAccent), Hex(background), Hex(panel), Hex(grid),
            Hex(accent), Hex(band), Hex(stripe), data ?? StandardData, headerArt);

    private static WeatherReportDataColors DataColors(string ink, string muted, string high, string low, string dayFeel,
        string nightFeel, string rain, string rainTrack) =>
        new(Hex(ink), Hex(muted), Hex(high), Hex(low), Hex(dayFeel), Hex(nightFeel), Hex(rain), Hex(rainTrack));

    private static Color Hex(string value) => ColorTranslator.FromHtml(value);
}
