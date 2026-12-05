using System.Globalization;
using System.Text;
using System.Text.Json;
using System.Xml;
using System.Xml.Linq;

namespace WeatherReport;

internal static class DailySchedule
{
    internal const string Key = "daily_schedule_times";
    private static readonly XNamespace Ns = "http://schemas.microsoft.com/windows/2004/02/mit/task";

    internal static TimeOnly[] Read(Dictionary<string, JsonElement> settings) =>
        settings.TryGetValue(Key, out var value) ? Parse(value) : [new TimeOnly(8, 0)];

    internal static TimeOnly[] Parse(JsonElement value)
    {
        if (value.ValueKind != JsonValueKind.Array)
            throw new InvalidDataException("排程時間必須是清單，例如 [\"08:00\", \"18:30\"]。");
        var times = value.Items().Select(item =>
            TimeOnly.TryParseExact(item.Str(), "HH:mm", CultureInfo.InvariantCulture, DateTimeStyles.None, out var time)
                ? time : throw new InvalidDataException("排程時間請使用 24 小時制 HH:mm。")).Distinct().Order().ToArray();
        if (times.Length is 0 or > 48)
            throw new InvalidDataException("請設定 1 到 48 個每日執行時間。");
        return times;
    }

    internal static JsonElement ToJson(IEnumerable<TimeOnly> times) =>
        JsonSerializer.SerializeToElement(times.Distinct().Order().Select(Format).ToArray());

    internal static string Format(TimeOnly time) => time.ToString("HH:mm", CultureInfo.InvariantCulture);

    internal static XDocument BuildXml(string exe, string userSid, IEnumerable<TimeOnly> times, DateOnly today)
    {
        return new XDocument(new XDeclaration("1.0", "utf-16", null),
            new XElement(Ns + "Task", new XAttribute("version", "1.2"),
                new XElement(Ns + "RegistrationInfo", new XElement(Ns + "Description", "Publish the daily weather report to Telegram.")),
                new XElement(Ns + "Triggers", times.Select(time => new XElement(Ns + "CalendarTrigger",
                    new XElement(Ns + "StartBoundary", today.ToDateTime(time).ToString("yyyy-MM-dd'T'HH:mm:ss", CultureInfo.InvariantCulture)),
                    new XElement(Ns + "Enabled", true),
                    new XElement(Ns + "ScheduleByDay", new XElement(Ns + "DaysInterval", 1))))),
                new XElement(Ns + "Principals", new XElement(Ns + "Principal", new XAttribute("id", "Author"),
                    new XElement(Ns + "UserId", userSid), new XElement(Ns + "LogonType", "InteractiveToken"),
                    new XElement(Ns + "RunLevel", "LeastPrivilege"))),
                new XElement(Ns + "Settings",
                    new XElement(Ns + "MultipleInstancesPolicy", "IgnoreNew"),
                    new XElement(Ns + "DisallowStartIfOnBatteries", false),
                    new XElement(Ns + "StopIfGoingOnBatteries", false),
                    new XElement(Ns + "StartWhenAvailable", true),
                    new XElement(Ns + "Enabled", true),
                    new XElement(Ns + "WakeToRun", true),
                    new XElement(Ns + "ExecutionTimeLimit", "PT2H")),
                new XElement(Ns + "Actions", new XAttribute("Context", "Author"),
                    new XElement(Ns + "Exec", new XElement(Ns + "Command", exe),
                        new XElement(Ns + "Arguments", "--run"),
                        new XElement(Ns + "WorkingDirectory", Path.GetDirectoryName(exe)!)))));
    }

    internal static void SaveXml(XDocument definition, string path)
    {
        // schtasks /XML reliably reads UTF-16 LE with a BOM, as used by Windows task exports.
        using var writer = XmlWriter.Create(path, new XmlWriterSettings { Encoding = Encoding.Unicode, Indent = true });
        definition.Save(writer);
    }

    internal static (bool Enabled, TimeOnly[] Times) ReadXml(string xml)
    {
        var root = XDocument.Parse(xml.Trim().TrimStart('\uFEFF')).Root!;
        bool enabled = (string?)root.Element(Ns + "Settings")?.Element(Ns + "Enabled") != "false";
        var times = (root.Element(Ns + "Triggers")?.Elements(Ns + "CalendarTrigger") ?? [])
            .Where(trigger => (string?)trigger.Element(Ns + "Enabled") != "false")
            .Select(trigger => (string?)trigger.Element(Ns + "StartBoundary"))
            .Where(value => value is { Length: >= 16 })
            .Select(value => TimeOnly.ParseExact(value!.Substring(11, 5), "HH:mm", CultureInfo.InvariantCulture))
            .Distinct().Order().ToArray();
        return (enabled, times);
    }
}
