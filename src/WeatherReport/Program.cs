using System.Diagnostics;
using System.Security.Principal;
using System.Text.Json;
using Microsoft.Data.Sqlite;
using Avalonia;

namespace WeatherReport;

internal static class Program
{
    internal static readonly string Data = Environment.GetEnvironmentVariable("WEATHER_REPORT_DATA")
        ?? Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData), "WeatherReport.CSharp");
    private const string TaskName = "Weather Report CSharp - Daily 0800";

    [STAThread]
    static int Main(string[] args)
    {
        Directory.CreateDirectory(Data);
        if (args is ["--run"] or ["--generate"] or ["--offline"])
        {
            try
            {
                new WeatherJob().Run(args[0] == "--run", args[0] == "--offline").GetAwaiter().GetResult();
                return 0;
            }
            catch (Exception error)
            {
                Log(error.Message);
                return 1;
            }
        }
        if (args is ["--import", var path])
        {
            try { Settings.Import(path); return 0; }
            catch (Exception error) { Log(error.Message); return 1; }
        }
        if (args is ["--export", var destination])
        {
            try { Settings.Export(destination, false); return 0; }
            catch (Exception error) { Log(error.Message); return 1; }
        }

        return AppBuilder.Configure<WeatherApplication>().UsePlatformDetect().StartWithClassicDesktopLifetime(args);
    }

    internal static void Log(string message) =>
        File.AppendAllText(Path.Combine(Data, "weather.log"), $"{DateTimeOffset.Now:O} {message}{Environment.NewLine}");

    internal static async Task<string> SetSchedule(bool enabled)
    {
        if (enabled)
        {
            var times = DailySchedule.Read(Settings.Read());
            await RegisterSchedule(times);
            return $"已開啟自動執行（{string.Join("、", times.Select(DailySchedule.Format))}）。";
        }
        var task = await QuerySchedule();
        if (task is null) return "找不到 C# 自動排程。";
        if (!task.Value.Enabled) return "自動排程已關閉。";
        var (code, message) = await Schedule("/Change", "/TN", TaskName, "/Disable");
        if (code != 0) throw new InvalidOperationException($"排程操作失敗：{message}");
        return "已關閉自動執行。";
    }

    internal static async Task<(bool Enabled, TimeOnly[] Times)?> QuerySchedule()
    {
        var (code, message) = await Schedule("/Query", "/TN", TaskName, "/XML");
        return code == 0 ? DailySchedule.ReadXml(message) : null;
    }

    internal static async Task ApplyScheduleIfEnabled(TimeOnly[] times)
    {
        var task = await QuerySchedule();
        if (task is { Enabled: true } && !task.Value.Times.SequenceEqual(times))
            await RegisterSchedule(times);
    }

    private static async Task RegisterSchedule(TimeOnly[] times)
    {
        var exe = Environment.ProcessPath!;
        if (Path.GetFileNameWithoutExtension(exe).Equals("dotnet", StringComparison.OrdinalIgnoreCase)
            || !string.IsNullOrEmpty(Environment.GetEnvironmentVariable("WEATHER_REPORT_DATA")))
            throw new InvalidOperationException("請用 WeatherReport.exe 和預設資料目錄啟用排程。");
        using var identity = WindowsIdentity.GetCurrent();
        string sid = identity.User?.Value ?? throw new InvalidOperationException("無法辨識目前的 Windows 使用者。");
        string file = Path.Combine(Path.GetTempPath(), $"weather-report-{Guid.NewGuid():N}.xml");
        try
        {
            var definition = DailySchedule.BuildXml(exe, sid, times, DateOnly.FromDateTime(DateTime.Today));
            DailySchedule.SaveXml(definition, file);
            var (code, message) = await Schedule("/Create", "/TN", TaskName, "/XML", file, "/F");
            if (code != 0) throw new InvalidOperationException($"無法套用排程：{message}");
        }
        finally { File.Delete(file); }
    }

    private static async Task<(int Code, string Message)> Schedule(params string[] arguments)
    {
        var info = new ProcessStartInfo("schtasks.exe") { UseShellExecute = false,
            RedirectStandardOutput = true, RedirectStandardError = true, CreateNoWindow = true };
        foreach (var argument in arguments) info.ArgumentList.Add(argument);
        using var process = Process.Start(info)!;
        var stdout = process.StandardOutput.ReadToEndAsync();
        var stderr = process.StandardError.ReadToEndAsync();
        await process.WaitForExitAsync();
        return (process.ExitCode, $"{await stdout} {await stderr}".Trim());
    }
}

internal static class Settings
{
    private static SqliteConnection Open()
    {
        var connection = new SqliteConnection(new SqliteConnectionStringBuilder
        {
            DataSource = Path.Combine(Program.Data, "settings.sqlite")
        }.ToString());
        connection.Open();
        using var command = connection.CreateCommand();
        command.CommandText = "CREATE TABLE IF NOT EXISTS settings (key TEXT PRIMARY KEY, json TEXT NOT NULL)";
        command.ExecuteNonQuery();
        return connection;
    }

    internal static int Import(string path)
    {
        if (Path.GetExtension(path).Equals(".csv", StringComparison.OrdinalIgnoreCase))
            return ImportValues(SettingsCsv.Read(path));
        using var document = JsonDocument.Parse(File.ReadAllText(path));
        if (document.RootElement.ValueKind != JsonValueKind.Object)
            throw new InvalidDataException("設定 JSON 的最外層須為物件。");
        return ImportValues(document.RootElement.EnumerateObject().ToDictionary(entry => entry.Name, entry => entry.Value));
    }

    private static int ImportValues(Dictionary<string, JsonElement> values)
    {
        if (values.ContainsKey(Recipients.LegacyKey))
            throw new InvalidDataException("請用 telegram_recipients 清單設定 Telegram 收件人。");
        if (values.TryGetValue(Recipients.Key, out var recipients))
            values[Recipients.Key] = JsonSerializer.SerializeToElement(Recipients.Parse(recipients));
        if (values.TryGetValue(DailySchedule.Key, out var times))
            values[DailySchedule.Key] = DailySchedule.ToJson(DailySchedule.Parse(times));
        if (values.TryGetValue(ForecastDays.Key, out var horizon))
        {
            if (!ForecastDays.TryParse(horizon.Str(), out int days)) throw new InvalidDataException(ForecastDays.RangeMessage);
            values[ForecastDays.Key] = JsonSerializer.SerializeToElement(days);
        }
        return Write(values);
    }

    internal static void Export(string path, bool includeCredentials)
    {
        var values = Read();
        if (values.Remove(Recipients.LegacyKey, out var legacy) && !values.ContainsKey(Recipients.Key))
            values[Recipients.Key] = JsonSerializer.SerializeToElement(Recipients.Normalize(Recipients.FromLegacy(legacy)));
        if (!includeCredentials)
        {
            values.Remove("cwa_api_key");
            values.Remove("telegram_bot_token");
        }
        if (Path.GetExtension(path).Equals(".csv", StringComparison.OrdinalIgnoreCase))
        {
            SettingsCsv.Write(path, values);
            return;
        }
        File.WriteAllText(path, JsonSerializer.Serialize(values, new JsonSerializerOptions { WriteIndented = true }));

    }

    internal static int Write(IEnumerable<KeyValuePair<string, JsonElement>> entries)
    {
        using var connection = Open();
        using var transaction = connection.BeginTransaction();
        using var command = connection.CreateCommand();
        command.Transaction = transaction;
        command.CommandText = "INSERT INTO settings VALUES ($key, $json) ON CONFLICT(key) DO UPDATE SET json = excluded.json";
        var key = command.Parameters.Add("$key", SqliteType.Text);
        var json = command.Parameters.Add("$json", SqliteType.Text);
        int count = 0;
        foreach (var entry in entries)
        {
            key.Value = entry.Key;
            json.Value = entry.Value.GetRawText();
            command.ExecuteNonQuery();
            count++;
        }
        transaction.Commit();
        return count;
    }

    internal static Dictionary<string, JsonElement> Read()
    {
        using var connection = Open();
        using var command = connection.CreateCommand();
        command.CommandText = "SELECT key, json FROM settings";
        using var reader = command.ExecuteReader();
        var values = new Dictionary<string, JsonElement>();
        while (reader.Read())
        {
            using var document = JsonDocument.Parse(reader.GetString(1));
            values.Add(reader.GetString(0), document.RootElement.Clone());
        }
        return values;
    }
}
