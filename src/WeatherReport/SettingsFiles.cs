using Avalonia.Controls;
using Avalonia.Platform.Storage;

namespace WeatherReport;

internal static class SettingsFiles
{
    private static readonly FilePickerFileType Json = new("JSON 設定") { Patterns = ["*.json"] };
    private static readonly FilePickerFileType Csv = new("CSV 設定") { Patterns = ["*.csv"] };
    private static readonly FilePickerFileType AllSettings = new("設定檔（JSON、CSV）")
        { Patterns = ["*.json", "*.csv"] };

    internal static async Task<string?> Pick(Window owner, bool save)
    {
        var storage = owner.StorageProvider;
        if (save)
        {
            using var target = await storage.SaveFilePickerAsync(new FilePickerSaveOptions
            {
                Title = "匯出設定",
                SuggestedFileName = "weather-settings",
                DefaultExtension = "json",
                FileTypeChoices = [Json, Csv],
                ShowOverwritePrompt = true
            });
            return GetPath(target);
        }

        var files = await storage.OpenFilePickerAsync(new FilePickerOpenOptions
        {
            Title = "匯入設定",
            AllowMultiple = false,
            FileTypeFilter = [AllSettings, Json, Csv]
        });
        using var source = files.FirstOrDefault();
        return GetPath(source);
    }

    private static string? GetPath(IStorageFile? file)
    {
        if (file is null) return null;
        var path = file.TryGetLocalPath() ?? throw new InvalidDataException("請選擇本機檔案。");
        if (Path.GetExtension(path).ToLowerInvariant() is not (".json" or ".csv"))
            throw new InvalidDataException("設定檔的副檔名須為 .json 或 .csv。");
        return path;
    }
}
