using Avalonia;
using Avalonia.Automation;
using Avalonia.Controls;
using Avalonia.Input;
using Avalonia.Layout;

namespace WeatherReport;

internal static class SettingsFiles
{
    private sealed record Entry(string Path, bool Directory)
    {
        public override string ToString() => (Directory ? "▸  " : "    ") + System.IO.Path.GetFileName(Path);
    }

    internal static Task<string?> Pick(Window owner, bool save)
    {
        var window = new Window { Title = save ? "匯出設定" : "匯入設定", WindowStartupLocation = WindowStartupLocation.CenterOwner,
            ShowInTaskbar = false, Width = 630, Height = 515, MinWidth = 500, MinHeight = 430 };
        string directory = Environment.GetFolderPath(Environment.SpecialFolder.MyDocuments);
        if (!Directory.Exists(directory)) directory = Environment.CurrentDirectory;
        var folder = View.Field("資料夾路徑", directory);
        var path = View.Field(save ? "檔名或完整路徑" : "選取檔案，或輸入完整路徑", save ? "weather-settings.json" : "");
        var list = new ListBox { Background = View.Sidebar, BorderBrush = View.Edge, BorderThickness = new Thickness(1),
            CornerRadius = new CornerRadius(8) };
        ScrollViewer.SetVerticalScrollBarVisibility(list, Avalonia.Controls.Primitives.ScrollBarVisibility.Auto);
        AutomationProperties.SetName(list, "JSON 與 CSV 設定檔");
        var status = View.Text("", 13, View.Muted);
        bool confirmOverwrite = false;
        var select = View.Button(save ? "匯出" : "匯入", () => { }, "primary");
        select.Click += (_, _) => Confirm();
        path.TextChanged += (_, _) => { confirmOverwrite = false; if (save) select.Content = "匯出"; };
        var body = new Grid { RowDefinitions = new RowDefinitions("Auto,*,Auto"), RowSpacing = 12, Margin = new Thickness(22) };
        var locations = View.Columns("*,Auto,Auto", folder, View.Button("前往", () => Navigate(folder.Text ?? "")),
            View.Button("上一層", () =>
            {
                if (Directory.GetParent(directory) is { } parent) Navigate(parent.FullName);
            }));
        body.Children.Add(locations);
        Grid.SetRow(list, 1);
        body.Children.Add(list);
        var footer = View.Stack(8, path, status, View.Actions(select, View.Button("取消", window.Close)));
        Grid.SetRow(footer, 2);
        body.Children.Add(footer);
        folder.KeyDown += (_, args) => { if (args.Key == Key.Enter) Navigate(folder.Text ?? ""); };
        path.KeyDown += (_, args) => { if (args.Key == Key.Enter) Confirm(); };
        list.SelectionChanged += (_, _) =>
        {
            if (list.SelectedItem is Entry { Directory: false } entry) path.Text = Path.GetFileName(entry.Path);
        };
        list.DoubleTapped += (_, _) => Activate();
        list.KeyDown += (_, args) => { if (args.Key == Key.Enter) Activate(); };
        View.AttachWindow(window, body, dialog: true);
        Navigate(directory);
        return window.ShowDialog<string?>(owner);

        void Activate()
        {
            if (list.SelectedItem is Entry entry)
            {
                if (entry.Directory) Navigate(entry.Path);
                else if (!save) Confirm();
            }
        }

        void Navigate(string target)
        {
            try
            {
                target = Path.GetFullPath(target, directory);
                var entries = Directory.EnumerateDirectories(target).Order(StringComparer.OrdinalIgnoreCase)
                    .Select(item => new Entry(item, true))
                    .Concat(Directory.EnumerateFiles(target).Where(Supported)
                        .Order(StringComparer.OrdinalIgnoreCase).Select(item => new Entry(item, false))).ToArray();
                directory = target;
                folder.Text = target;
                if (!save) path.Text = "";
                list.ItemsSource = entries;
                confirmOverwrite = false;
                if (save) select.Content = "匯出";
                status.Text = entries.Length == 0 ? "這個資料夾沒有可選取的設定檔。" : "";
            }
            catch (Exception error) when (error is IOException or UnauthorizedAccessException or ArgumentException)
            { status.Text = "無法開啟這個資料夾。"; }
        }

        void Confirm()
        {
            try
            {
                if (string.IsNullOrWhiteSpace(path.Text)) { status.Text = "請選取檔案或輸入檔案路徑。"; return; }
                string target = Path.GetFullPath(path.Text.Trim().Trim('"'), directory);
                if (!Supported(target)) { status.Text = "請使用 .json 或 .csv 副檔名。"; return; }
                if (!save && !File.Exists(target)) { status.Text = "找不到指定的檔案。"; return; }
                if (save && File.Exists(target) && !confirmOverwrite)
                {
                    confirmOverwrite = true;
                    select.Content = "確認覆寫";
                    status.Text = "檔案已存在。再次確認才會覆寫。";
                    return;
                }
                window.Close(target);
            }
            catch (Exception error) when (error is IOException or UnauthorizedAccessException or ArgumentException)
            { status.Text = "無法使用這個檔案路徑。"; }
        }
    }

    private static bool Supported(string file) =>
        Path.GetExtension(file).ToLowerInvariant() is ".json" or ".csv";
}
