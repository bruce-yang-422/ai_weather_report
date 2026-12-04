using System.Diagnostics;
using System.Text.Json;
using Avalonia;
using Avalonia.Automation;
using Avalonia.Controls;
using Avalonia.Input;
using Avalonia.Layout;
using Avalonia.Media;
using Avalonia.Media.Imaging;
using Ellipse = Avalonia.Controls.Shapes.Ellipse;

namespace WeatherReport;

internal sealed class WeatherWindow : Window
{
    private readonly ContentControl page = new();
    private readonly TextBlock feedback = View.Text("", 13, View.Muted);
    private readonly TextBlock statusLabel = View.Text("", 13, View.Success, FontWeight.SemiBold);
    private readonly Ellipse statusLight = new() { Width = 9, Height = 9, VerticalAlignment = VerticalAlignment.Center };
    private readonly StackPanel navigation = new() { Spacing = 7 };
    private Func<Control>? currentPage;
    private enum Status { Ready, Success, Busy, Attention, Error }

    internal WeatherWindow()
    {
        Title = "每日天氣報告";
        Width = 940; Height = 680; MinWidth = 760; MinHeight = 520;
        WindowStartupLocation = WindowStartupLocation.CenterScreen;
        View.SetTheme(Settings.Read().GetValueOrDefault("ui_theme").Str() == "light");
        using var icon = typeof(WeatherWindow).Assembly.GetManifestResourceStream("WeatherReport.AppIcon");
        if (icon is not null)
        {
            try { Icon = new WindowIcon(icon); }
            catch (ArgumentException) { /* Explorer still uses the embedded executable icon. */ }
        }

        var nav = new StackPanel { Spacing = 22, Margin = new Thickness(15, 20) };
        var brand = View.Stack(4, View.Text("WEATHER DESK", 11, View.Accent, FontWeight.Bold),
            View.Text("每日天氣報告", 17, View.Ink, FontWeight.SemiBold));
        using var brandStream = typeof(WeatherWindow).Assembly.GetManifestResourceStream("WeatherReport.BrandLogo");
        if (brandStream is not null)
        {
            var bitmap = new Bitmap(brandStream);
            Closed += (_, _) => bitmap.Dispose();
            nav.Children.Add(View.Columns("36,*", new Image { Source = bitmap, Width = 36, Height = 36 }, brand));
        }
        else nav.Children.Add(brand);
        nav.Children.Add(navigation);
        AddNavigation("總覽", Dashboard);
        AddNavigation("API 與收件人", RecipientsPage);
        AddNavigation("排程時間", SchedulePage);
        AddNavigation("匯入／匯出", TransferPage);
        var pane = new Grid { ColumnDefinitions = new ColumnDefinitions("196,*") };
        var sidebar = new DockPanel();
        var appearance = View.Button(View.IsLight ? "切換暗色" : "切換亮色", () => { }, "nav");
        appearance.HorizontalAlignment = HorizontalAlignment.Stretch;
        appearance.HorizontalContentAlignment = HorizontalAlignment.Left;
        appearance.Margin = new Thickness(15, 0, 15, 14);
        appearance.Click += (_, _) =>
        {
            try
            {
                bool light = !View.IsLight;
                Settings.Write(new Dictionary<string, JsonElement> { ["ui_theme"] = JsonSerializer.SerializeToElement(light ? "light" : "dark") });
                View.SetTheme(light);
                appearance.Content = light ? "切換暗色" : "切換亮色";
                SetStatus(Status.Success, light ? "已套用亮色外觀。" : "已套用暗色外觀。");
            }
            catch (Exception error) { SetStatus(Status.Error, error.Message); }
        };
        DockPanel.SetDock(appearance, Dock.Bottom);
        sidebar.Children.Add(appearance);
        sidebar.Children.Add(nav);
        pane.Children.Add(new Border { Child = sidebar, Background = View.Sidebar, BorderBrush = View.Edge, BorderThickness = new Thickness(0, 0, 1, 0) });
        var scroller = new ScrollViewer
        {
            Content = page,
            HorizontalScrollBarVisibility = Avalonia.Controls.Primitives.ScrollBarVisibility.Disabled,
            VerticalScrollBarVisibility = Avalonia.Controls.Primitives.ScrollBarVisibility.Auto,
            AllowAutoHide = true
        };
        var workspace = new Grid { RowDefinitions = new RowDefinitions("*,Auto") };
        workspace.Children.Add(scroller);
        var footer = new Border { Background = View.Sidebar, BorderBrush = View.Edge,
            BorderThickness = new Thickness(0, 1, 0, 0), Padding = new Thickness(25, 10),
            Child = View.Columns("Auto,Auto,*", statusLight, statusLabel, feedback) };
        Grid.SetRow(footer, 1);
        workspace.Children.Add(footer);
        Grid.SetColumn(workspace, 1);
        pane.Children.Add(workspace);
        View.AttachWindow(this, pane);
        feedback.MaxLines = 2;
        feedback.TextTrimming = TextTrimming.CharacterEllipsis;
        SetStatus(Status.Ready, "可執行報告或管理設定。");
        navigation.Children.OfType<Button>().First().Classes.Add("selected");
        ShowPage(Dashboard);
    }

    private void AddNavigation(string label, Func<Control> view)
    {
        var item = View.Button(label, () =>
        {
            foreach (var button in navigation.Children.OfType<Button>()) button.Classes.Remove("selected");
            navigation.Children.OfType<Button>().Single(button => Equals(button.Content, label)).Classes.Add("selected");
            SetStatus(Status.Ready, "可執行報告或管理設定。");
            ShowPage(view);
        }, "nav");
        item.HorizontalAlignment = HorizontalAlignment.Stretch;
        item.HorizontalContentAlignment = HorizontalAlignment.Left;
        navigation.Children.Add(item);
    }

    private void ShowPage(Func<Control> view)
    {
        currentPage = view;
        try { page.Content = view(); }
        catch (Exception error)
        {
            page.Content = View.Page("無法載入設定", View.Card(View.Text(error.Message, 15, View.Muted)));
            SetStatus(Status.Error, error.Message);
        }
    }

    private Control Dashboard()
    {
        var stored = DailySchedule.Read(Settings.Read());
        var state = View.Text("查詢排程中…", 20, View.Ink, FontWeight.SemiBold);
        var schedule = View.Text($"每日 {Times(stored)}", 14, View.Muted);
        var scheduleCard = View.Card(View.Stack(12, View.Text("自動發送", 14, View.Accent, FontWeight.SemiBold),
            state, schedule, View.Actions(
                ButtonAsync("開啟排程", () => Program.SetSchedule(true), refresh: true),
                ButtonAsync("關閉排程", () => Program.SetSchedule(false), refresh: true))));
        var runCard = View.Card(View.Stack(12, View.Text("立即執行", 20, View.Ink, FontWeight.SemiBold),
            View.Text("產生最新天氣圖表並發送到 Telegram。", 14, View.Muted),
            View.Actions(ButtonAsync("產生並發送報告", async () =>
            {
                await Task.Run(() => new WeatherJob().Run(send: true));
                return "報告已產生並送出。";
            }, primary: true), View.Button("開啟報告資料夾", OpenOutput))));
        _ = LoadState();
        return View.Page("總覽", runCard, scheduleCard);

        async Task LoadState()
        {
            try
            {
                var task = await Program.QuerySchedule();
                state.Text = task is null ? "尚未開啟" : task.Value.Enabled ? "已開啟" : "已關閉";
                if (task is { Enabled: true }) schedule.Text = $"每日 {Times(task.Value.Times)}";
            }
            catch { state.Text = "無法讀取排程狀態"; }
        }
    }

    private Control RecipientsPage()
    {
        var saved = Settings.Read();
        var cwa = View.Field("中央氣象署 API Key", Read("cwa_api_key"), secret: true);
        var token = View.Field("Telegram Bot Token", Read("telegram_bot_token"), secret: true);
        var rows = new StackPanel { Spacing = 8 };
        var entries = new List<(Control View, ComboBox Type, TextBox Id)>();
        var empty = View.Text("尚未新增收件人。", 14, View.Muted);
        foreach (var recipient in Recipients.Read(saved)) Add(recipient.Type, recipient.Id);
        empty.IsVisible = entries.Count == 0;
        var add = View.Button("＋ 新增收件人", () =>
        {
            Add("person", "");
            SetStatus(Status.Attention, "請填寫收件人 ID，再儲存設定。");
        });
        var save = ButtonAsync("儲存設定", () =>
        {
            var normalized = Recipients.Normalize(entries.Select(e =>
                new Recipient(e.Type.SelectedIndex == 1 ? "group" : "person", e.Id.Text ?? "")));
            Settings.Write(new Dictionary<string, JsonElement>
            {
                ["cwa_api_key"] = JsonSerializer.SerializeToElement(cwa.Text?.Trim() ?? ""),
                ["telegram_bot_token"] = JsonSerializer.SerializeToElement(token.Text?.Trim() ?? ""),
                [Recipients.Key] = JsonSerializer.SerializeToElement(normalized)
            });
            return Task.FromResult($"已儲存設定，共 {normalized.Length} 位收件人。");
        }, primary: true);
        return View.Page("API 與收件人",
            View.Card(View.Stack(9, View.Text("API 憑證", 18, View.Ink, FontWeight.SemiBold),
                View.Labelled("中央氣象署 API Key", cwa), View.Labelled("Telegram Bot Token", token),
                View.Text("憑證留空時，會讀取本機環境變數或環境檔。", 13, View.Muted))),
            View.Card(View.Stack(10, View.Text("Telegram 收件人", 18, View.Ink, FontWeight.SemiBold),
                View.Text("個人 ID 為正整數，群組 ID 為負整數，例如 -1001234567890。", 13, View.Muted),
                empty, rows, View.Actions(add))), View.Actions(save));

        string Read(string key) => saved.GetValueOrDefault(key).Str();
        void Add(string type, string id)
        {
            var kind = new ComboBox { ItemsSource = new[] { "個人", "群組" }, SelectedIndex = type == "group" ? 1 : 0,
                HorizontalAlignment = HorizontalAlignment.Stretch };
            AutomationProperties.SetName(kind, "收件人類型");
            var field = View.Field("Telegram Chat ID", id);
            Control? line = null;
            var remove = View.Button("移除", () =>
            {
                if (line is null) return;
                rows.Children.Remove(line);
                entries.RemoveAll(entry => entry.View == line);
                empty.IsVisible = entries.Count == 0;
                SetStatus(Status.Attention, "已從清單移除，請儲存以套用。");
            });
            line = View.Columns("100,*,Auto", kind, field, remove);
            entries.Add((line, kind, field));
            rows.Children.Add(line);
            empty.IsVisible = false;
            if (id.Length == 0) field.Focus();
        }
    }

    private Control SchedulePage()
    {
        var times = new SortedSet<TimeOnly>(DailySchedule.Read(Settings.Read()));
        var list = new StackPanel { Spacing = 6 };
        var field = View.Field("新增時間 HH:mm", "08:00");
        var add = View.Button("＋ 新增時間", Add);
        var save = ButtonAsync("儲存執行時間", async () =>
        {
            if (times.Count == 0) throw new InvalidOperationException("請至少保留一個時間。");
            var values = times.ToArray();
            await Program.ApplyScheduleIfEnabled(values);
            Settings.Write(new Dictionary<string, JsonElement> { [DailySchedule.Key] = DailySchedule.ToJson(values) });
            return "每日執行時間已儲存。";
        }, primary: true);
        field.KeyDown += (_, args) => { if (args.Key == Key.Enter) { Add(); args.Handled = true; } };
        Render();
        return View.Page("排程時間", View.Card(View.Stack(12, View.Text("每日觸發時間", 18, View.Ink, FontWeight.SemiBold),
            View.Text("使用 Windows 本地時間，可設定多個時段。", 14, View.Muted),
            list, View.Columns("125,Auto", field, add))), View.Actions(save));

        void Add()
        {
            var text = field.Text?.Trim();
            if (!TimeOnly.TryParseExact(text, "HH:mm", System.Globalization.CultureInfo.InvariantCulture,
                    System.Globalization.DateTimeStyles.None, out var time))
            { SetStatus(Status.Attention, "請輸入 24 小時制時間，例如 18:30。"); return; }
            if (times.Count >= 48) { SetStatus(Status.Attention, "最多可設定 48 個時間。"); return; }
            if (!times.Add(time)) { SetStatus(Status.Attention, "這個時間已在清單中。"); return; }
            SetStatus(Status.Attention, "時間已加入，請儲存以套用。");
            Render();
        }
        void Render()
        {
            list.Children.Clear();
            foreach (var time in times)
                list.Children.Add(View.Columns("*,Auto", View.Text(DailySchedule.Format(time), 17, View.Ink, FontWeight.SemiBold),
                    View.Button("移除", () =>
                    {
                        times.Remove(time);
                        SetStatus(Status.Attention, "已移除時間，請儲存以套用。");
                        Render();
                    })));
        }
    }

    private Control TransferPage()
    {
        var credentials = new CheckBox { Content = "匯出時包含明文 API Key 和 Bot Token" };
        var import = ButtonAsync("選擇匯入檔案", async () =>
        {
            var path = await SettingsFiles.Pick(this, save: false);
            if (path is null) return "已取消匯入。";
            var before = DailySchedule.Read(Settings.Read());
            int count = await Task.Run(() => Settings.Import(path));
            var after = DailySchedule.Read(Settings.Read());
            if (!after.SequenceEqual(before)) await Program.ApplyScheduleIfEnabled(after);
            return $"已匯入 {count} 項設定。";
        }, primary: true);
        var export = ButtonAsync("選擇匯出位置", async () =>
        {
            var path = await SettingsFiles.Pick(this, save: true);
            if (path is null) return "已取消匯出。";
            bool include = credentials.IsChecked == true;
            await Task.Run(() => Settings.Export(path, include));
            return $"已匯出 {Path.GetFileName(path)}。";
        });
        return View.Page("匯入／匯出", View.Card(View.Stack(12, View.Text("匯入設定", 18, View.Ink, FontWeight.SemiBold),
            View.Text("支援 JSON 與 CSV。同名欄位會更新。", 14, View.Muted), View.Actions(import))),
            View.Card(View.Stack(12, View.Text("備份設定", 18, View.Ink, FontWeight.SemiBold),
                View.Text("以 .json 或 .csv 作為檔名副檔名。", 14, View.Muted), credentials, View.Actions(export))));
    }

    private Button ButtonAsync(string label, Func<Task<string>> action, bool primary = false, bool refresh = false)
    {
        var button = View.Button(label, () => { }, primary ? "primary" : null);
        button.Click += async (_, _) =>
        {
            navigation.IsEnabled = page.IsEnabled = false;
            SetStatus(Status.Busy, $"正在執行「{label}」。");
            try
            {
                string result = await action();
                if (refresh && currentPage is { } view) ShowPage(view);
                SetStatus(result.StartsWith("已取消", StringComparison.Ordinal) ? Status.Ready : Status.Success, result);
            }
            catch (InvalidDataException error) { SetStatus(Status.Attention, error.Message); Program.Log(error.Message); }
            catch (Exception error) { SetStatus(Status.Error, error.Message); Program.Log(error.Message); }
            finally { navigation.IsEnabled = page.IsEnabled = true; }
        };
        return button;
    }

    private void OpenOutput()
    {
        try
        {
            string path = Path.Combine(Program.Data, "output");
            Directory.CreateDirectory(path);
            using var process = Process.Start(new ProcessStartInfo(path) { UseShellExecute = true });
        }
        catch (Exception error) { SetStatus(Status.Error, error.Message); }
    }

    private void SetStatus(Status state, string detail)
    {
        var (title, brush) = state switch
        {
            Status.Success => ("完成", View.Success),
            Status.Busy => ("處理中", View.Warning),
            Status.Attention => ("待確認", View.Warning),
            Status.Error => ("操作失敗", View.Error),
            _ => ("就緒", View.Success)
        };
        statusLight.Fill = brush;
        statusLabel.Foreground = brush;
        statusLabel.Text = title;
        feedback.Text = detail;
        ToolTip.SetTip(feedback, detail);
    }

    private static string Times(IEnumerable<TimeOnly> values) => string.Join(" · ", values.Select(DailySchedule.Format));
}
