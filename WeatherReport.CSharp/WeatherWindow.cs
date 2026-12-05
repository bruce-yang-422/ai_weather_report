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
    private readonly ContentControl pageCommands = new();
    private Border? commandBar;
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
        AddNavigationGroup("預報資料");
        AddNavigation("預報地區", LocationPage);
        AddNavigationGroup("發送管理");
        AddNavigation("Telegram 收件人", RecipientsPage);
        AddNavigation("排程時間", SchedulePage);
        AddNavigationGroup("系統設定");
        AddNavigation("API 憑證", CredentialsPage);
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
        sidebar.Children.Add(new ScrollViewer { Content = nav,
            HorizontalScrollBarVisibility = Avalonia.Controls.Primitives.ScrollBarVisibility.Disabled,
            VerticalScrollBarVisibility = Avalonia.Controls.Primitives.ScrollBarVisibility.Auto });
        pane.Children.Add(new Border { Child = sidebar, Background = View.Sidebar, BorderBrush = View.Edge, BorderThickness = new Thickness(0, 0, 1, 0) });
        var scroller = new ScrollViewer
        {
            Content = page,
            HorizontalScrollBarVisibility = Avalonia.Controls.Primitives.ScrollBarVisibility.Disabled,
            VerticalScrollBarVisibility = Avalonia.Controls.Primitives.ScrollBarVisibility.Auto,
            AllowAutoHide = true
        };
        var workspace = new Grid { RowDefinitions = new RowDefinitions("*,Auto,Auto") };
        workspace.Children.Add(scroller);
        var footer = new Border { Background = View.Sidebar, BorderBrush = View.Edge,
            BorderThickness = new Thickness(0, 1, 0, 0), Padding = new Thickness(25, 10),
            Child = View.Columns("Auto,Auto,*", statusLight, statusLabel, feedback) };
        commandBar = new Border { Background = View.Background, BorderBrush = View.Edge,
            BorderThickness = new Thickness(0, 1, 0, 0), Padding = new Thickness(25, 10),
            Child = pageCommands, IsVisible = false };
        Grid.SetRow(commandBar, 1);
        workspace.Children.Add(commandBar);
        Grid.SetRow(footer, 2);
        workspace.Children.Add(footer);
        Grid.SetColumn(workspace, 1);
        pane.Children.Add(workspace);
        View.AttachWindow(this, pane);
        feedback.MaxLines = 2;
        feedback.TextTrimming = TextTrimming.CharacterEllipsis;
        SetStatus(Status.Ready, "可執行報告或管理設定。");
        Navigate("總覽", Dashboard);
    }

    private void AddNavigation(string label, Func<Control> view)
    {
        var item = View.Button(label, () => Navigate(label, view), "nav");
        item.HorizontalAlignment = HorizontalAlignment.Stretch;
        item.HorizontalContentAlignment = HorizontalAlignment.Left;
        navigation.Children.Add(item);
    }

    private void AddNavigationGroup(string name)
    {
        var label = View.Text(name, 11, View.Muted, FontWeight.SemiBold);
        label.Margin = new Thickness(14, 13, 0, 0);
        navigation.Children.Add(label);
    }

    private void Navigate(string label, Func<Control> view)
    {
        foreach (var button in navigation.Children.OfType<Button>())
        {
            button.Classes.Remove("selected");
            if (Equals(button.Content, label)) button.Classes.Add("selected");
        }
        SetStatus(Status.Ready, "可執行報告或管理設定。");
        ShowPage(view);
    }

    private void ShowPage(Func<Control> view)
    {
        currentPage = view;
        pageCommands.Content = null;
        if (commandBar is not null) commandBar.IsVisible = false;
        try { page.Content = view(); }
        catch (Exception error)
        {
            page.Content = View.Page("無法載入設定", View.Card(View.Text(error.Message, 15, View.Muted)));
            SetStatus(Status.Error, error.Message);
        }
    }

    private Control Manage(string section, string title, string description, Button? save, params Control[] content)
    {
        if (save is not null && commandBar is not null)
        {
            save.HorizontalAlignment = HorizontalAlignment.Right;
            pageCommands.Content = save;
            commandBar.IsVisible = true;
        }
        var pageHeading = View.Stack(5, View.Text(section, 12, View.Accent, FontWeight.SemiBold),
            View.Text(title, 28, View.Ink, FontWeight.SemiBold), View.Text(description, 14, View.Muted));
        var layout = View.Stack(14, [pageHeading, ..content]);
        layout.Margin = new Thickness(25, 21, 25, 15);
        return layout;
    }

    private Control Dashboard()
    {
        var settings = Settings.Read();
        var stored = DailySchedule.Read(settings);
        var location = settings.GetValueOrDefault("location");
        string city = location.Get("city").Str();
        var towns = location.Get("townships").Items().Select(item => item.Str()).ToArray();
        bool hasLocation = city.Length > 0 && towns.Length > 0;
        int recipients = Recipients.Read(settings).Count();
        var state = View.Text("查詢排程中…", 20, View.Ink, FontWeight.SemiBold);
        var schedule = View.Text($"每日 {Times(stored)}", 14, View.Muted);
        var scheduleCard = View.Card(View.Stack(12, View.Text("自動發送", 14, View.Accent, FontWeight.SemiBold),
            state, schedule, View.Actions(
                ButtonAsync("開啟排程", () => Program.SetSchedule(true), refresh: true),
                ButtonAsync("關閉排程", () => Program.SetSchedule(false), refresh: true))));
        var reportButton = ButtonAsync("產生並發送報告", async () =>
            {
                await Task.Run(() => new WeatherJob().Run(send: true));
                return "報告已產生並送出。";
            }, primary: true);
        reportButton.IsEnabled = hasLocation;
        var runCard = View.Card(View.Stack(12, View.Text("立即執行", 20, View.Ink, FontWeight.SemiBold),
            View.Text(hasLocation ? $"圖表主區：{city} {towns[0]}　｜　Telegram 收件人：{recipients} 位"
                : "尚未設定預報地區。請先選擇要產生圖表的行政區。", 14, View.Muted),
            View.Actions(reportButton, View.Button("開啟報告資料夾", OpenOutput))));
        var shortcuts = View.Card(View.Stack(9, View.Text("設定捷徑", 18, View.Ink, FontWeight.SemiBold), View.Actions(
            View.Button("選擇預報地區", () => Navigate("預報地區", LocationPage)),
            View.Button("管理收件人", () => Navigate("Telegram 收件人", RecipientsPage)),
            View.Button("調整排程", () => Navigate("排程時間", SchedulePage)))));
        _ = LoadState();
        return View.Page("總覽", runCard, scheduleCard, shortcuts);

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

    private Control LocationPage()
    {
        var location = Settings.Read().GetValueOrDefault("location");
        var savedCity = DistrictCatalog.FindCity(location.Get("city").Str());
        var original = location.Get("townships").Items().Select(value => value.Str()).ToArray();
        var originalCoordinates = location.Get("open_meteo_coords");
        var selected = new Dictionary<string, List<string>>();
        if (savedCity is not null)
        {
            selected[savedCity.Name] = original.Select(name => savedCity.Districts.FirstOrDefault(
                district => DistrictCatalog.SameName(district.Name, name))?.Name).OfType<string>().Distinct().ToList();
        }
        var county = new ComboBox { ItemsSource = DistrictCatalog.Cities, PlaceholderText = "選擇縣市",
            SelectedItem = savedCity, HorizontalAlignment = HorizontalAlignment.Stretch };
        AutomationProperties.SetName(county, "縣市");
        var primary = new ComboBox { PlaceholderText = "先勾選行政區", HorizontalAlignment = HorizontalAlignment.Stretch };
        AutomationProperties.SetName(primary, "圖表主區");
        var search = View.Field("搜尋行政區");
        var rows = new StackPanel { Spacing = 2 };
        var summary = View.Text("", 13, View.Muted);
        var save = ButtonAsync("儲存預報地區", () =>
        {
            if (county.SelectedItem is not ForecastCity city || primary.SelectedItem is not string mainDistrict ||
                !selected.TryGetValue(city.Name, out var chosen) || chosen.Count == 0)
                throw new InvalidDataException("請選擇縣市，並至少勾選一個行政區。");
            var towns = chosen.Prepend(mainDistrict).Distinct().ToArray();
            var coords = new Dictionary<string, JsonElement>();
            foreach (string name in towns)
            {
                var district = city.Districts.Single(d => d.Name == name);
                string? originalName = city == savedCity ? original.FirstOrDefault(old => DistrictCatalog.SameName(old, name)) : null;
                var oldCoords = originalName is null ? default : originalCoordinates.Get(originalName);
                coords[name] = oldCoords.Get("latitude").Num() is not null && oldCoords.Get("longitude").Num() is not null
                    ? oldCoords : JsonSerializer.SerializeToElement(new { latitude = district.Latitude, longitude = district.Longitude });
            }
            Settings.Write(new Dictionary<string, JsonElement>
            {
                ["location"] = JsonSerializer.SerializeToElement(new { city = city.Name, townships = towns, open_meteo_coords = coords })
            });
            return Task.FromResult($"已儲存 {city.Name}的 {towns.Length} 個行政區，圖表主區為{mainDistrict}。");
        }, primary: true);
        county.SelectionChanged += (_, _) =>
        {
            search.Text = "";
            primary.SelectedItem = null;
            Render();
            SetStatus(Status.Attention, "請勾選行政區並儲存。");
        };
        search.TextChanged += (_, _) => RenderRows();
        Render();
        return Manage("預報資料", "預報地區", "選擇要取得預報的行政區，並指定每日圖表的主區。", save,
            View.Card(View.Stack(12, View.Columns("*,*", View.Labelled("縣市", county), View.Labelled("圖表主區", primary)), summary)),
            View.Card(View.Stack(10, search, View.Columns("*,175", View.Text("行政區", 13, View.Muted),
                View.Text("官方預報點座標", 13, View.Muted)), rows)));

        List<string> Choices(ForecastCity city)
        {
            if (!selected.TryGetValue(city.Name, out var values))
                selected[city.Name] = values = [];
            return values;
        }

        void Render()
        {
            var city = county.SelectedItem as ForecastCity;
            var chosen = city is null ? [] : Choices(city).ToArray();
            string? current = primary.SelectedItem as string;
            primary.ItemsSource = chosen;
            primary.SelectedItem = current is not null && chosen.Contains(current) ? current : chosen.FirstOrDefault();
            primary.IsEnabled = save.IsEnabled = chosen.Length > 0;
            search.IsEnabled = city is not null;
            summary.Text = city is null ? "臺灣 22 縣市、368 個鄉鎮市區。" : Summary(city, chosen);
            RenderRows();
        }

        void RenderRows()
        {
            rows.Children.Clear();
            if (county.SelectedItem is not ForecastCity city)
            {
                rows.Children.Add(View.Text("請先選擇縣市。", 14, View.Muted));
                return;
            }
            var chosen = Choices(city);
            string query = search.Text?.Trim() ?? "";
            foreach (var district in city.Districts.Where(item => item.Name.Replace('台', '臺').Contains(query.Replace('台', '臺'))))
            {
                var check = new CheckBox { Content = district.Name, IsChecked = chosen.Contains(district.Name) };
                check.Click += (_, _) =>
                {
                    if (check.IsChecked == true) chosen.Add(district.Name);
                    else chosen.Remove(district.Name);
                    var current = primary.SelectedItem as string;
                    primary.ItemsSource = chosen.ToArray();
                    primary.SelectedItem = current is not null && chosen.Contains(current) ? current : chosen.FirstOrDefault();
                    primary.IsEnabled = save.IsEnabled = chosen.Count > 0;
                    summary.Text = Summary(city, chosen);
                    SetStatus(Status.Attention, "預報地區已調整，請儲存以套用。");
                };
                string coordinate = FormattableString.Invariant($"{district.Latitude:F4}, {district.Longitude:F4}");
                rows.Children.Add(new Border { BorderBrush = View.Edge, BorderThickness = new Thickness(0, 0, 0, 1),
                    Child = View.Columns("*,175", check, View.Text(coordinate, 13, View.Muted)) });
            }
            if (rows.Children.Count == 0) rows.Children.Add(View.Text("找不到符合的行政區。", 14, View.Muted));
        }

        static string Summary(ForecastCity city, IReadOnlyCollection<string> chosen) =>
            $"已選 {chosen.Count}／{city.Districts.Length} 個行政區" +
            (chosen.Count == 0 ? "" : $"　{string.Join("、", chosen.Take(6))}" +
                (chosen.Count > 6 ? $" 等 {chosen.Count} 區" : ""));
    }

    private Control CredentialsPage()
    {
        var saved = Settings.Read();
        var cwa = View.Field("中央氣象署 API Key", Read("cwa_api_key"), secret: true);
        var token = View.Field("Telegram Bot Token", Read("telegram_bot_token"), secret: true);
        var save = ButtonAsync("儲存憑證", () =>
        {
            Settings.Write(new Dictionary<string, JsonElement>
            {
                ["cwa_api_key"] = JsonSerializer.SerializeToElement(cwa.Text?.Trim() ?? ""),
                ["telegram_bot_token"] = JsonSerializer.SerializeToElement(token.Text?.Trim() ?? "")
            });
            return Task.FromResult("API 憑證已儲存。");
        }, primary: true);
        return Manage("系統設定", "API 憑證", "管理中央氣象署和 Telegram 的存取憑證。", save,
            View.Card(View.Stack(14, View.Labelled("中央氣象署 API Key", cwa),
                View.Labelled("Telegram Bot Token", token),
                View.Text("憑證留空時，會讀取本機環境變數或環境檔。", 13, View.Muted))));

        string Read(string key) => saved.GetValueOrDefault(key).Str();
    }

    private Control RecipientsPage()
    {
        var saved = Settings.Read();
        var rows = new StackPanel { Spacing = 8 };
        var entries = new List<(Control View, ComboBox Type, TextBox Name, TextBox Id)>();
        var empty = View.Text("尚未新增收件人。", 14, View.Muted);
        foreach (var recipient in Recipients.Read(saved)) Add(recipient.Type, recipient.Id, recipient.Name);
        empty.IsVisible = entries.Count == 0;
        var add = View.Button("＋ 新增收件人", () =>
        {
            Add("person", "", "");
            SetStatus(Status.Attention, "請填寫收件人 ID，再儲存設定。");
        });
        var save = ButtonAsync("儲存設定", () =>
        {
            var normalized = Recipients.Normalize(entries.Select(e =>
                new Recipient(e.Type.SelectedIndex == 1 ? "group" : "person", e.Id.Text ?? "", e.Name.Text ?? "")));
            Settings.Write(new Dictionary<string, JsonElement>
            {
                [Recipients.Key] = JsonSerializer.SerializeToElement(normalized)
            });
            return Task.FromResult($"已儲存設定，共 {normalized.Length} 位收件人。");
        }, primary: true);
        return Manage("發送管理", "Telegram 收件人", "設定每日報告會發送給哪些個人或群組。", save,
            View.Card(View.Stack(10, View.Actions(add),
                View.Columns("84,*,*,Auto", View.Text("類型", 13, View.Muted), View.Text("自訂名稱", 13, View.Muted),
                    View.Text("Telegram Chat ID", 13, View.Muted), new Border { MinWidth = 56 }),
                empty, rows, View.Text("個人 ID 為正整數，群組 ID 為負整數，例如 -1001234567890。", 13, View.Muted))));

        void Add(string type, string id, string name)
        {
            var kind = new ComboBox { ItemsSource = new[] { "個人", "群組" }, SelectedIndex = type == "group" ? 1 : 0,
                HorizontalAlignment = HorizontalAlignment.Stretch };
            AutomationProperties.SetName(kind, "收件人類型");
            var field = View.Field("Telegram Chat ID", id);
            var display = View.Field("自訂名稱（選填）", name);
            Control? line = null;
            var remove = View.Button("移除", () =>
            {
                if (line is null) return;
                rows.Children.Remove(line);
                entries.RemoveAll(entry => entry.View == line);
                empty.IsVisible = entries.Count == 0;
                SetStatus(Status.Attention, "已從清單移除，請儲存以套用。");
            });
            line = View.Columns("84,*,*,Auto", kind, display, field, remove);
            entries.Add((line, kind, display, field));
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
        return Manage("發送管理", "排程時間", "管理每日自動發送的執行時間。", save,
            View.Card(View.Stack(12, View.Text("每日觸發時間", 18, View.Ink, FontWeight.SemiBold),
            View.Text("使用 Windows 本地時間，可設定多個時段。", 14, View.Muted),
            list, View.Columns("125,Auto", field, add))));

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
        return Manage("系統設定", "匯入／匯出", "備份或搬移本機設定。", null,
            View.Card(View.Stack(12, View.Text("匯入設定", 18, View.Ink, FontWeight.SemiBold),
            View.Text("支援 JSON 與 CSV。同名欄位會更新。", 14, View.Muted), View.Actions(import))),
            View.Card(View.Stack(12, View.Text("備份設定", 18, View.Ink, FontWeight.SemiBold),
                View.Text("CSV 可用 Excel 開啟，欄位與固定選項採用英文。JSON 用於完整備份。", 14, View.Muted), credentials, View.Actions(export))));
    }

    private Button ButtonAsync(string label, Func<Task<string>> action, bool primary = false, bool refresh = false)
    {
        var button = View.Button(label, () => { }, primary ? "primary" : null);
        button.Click += async (_, _) =>
        {
            navigation.IsEnabled = page.IsEnabled = pageCommands.IsEnabled = false;
            SetStatus(Status.Busy, $"正在執行「{label}」。");
            try
            {
                string result = await action();
                if (refresh && currentPage is { } view) ShowPage(view);
                SetStatus(result.StartsWith("已取消", StringComparison.Ordinal) ? Status.Ready : Status.Success, result);
            }
            catch (InvalidDataException error) { SetStatus(Status.Attention, error.Message); Program.Log(error.Message); }
            catch (Exception error) { SetStatus(Status.Error, error.Message); Program.Log(error.Message); }
            finally { navigation.IsEnabled = page.IsEnabled = pageCommands.IsEnabled = true; }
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
