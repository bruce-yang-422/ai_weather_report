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
    private const string CloseToTrayKey = "close_to_tray";
    private readonly ContentControl page = new();
    private readonly ContentControl pageCommands = new();
    private Border? commandBar;
    private readonly TextBlock feedback = View.Text("", 13, View.Muted);
    private readonly TextBlock statusLabel = View.Text("", 13, View.Success, FontWeight.SemiBold);
    private readonly Ellipse statusLight = new() { Width = 9, Height = 9, VerticalAlignment = VerticalAlignment.Center };
    private readonly StackPanel navigation = new() { Spacing = 7 };
    private Func<Control>? currentPage;
    private enum Status { Ready, Success, Busy, Attention, Error }
    internal bool CloseToTrayEnabled { get; private set; }

    internal WeatherWindow()
    {
        Title = "每日天氣報告";
        Width = 940; Height = 680; MinWidth = 760; MinHeight = 520;
        WindowStartupLocation = WindowStartupLocation.CenterScreen;
        var settings = Settings.Read();
        View.SetTheme(settings.GetValueOrDefault("ui_theme").Str() == "light");
        CloseToTrayEnabled = settings.GetValueOrDefault(CloseToTrayKey).ValueKind != JsonValueKind.False;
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
        AddNavigation("一般設定", GeneralSettingsPage);
        AddNavigation("API 憑證", CredentialsPage);
        AddNavigation("匯入／匯出", TransferPage);
        var pane = new Grid { ColumnDefinitions = new ColumnDefinitions("196,*") };
        var sidebar = new DockPanel();
        var appearance = View.Button("", () => { }, "nav");
        appearance.HorizontalAlignment = HorizontalAlignment.Left;
        appearance.HorizontalContentAlignment = HorizontalAlignment.Center;
        appearance.VerticalContentAlignment = VerticalAlignment.Center;
        appearance.Width = 42;
        appearance.Height = 42;
        appearance.Padding = new Thickness(0);
        appearance.Margin = new Thickness(15, 0, 15, 14);
        var themeIcon = new PathIcon { Width = 20, Height = 20 };
        themeIcon.Bind(PathIcon.ForegroundProperty, new Avalonia.Data.Binding(nameof(Button.Foreground)) { Source = appearance });
        appearance.Content = themeIcon;
        var moon = Geometry.Parse("M 20,15 A 9,9 0 1 1 9,4 A 8,8 0 0 0 20,15 Z");
        var sun = Geometry.Parse("M 17,12 A 5,5 0 1 1 7,12 A 5,5 0 1 1 17,12 Z " +
            "M 11,2 H 13 V 5 H 11 Z M 11,19 H 13 V 22 H 11 Z M 2,11 H 5 V 13 H 2 Z M 19,11 H 22 V 13 H 19 Z " +
            "M 4.2,5.6 L 5.6,4.2 L 7.7,6.3 L 6.3,7.7 Z M 16.3,17.7 L 17.7,16.3 L 19.8,18.4 L 18.4,19.8 Z " +
            "M 4.2,18.4 L 6.3,16.3 L 7.7,17.7 L 5.6,19.8 Z M 16.3,6.3 L 18.4,4.2 L 19.8,5.6 L 17.7,7.7 Z");
        UpdateThemeButton();
        void UpdateThemeButton()
        {
            string label = View.IsLight ? "切換暗色" : "切換亮色";
            themeIcon.Data = View.IsLight ? moon : sun;
            AutomationProperties.SetName(appearance, label);
            ToolTip.SetTip(appearance, label);
        }
        appearance.Click += (_, _) =>
        {
            try
            {
                bool light = !View.IsLight;
                Settings.Write(new Dictionary<string, JsonElement> { ["ui_theme"] = JsonSerializer.SerializeToElement(light ? "light" : "dark") });
                View.SetTheme(light);
                UpdateThemeButton();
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

    private Control Manage(string section, string title, string description, Control? commands, params Control[] content)
    {
        if (commands is not null && commandBar is not null)
        {
            if (commands is Button button) button.HorizontalAlignment = HorizontalAlignment.Right;
            pageCommands.Content = commands;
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
        int forecastDays = ForecastDays.Read(settings);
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
            View.Text(hasLocation ? $"預報地區：{city} {towns.Length} 區（每區一張圖）　｜　{forecastDays} 天預報　｜　Telegram 收件人：{recipients} 位"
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
        var search = View.Field("輸入行政區名稱");
        var rows = new StackPanel();
        var selectedOnly = new CheckBox { Content = "只看已選" };
        var empty = View.Text("", 14, View.Muted);
        var summary = View.Text("", 14, View.Ink, FontWeight.SemiBold);
        var save = ButtonAsync("儲存變更", () =>
        {
            if (county.SelectedItem is not ForecastCity city ||
                !selected.TryGetValue(city.Name, out var chosen) || chosen.Count == 0)
                throw new InvalidDataException("請選擇縣市，並至少勾選一個行政區。");
            var towns = chosen.Distinct().ToArray();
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
            return Task.FromResult($"已儲存 {city.Name}的 {towns.Length} 個行政區，每區各產生一張圖。");
        }, primary: true);
        county.SelectionChanged += (_, _) =>
        {
            search.Text = "";
            Render();
            SetStatus(Status.Attention, "請勾選行政區並儲存。");
        };
        search.TextChanged += (_, _) => RenderRows();
        selectedOnly.IsCheckedChanged += (_, _) => RenderRows();
        Render();
        return Manage("預報資料", "預報地區", "每個已選地區各產生一張天氣圖。", View.Columns("*,Auto", summary, save),
            View.Card(View.Stack(12,
                View.Columns("*,*", View.Labelled("縣市", county), View.Labelled("搜尋行政區", search)))),
            View.Card(View.Stack(8,
                View.Columns("*,Auto", View.Text("行政區", 18, View.Ink, FontWeight.SemiBold), selectedOnly), empty, rows)));

        List<string> Choices(ForecastCity city)
        {
            if (!selected.TryGetValue(city.Name, out var values))
                selected[city.Name] = values = [];
            return values;
        }

        void Render()
        {
            var city = county.SelectedItem as ForecastCity;
            selectedOnly.IsEnabled = search.IsEnabled = city is not null;
            RenderSelection(city is null ? [] : Choices(city));
            RenderRows();
        }

        void RenderSelection(List<string> chosen)
        {
            save.IsEnabled = chosen.Count > 0;
            summary.Text = $"已選 {chosen.Count} 區 · 將產生 {chosen.Count} 張圖";
        }

        void RenderRows()
        {
            rows.Children.Clear();
            empty.IsVisible = true;
            if (county.SelectedItem is not ForecastCity city)
            {
                empty.Text = "請先選擇縣市。";
                return;
            }
            var chosen = Choices(city);
            string query = (search.Text?.Trim() ?? "").Replace('台', '臺');
            bool onlySelected = selectedOnly.IsChecked == true;
            foreach (var district in city.Districts.Where(item =>
                (!onlySelected || chosen.Contains(item.Name)) && item.Name.Replace('台', '臺').Contains(query)))
            {
                var check = new CheckBox { Content = district.Name, IsChecked = chosen.Contains(district.Name),
                    HorizontalAlignment = HorizontalAlignment.Stretch, Padding = new Thickness(10, 5),
                    MinHeight = 36, Background = Brushes.Transparent };
                var row = new Border { Child = check, BorderThickness = new Thickness(0, 0, 0, 1),
                    BorderBrush = View.Edge, Background = check.IsChecked == true ? View.Sidebar : Brushes.Transparent };
                check.IsCheckedChanged += (_, _) =>
                {
                    if (check.IsChecked == true) chosen.Add(district.Name);
                    else chosen.Remove(district.Name);
                    row.Background = check.IsChecked == true ? View.Sidebar : Brushes.Transparent;
                    RenderSelection(chosen);
                    if (onlySelected && check.IsChecked != true)
                    {
                        selectedOnly.Focus();
                        RenderRows();
                    }
                    SetStatus(Status.Attention, "預報地區已調整，請儲存以套用。");
                };
                string coordinate = FormattableString.Invariant($"{district.Latitude:F4}, {district.Longitude:F4}");
                ToolTip.SetTip(check, $"官方預報點：{coordinate}");
                rows.Children.Add(row);
            }
            empty.IsVisible = rows.Children.Count == 0;
            empty.Text = onlySelected && chosen.Count == 0 ? "尚未選取行政區。" : "找不到符合的行政區。";
        }
    }

    private Control GeneralSettingsPage()
    {
        var closeToTray = new ToggleSwitch { IsChecked = CloseToTrayEnabled };
        AutomationProperties.SetName(closeToTray, "關閉視窗時縮到通知區");
        var forecastDays = new ComboBox
        {
            ItemsSource = Enumerable.Range(ForecastDays.Minimum, ForecastDays.Maximum - ForecastDays.Minimum + 1)
                .Select(days => $"{days} 天").ToArray(),
            SelectedIndex = ForecastDays.Read(Settings.Read()) - ForecastDays.Minimum,
            MinWidth = 112
        };
        AutomationProperties.SetName(forecastDays, "預報天數");
        var save = ButtonAsync("儲存設定", () =>
        {
            bool enabled = closeToTray.IsChecked == true;
            if (forecastDays.SelectedIndex < 0) throw new InvalidOperationException(ForecastDays.RangeMessage);
            Settings.Write(new Dictionary<string, JsonElement>
            {
                [CloseToTrayKey] = JsonSerializer.SerializeToElement(enabled),
                [ForecastDays.Key] = JsonSerializer.SerializeToElement(forecastDays.SelectedIndex + ForecastDays.Minimum)
            });
            CloseToTrayEnabled = enabled;
            return Task.FromResult("已儲存一般設定。");
        }, primary: true);
        return Manage("系統設定", "一般設定", "設定報告範圍與視窗行為。", save,
            View.Card(View.Stack(10, View.Columns("*,Auto",
                View.Text("預報天數", 16, View.Ink, FontWeight.SemiBold), forecastDays),
                View.Text("包含今天。資料來源提供的天數較少時，報告會標示實際取得的天數。", 14, View.Muted))),
            View.Card(View.Stack(10, View.Columns("*,Auto",
                View.Text("關閉視窗時縮到通知區", 16, View.Ink, FontWeight.SemiBold), closeToTray),
                View.Text("可從 Windows 通知區重新開啟視窗，或使用圖示選單離開程式。", 14, View.Muted))));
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
