using Avalonia;
using Avalonia.Automation;
using Avalonia.Controls;
using Avalonia.Input;
using Avalonia.Layout;
using Avalonia.Media;
using Avalonia.Styling;

namespace WeatherReport;

internal static class View
{
    internal static readonly SolidColorBrush Background = new();
    internal static readonly SolidColorBrush Sidebar = new();
    internal static readonly SolidColorBrush Surface = new();
    internal static readonly SolidColorBrush Edge = new();
    internal static readonly SolidColorBrush Ink = new();
    internal static readonly SolidColorBrush Muted = new();
    internal static readonly SolidColorBrush Accent = new();
    internal static readonly SolidColorBrush Success = new();
    internal static readonly SolidColorBrush Warning = new();
    internal static readonly SolidColorBrush Error = new();
    internal static bool IsLight { get; private set; }

    internal static void SetTheme(bool light)
    {
        IsLight = light;
        if (Application.Current is { } app)
            app.RequestedThemeVariant = light ? ThemeVariant.Light : ThemeVariant.Dark;
        Paint(Background, "#101827", "#F3F7FA");
        Paint(Sidebar, "#121E30", "#E9F0F5");
        Paint(Surface, "#1A293E", "#FFFFFF");
        Paint(Edge, "#35465E", "#C9D6E1");
        Paint(Ink, "#E4ECF6", "#152738");
        Paint(Muted, "#ABBBD0", "#435B70");
        Paint(Accent, "#98EBD3", "#096C59");
        Paint(Success, "#8BEAB7", "#127044");
        Paint(Warning, "#FFCA75", "#945D08");
        Paint(Error, "#FFA1A1", "#A52939");

        void Paint(SolidColorBrush brush, string dark, string bright) =>
            brush.Color = Color.Parse(light ? bright : dark);
    }

    internal static TextBlock Text(string text, double size, IBrush brush, FontWeight? weight = null) => new()
    {
        Text = text, FontSize = size, Foreground = brush, FontWeight = weight ?? FontWeight.Normal,
        TextWrapping = TextWrapping.Wrap, VerticalAlignment = VerticalAlignment.Center
    };

    internal static TextBox Field(string label, string value = "", bool secret = false)
    {
        var field = new TextBox { Text = value, PlaceholderText = label, VerticalContentAlignment = VerticalAlignment.Center };
        if (secret) field.PasswordChar = '●';
        AutomationProperties.SetName(field, label);
        return field;
    }

    internal static StackPanel Labelled(string label, Control field) => Stack(5, Text(label, 14, Ink), field);

    internal static Button Button(string label, Action action, string? style = null)
    {
        var button = new Button { Content = label, HorizontalContentAlignment = HorizontalAlignment.Center,
            VerticalContentAlignment = VerticalAlignment.Center };
        if (style is not null) button.Classes.Add(style);
        button.Click += (_, _) => action();
        return button;
    }

    internal static StackPanel Stack(double spacing, params Control[] children)
    {
        var panel = new StackPanel { Spacing = spacing };
        panel.Children.AddRange(children);
        return panel;
    }

    internal static WrapPanel Actions(params Control[] children)
    {
        var panel = new WrapPanel { Orientation = Orientation.Horizontal };
        foreach (var child in children)
        {
            child.Margin = new Thickness(0, 0, 8, 5);
            panel.Children.Add(child);
        }
        return panel;
    }

    internal static Grid Columns(string widths, params Control[] children)
    {
        var grid = new Grid { ColumnDefinitions = new ColumnDefinitions(widths), ColumnSpacing = 10 };
        for (int i = 0; i < children.Length; i++)
        {
            Grid.SetColumn(children[i], i);
            grid.Children.Add(children[i]);
        }
        return grid;
    }

    internal static Border Card(Control content) => new()
    {
        Child = content, Background = Surface, BorderBrush = Edge, BorderThickness = new Thickness(1),
        CornerRadius = new CornerRadius(14), Padding = new Thickness(19)
    };

    internal static Control Page(string title, params Control[] children)
    {
        var layout = Stack(14, [Text(title, 31, Ink, FontWeight.SemiBold), ..children]);
        layout.Margin = new Thickness(25, 21, 25, 15);
        return layout;
    }

    internal static void AttachWindow(Window window, Control body, bool dialog = false)
    {
        window.WindowDecorations = WindowDecorations.None;
        window.ExtendClientAreaToDecorationsHint = true;
        window.Background = Background;
        window.FontFamily = new FontFamily("Segoe UI, Microsoft JhengHei");
        var title = new Border
        {
            Background = Sidebar, Padding = new Thickness(15, 0),
            Child = Text(window.Title ?? "", 12, Muted, FontWeight.SemiBold)
        };
        title.PointerPressed += (_, args) =>
        {
            if (!args.GetCurrentPoint(title).Properties.IsLeftButtonPressed) return;
            if (args.ClickCount == 2 && !dialog)
                window.WindowState = window.WindowState == WindowState.Maximized ? WindowState.Normal : WindowState.Maximized;
            else if (args.ClickCount == 1) window.BeginMoveDrag(args);
        };
        var chrome = new StackPanel { Orientation = Orientation.Horizontal, VerticalAlignment = VerticalAlignment.Center, Margin = new Thickness(0, 0, 5, 0) };
        if (!dialog)
        {
            ChromeButton("—", "最小化", () => window.WindowState = WindowState.Minimized);
            ChromeButton("□", "最大化或還原", () =>
                window.WindowState = window.WindowState == WindowState.Maximized ? WindowState.Normal : WindowState.Maximized);
        }
        ChromeButton("×", "關閉", window.Close);
        var top = Columns("*,Auto", title, chrome);
        top.Background = Sidebar;
        var layout = new Grid { RowDefinitions = new RowDefinitions("38,*") };
        layout.Children.Add(top);
        Grid.SetRow(body, 1);
        layout.Children.Add(body);
        window.Content = new Border { Child = layout, BorderBrush = Edge, BorderThickness = new Thickness(1) };
        if (dialog) window.KeyDown += (_, args) => { if (args.Key == Key.Escape) window.Close(); };

        void ChromeButton(string glyph, string name, Action action)
        {
            var button = Button(glyph, action, "chrome");
            AutomationProperties.SetName(button, name);
            ToolTip.SetTip(button, name);
            chrome.Children.Add(button);
        }
    }
}
