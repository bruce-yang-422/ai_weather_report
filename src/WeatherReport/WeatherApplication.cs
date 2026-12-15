using Avalonia;
using Avalonia.Controls;
using Avalonia.Controls.ApplicationLifetimes;
using Avalonia.Markup.Xaml;

namespace WeatherReport;

internal sealed partial class WeatherApplication : Application
{
    public override void Initialize() => AvaloniaXamlLoader.Load(this);

    public override void OnFrameworkInitializationCompleted()
    {
        if (ApplicationLifetime is IClassicDesktopStyleApplicationLifetime desktop)
        {
            var window = new WeatherWindow();
            desktop.MainWindow = window;
            if (OperatingSystem.IsWindows() && window.Icon is { } icon)
                ConfigureTray(desktop, window, icon);
        }
        base.OnFrameworkInitializationCompleted();
    }

    private void ConfigureTray(IClassicDesktopStyleApplicationLifetime desktop, WeatherWindow window, WindowIcon icon)
    {
        var menu = new NativeMenu();
        var open = new NativeMenuItem("開啟每日天氣報告");
        var exit = new NativeMenuItem("離開程式");
        menu.Items.Add(open);
        menu.Items.Add(new NativeMenuItemSeparator());
        menu.Items.Add(exit);
        var tray = new TrayIcon { Icon = icon, Menu = menu, ToolTipText = window.Title, IsVisible = false };
        TrayIcon.SetIcons(this, new TrayIcons { tray });

        open.Click += (_, _) => RestoreWindow();
        tray.Clicked += (_, _) => RestoreWindow();
        exit.Click += (_, _) => desktop.Shutdown();
        window.Closing += (_, args) =>
        {
            if (args.CloseReason is not (WindowCloseReason.WindowClosing or WindowCloseReason.Undefined)
                || !window.CloseToTrayEnabled)
                return;

            args.Cancel = true;
            tray.IsVisible = true;
            window.Hide();
        };
        desktop.Exit += (_, _) => tray.Dispose();

        void RestoreWindow()
        {
            window.Show();
            if (window.WindowState == WindowState.Minimized)
                window.WindowState = WindowState.Normal;
            window.Activate();
            tray.IsVisible = false;
        }
    }
}
