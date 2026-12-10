# Disable automatic weather reports while preserving the task configuration.
$ErrorActionPreference = 'Stop'
$taskName = 'AI Weather Report - Daily 0800'
$task = Get-ScheduledTask -TaskName $taskName -ErrorAction SilentlyContinue
if (-not $task) {
    Write-Output "Automatic reports are off. Task not found: $taskName"
    return
}
if ($task.State -ne 'Disabled') {
    Disable-ScheduledTask -InputObject $task | Out-Null
}
Get-ScheduledTask -TaskName $taskName | Select-Object TaskName,State
