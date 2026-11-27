#Requires -Version 5.1
$ErrorActionPreference = 'Stop'
Add-Type -AssemblyName System.Windows.Forms
[Windows.Forms.Application]::SetUnhandledExceptionMode([Windows.Forms.UnhandledExceptionMode]::ThrowException)
$script:LauncherRoot = Split-Path $PSScriptRoot
$testDirectory = Join-Path $script:LauncherRoot ('.whisper-runner/cancellation-test-' + [guid]::NewGuid())
[void][IO.Directory]::CreateDirectory($testDirectory)
$source = [IO.File]::ReadAllText((Join-Path $script:LauncherRoot 'Whisper-Launcher.ps1'))
$source = $source.Replace('$PSScriptRoot', '$script:LauncherRoot').Replace('[void]$form.ShowDialog()', '& $script:AssertLauncher')
$source = $source.Replace("Join-Path `$script:LauncherRoot 'Run-Whisper.ps1'", "Join-Path '$testDirectory' 'runner.ps1'")

function Wait-Until([scriptblock]$Condition) {
    $deadline = [DateTime]::UtcNow.AddSeconds(20)
    do {
        [Windows.Forms.Application]::DoEvents()
        if (& $Condition) { return }
        Start-Sleep -Milliseconds 20
    } while ([DateTime]::UtcNow -lt $deadline)
    throw 'Timed out waiting for launcher/process cleanup.'
}

# Use real child processes and pipe reads, without loading models or touching defaults.
$runnerSource = @'
param($MediaPath, $SettingsPath, $LauncherGate, [switch]$OpenOutput)
$gate = [Threading.EventWaitHandle]::OpenExisting($LauncherGate)
try { if (-not $gate.WaitOne(30000)) { exit 2 } } finally { $gate.Dispose() }
[Console]::OutputEncoding = [Text.UTF8Encoding]::new($false)
[Console]::WriteLine('Runner started')
[Console]::Error.WriteLine('Progress: 79%')
if ($MediaPath -like '*success.wav') { [Console]::WriteLine('Saved to test output'); exit 0 }
if ($MediaPath -like '*fail.wav') { [Console]::Error.WriteLine('Synthetic decode failure'); exit 7 }
$child = Start-Process -FilePath (Join-Path $env:SystemRoot 'System32\WindowsPowerShell\v1.0\powershell.exe') -ArgumentList '-NoProfile -Command Start-Sleep -Seconds 120' -WindowStyle Hidden -PassThru
[IO.File]::WriteAllText("$MediaPath.child", [string]$child.Id)
Start-Sleep -Seconds 120
'@
$script:TestDirectory = $testDirectory
$script:AssertLauncher = {
    $form.StartPosition = 'Manual'
    $form.Location = [Drawing.Point]::new(-32000, -32000)
    $form.ShowInTaskbar = $false
    $form.Show()
    foreach ($case in 'cancel', 'success', 'fail', 'close') {
        $media = Join-Path $script:TestDirectory "$case.wav"
        [IO.File]::WriteAllText($media, 'test input')
        $mediaPath.Text = $media
        $start.PerformClick()
        if (-not $run.Process -or -not $cancel.Enabled -or $start.Enabled) { throw "Could not start $case : $($status.Text)" }
        if ($case -in 'cancel', 'close') {
            Wait-Until { Test-Path -LiteralPath "$media.child" }
            $child = [Diagnostics.Process]::GetProcessById([int][IO.File]::ReadAllText("$media.child"))
            if ($case -eq 'close') { $form.Close() } else { $cancel.PerformClick(); $cancel.PerformClick() }
            Wait-Until { -not $run.Process }
            if (-not $child.WaitForExit(5000)) { throw 'Cancellation left a child process running.' }
            $child.Dispose()
            if ($case -eq 'cancel' -and $status.Text -notlike 'Cancelled.*') { throw "Wrong $case cancellation status: $($status.Text)" }
        } else {
            Wait-Until { -not $run.Process }
            $expected = if ($case -eq 'success') { 'Transcription complete.*' } else { 'Transcription failed.*' }
            if ($status.Text -notlike $expected) { throw "Wrong $case status: $($status.Text)" }
        }
        $savedLog = [IO.File]::ReadAllText($run.LogPath)
        if ($case -in 'cancel', 'close' -and $savedLog -notmatch 'Cancelled\.') { throw 'Missing cancellation outcome.' }
        if ($savedLog -notmatch 'Runner started' -or $savedLog -notmatch 'Progress: 79%' -or $savedLog -notmatch 'Runner exit code:') {
            throw 'Persistent log lost stdout, stderr or final status.'
        }
        if ($run.Settings -or $run.Job -or $run.Gate) { throw 'Run resources were not reset.' }
        if ($case -ne 'close' -and (-not $start.Enabled -or $cancel.Enabled)) { throw 'Run buttons were not reset.' }
        [IO.File]::Delete($run.LogPath)
    }
    if ($form.Visible) { throw 'Closing an active run did not close the form.' }
}

try {
    [IO.File]::WriteAllText((Join-Path $testDirectory 'runner.ps1'), $runnerSource)
    $settingsPath = Join-Path $testDirectory 'settings.json'
    [IO.File]::WriteAllText($settingsPath, '{"model":"small","device":"cpu","language":"en","task":"transcribe","output_format":"txt"}')
    & ([scriptblock]::Create($source)) -SettingsPath $settingsPath

    # Kill the PowerShell window host itself, bypassing FormClosing and finally.
    $guiHarness = @'
param($LauncherRoot, $TestDirectory, $SettingsPath)
$script:LauncherRoot = $LauncherRoot
$script:TestDirectory = $TestDirectory
$script:AssertLauncher = {
    $form.StartPosition = 'Manual'
    $form.Location = [Drawing.Point]::new(-32000, -32000)
    $form.ShowInTaskbar = $false
    $form.Show()
    $mediaPath.Text = Join-Path $script:TestDirectory 'forced-gui.wav'
    $start.PerformClick()
    if (-not $run.Process) { throw $status.Text }
    [IO.File]::WriteAllText((Join-Path $script:TestDirectory 'forced-gui.runner'), [string]$run.Process.Id)
    while ($run.Process) { [Windows.Forms.Application]::DoEvents(); Start-Sleep -Milliseconds 20 }
}
$source = [IO.File]::ReadAllText((Join-Path $LauncherRoot 'Whisper-Launcher.ps1'))
$source = $source.Replace('$PSScriptRoot', '$script:LauncherRoot').Replace('[void]$form.ShowDialog()', '& $script:AssertLauncher')
$source = $source.Replace("Join-Path `$script:LauncherRoot 'Run-Whisper.ps1'", "Join-Path `$script:TestDirectory 'runner.ps1'")
& ([scriptblock]::Create($source)) -SettingsPath $SettingsPath
'@
    $guiHarnessPath = Join-Path $testDirectory 'forced-gui.ps1'
    [IO.File]::WriteAllText($guiHarnessPath, $guiHarness)
    [IO.File]::WriteAllText((Join-Path $testDirectory 'forced-gui.wav'), 'test input')
    $guiInfo = [Diagnostics.ProcessStartInfo]::new()
    $guiInfo.FileName = Join-Path $env:SystemRoot 'System32\WindowsPowerShell\v1.0\powershell.exe'
    $guiInfo.Arguments = '-NoProfile -STA -ExecutionPolicy Bypass -File "{0}" -LauncherRoot "{1}" -TestDirectory "{2}" -SettingsPath "{3}"' -f $guiHarnessPath, $script:LauncherRoot, $testDirectory, $settingsPath
    $guiInfo.UseShellExecute = $false
    $guiInfo.CreateNoWindow = $true
    $guiOwner = [Diagnostics.Process]::Start($guiInfo)
    try {
        $childMarker = Join-Path $testDirectory 'forced-gui.wav.child'
        Wait-Until { Test-Path -LiteralPath $childMarker }
        $guiOwned = @('forced-gui.runner', 'forced-gui.wav.child' | ForEach-Object {
            [Diagnostics.Process]::GetProcessById([int][IO.File]::ReadAllText((Join-Path $testDirectory $_)))
        })
        $guiOwner.Kill()
        foreach ($process in $guiOwned) {
            if (-not $process.WaitForExit(5000)) { throw 'Killing the GUI host left an owned process running.' }
            $process.Dispose()
        }
    } finally {
        if (-not $guiOwner.HasExited) { $guiOwner.Kill() }
        [void]$guiOwner.WaitForExit(5000)
        $guiOwner.Dispose()
    }

    # Simulate Task Manager killing the actual executable. Its owned PowerShell
    # and a grandchild must terminate even though no finally/close handler can run.
    $forcedSource = @'
param($LauncherGate)
$gate = [Threading.EventWaitHandle]::OpenExisting($LauncherGate)
try { if (-not $gate.WaitOne(30000)) { exit 2 } } finally { $gate.Dispose() }
$child = Start-Process -FilePath (Join-Path $env:SystemRoot 'System32\WindowsPowerShell\v1.0\powershell.exe') -ArgumentList '-NoProfile -Command Start-Sleep -Seconds 120' -WindowStyle Hidden -PassThru
[IO.File]::WriteAllText((Join-Path $PSScriptRoot 'forced.ids'), "$PID,$($child.Id)")
Start-Sleep -Seconds 120
'@
    [IO.File]::WriteAllText((Join-Path $testDirectory 'Run-Whisper.ps1'), $forcedSource)
    Copy-Item -LiteralPath (Join-Path $script:LauncherRoot 'Whisper Launcher.exe') -Destination $testDirectory
    $info = [Diagnostics.ProcessStartInfo]::new()
    $info.FileName = Join-Path $testDirectory 'Whisper Launcher.exe'
    $info.UseShellExecute = $false
    $info.CreateNoWindow = $true
    $owner = [Diagnostics.Process]::Start($info)
    try {
        $idsPath = Join-Path $testDirectory 'forced.ids'
        Wait-Until { Test-Path -LiteralPath $idsPath }
        $owned = @([IO.File]::ReadAllText($idsPath).Split(',') | ForEach-Object { [Diagnostics.Process]::GetProcessById([int]$_) })
        $owner.Kill()
        foreach ($process in $owned) {
            if (-not $process.WaitForExit(5000)) { throw 'Killing the executable left an owned process running.' }
            $process.Dispose()
        }
    } finally {
        if (-not $owner.HasExited) { $owner.Kill() }
        [void]$owner.WaitForExit(5000)
        $owner.Dispose()
    }
    Write-Output 'Passed Cancel, retry, close during run, forced executable termination, descendant termination, success/failure and persistent logging checks.'
} finally {
    # Only files generated inside this uniquely named test directory are removed.
    Get-ChildItem -LiteralPath $testDirectory -File | ForEach-Object { [IO.File]::Delete($_.FullName) }
    [IO.Directory]::Delete($testDirectory)
}
