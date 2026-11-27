#Requires -Version 5.1
param([string]$SettingsPath)

$ErrorActionPreference = 'Stop'
Add-Type -AssemblyName System.Windows.Forms
Add-Type -AssemblyName System.Drawing
if (-not ('LauncherProcessJob' -as [type])) {
    Add-Type -Path (Join-Path $PSScriptRoot 'LauncherProcessJob.cs')
}
[System.Windows.Forms.Application]::EnableVisualStyles()

function Add-Label($row, $text) {
    $label = [System.Windows.Forms.Label]::new()
    $label.Text = $text
    $label.AutoSize = $true
    $label.Anchor = 'Left'
    $layout.Controls.Add($label, 0, $row)
}

function Add-Setting($row, $name, $label, [Collections.IDictionary]$choices) {
    Add-Label $row $label
    $combo = [System.Windows.Forms.ComboBox]::new()
    $combo.AccessibleName = $label
    $combo.Dock = 'Fill'
    $combo.DropDownStyle = 'DropDownList'
    $combo.Tag = $choices
    $combo.Items.AddRange([object[]]@($choices.Keys))
    foreach ($choice in $choices.GetEnumerator()) {
        if ($choice.Value -ceq $settings.$name) {
            $combo.SelectedItem = $choice.Key
            break
        }
    }
    $layout.Controls.Add($combo, 1, $row)
    $layout.SetColumnSpan($combo, 2)
    $fields[$name] = $combo
}

function Get-SelectedSettings {
    $selected = [ordered]@{}
    foreach ($name in $fields.Keys) {
        $combo = $fields[$name]
        if ($combo.SelectedIndex -lt 0) { throw "Choose a value for $($combo.AccessibleName)." }
        $selected[$name] = $combo.Tag[$combo.SelectedItem]
    }
    $pair = @($mixedFirst.Tag[$mixedFirst.SelectedItem], $mixedSecond.Tag[$mixedSecond.SelectedItem])
    if ($selected.language -eq 'multilingual' -and ($pair[0] -or $pair[1])) {
        if (-not $pair[0] -or -not $pair[1] -or $pair[0] -ceq $pair[1]) {
            throw 'Choose two different mixed languages, or leave both as Any language.'
        }
    }
    # Retain the pair when switching modes; only mixed-language runs apply it.
    $selected['mixed_languages'] = if ($pair[0] -and $pair[1] -and $pair[0] -cne $pair[1]) { $pair } else { $null }
    $selected['word_timestamps'] = $wordTimestamps.Checked
    $selected['normalize_audio'] = $normalizeAudio.Checked
    $selected['condition_on_previous_text'] = $previousText.Checked
    $selected['hallucination_filter'] = $hallucinationFilter.Checked
    $selected['vocabulary'] = $vocabulary.Text.Trim()
    $selected['glossary_path'] = if ($glossaryPath.Text.Trim()) { $glossaryPath.Text.Trim() } else { $null }
    if ($selected.model.EndsWith('.en') -and
        ($selected.language -notin $null, 'en' -or $selected.task -ne 'transcribe')) {
        throw 'English-only models support English transcription only.'
    }
    if ($selected.task -eq 'translate' -and $selected.model -in 'turbo', 'large-v3-turbo') {
        throw "Choose a multilingual model such as 'small' for English translation."
    }
    return $selected
}

function Save-Settings([string]$Json) {
    # Replace the file in one operation so other launches always read a complete preset.
    $temporary = Join-Path ([IO.Path]::GetDirectoryName($SettingsPath)) ([IO.Path]::GetRandomFileName())
    try {
        [IO.File]::WriteAllText($temporary, "$Json`r`n")
        if ([IO.File]::Exists($SettingsPath)) {
            [IO.File]::Replace($temporary, $SettingsPath, [NullString]::Value)
        } else {
            [IO.File]::Move($temporary, $SettingsPath)
        }
    } finally {
        [IO.File]::Delete($temporary)
    }
}

function Add-LogChunk($stream, [string]$chunk, [Collections.Generic.List[string]]$lines) {
    foreach ($part in [regex]::Matches($chunk, '[^\r\n]+|[\r\n]')) {
        switch ($part.Value) {
            "`r" {
                # Wait for the next character so CRLF still ends a normal log line.
                $stream.CarriageReturn = $true
            }
            "`n" {
                $line = $stream.Line.ToString()
                if (-not [string]::IsNullOrWhiteSpace($line)) { $lines.Add($line) }
                [void]$stream.Line.Clear()
                $stream.CarriageReturn = $false
            }
            default {
                if ($stream.CarriageReturn) {
                    [void]$stream.Line.Clear()
                    $stream.CarriageReturn = $false
                }
                [void]$stream.Line.Append($part.Value)
            }
        }
    }
}

$SettingsPath = $ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($SettingsPath)
$settingsWarning = ''
try {
    $settings = Get-Content -LiteralPath $SettingsPath -Raw -Encoding UTF8 | ConvertFrom-Json
    if ($settings -isnot [pscustomobject]) { throw 'The settings must be a JSON object.' }
    if ($settings.PSObject.Properties.Name -cnotcontains 'device') {
        $settings | Add-Member -NotePropertyName device -NotePropertyValue 'cpu'
    }
} catch {
    $settingsWarning = "Could not read the saved settings. $($_.Exception.Message)"
    $settings = [pscustomobject]@{model='medium'; device='auto'; language=$null; task='transcribe'; output_format='srt'}
}
# Missing options retain earlier releases' behavior when opening an older settings file.
if ($settings.PSObject.Properties.Name -cnotcontains 'decoding_preset') {
    $settings | Add-Member -NotePropertyName decoding_preset -NotePropertyValue 'standard'
}

# The catalog matches the models and language codes in the pinned Whisper release.
$options = Get-Content -LiteralPath (Join-Path $PSScriptRoot 'whisper-options.json') -Raw -Encoding UTF8 | ConvertFrom-Json
$models = [ordered]@{}
foreach ($model in $options.models) { $models[$model] = $model }
$languages = [ordered]@{
    'Auto-detect' = $null
    'Mixed languages (faster-whisper)' = 'multilingual'
}
foreach ($language in $options.languages.PSObject.Properties) {
    $languages["$($language.Value) ($($language.Name))"] = $language.Name
}

$version = (Get-Content -LiteralPath (Join-Path $PSScriptRoot 'VERSION') -Raw).Trim()
$form = [System.Windows.Forms.Form]::new()
$form.Text = 'Whisper Launcher'
$form.StartPosition = 'CenterScreen'
$form.Font = [System.Drawing.Font]::new('Segoe UI', 10)
$form.AutoScaleMode = 'Font'
$form.ClientSize = [System.Drawing.Size]::new(800, 858)
$form.MinimumSize = [System.Drawing.Size]::new(720, 808)

$layout = [System.Windows.Forms.TableLayoutPanel]::new()
$layout.Dock = 'Fill'
$layout.Padding = [System.Windows.Forms.Padding]::new(16)
$layout.ColumnCount = 3
$layout.RowCount = 18
[void]$layout.ColumnStyles.Add([System.Windows.Forms.ColumnStyle]::new('Absolute', 156))
[void]$layout.ColumnStyles.Add([System.Windows.Forms.ColumnStyle]::new('Percent', 100))
[void]$layout.ColumnStyles.Add([System.Windows.Forms.ColumnStyle]::new('AutoSize'))
for ($row = 0; $row -lt 17; $row++) {
    [void]$layout.RowStyles.Add([System.Windows.Forms.RowStyle]::new('AutoSize'))
}
[void]$layout.RowStyles.Add([System.Windows.Forms.RowStyle]::new('Percent', 100))
$form.Controls.Add($layout)

# Add the menu after the fill panel so the panel is docked below it.
$menu = [System.Windows.Forms.MenuStrip]::new()
$fileMenu = [System.Windows.Forms.ToolStripMenuItem]::new('&File')
$exitItem = [System.Windows.Forms.ToolStripMenuItem]::new('E&xit')
$exitItem.Add_Click({ $form.Close() })
[void]$fileMenu.DropDownItems.Add($exitItem)

$helpMenu = [System.Windows.Forms.ToolStripMenuItem]::new('&Help')
$aboutItem = [System.Windows.Forms.ToolStripMenuItem]::new('&About...')
$aboutItem.Add_Click({
    $aboutText = @"
Whisper Launcher $version

Transcribe or translate audio and video files locally on Windows.
Uses OpenAI Whisper for single-language recordings and faster-whisper for mixed-language recordings.
"@
    [void][System.Windows.Forms.MessageBox]::Show($form, $aboutText, 'About Whisper Launcher', 'OK', 'Information')
})
[void]$helpMenu.DropDownItems.Add($aboutItem)
$menu.Items.AddRange(@($fileMenu, $helpMenu))
$form.MainMenuStrip = $menu
$form.Controls.Add($menu)

Add-Label 0 'Audio or video'
$mediaPath = [System.Windows.Forms.TextBox]::new()
$mediaPath.AccessibleName = 'Audio or video file path'
$mediaPath.Dock = 'Fill'
$layout.Controls.Add($mediaPath, 1, 0)
$browse = [System.Windows.Forms.Button]::new()
$browse.Text = 'Browse...'
$browse.AutoSize = $true
$layout.Controls.Add($browse, 2, 0)

$fields = [ordered]@{}
Add-Setting 1 'model' 'Model' $models
Add-Setting 2 'device' 'Device' ([ordered]@{'Automatic (NVIDIA or CPU)'='auto'; 'CPU'='cpu'; 'NVIDIA CUDA'='cuda'})
Add-Setting 3 'language' 'Source language' $languages
# Store the two selectors together as mixed_languages in saved and per-run settings.
$mixedChoices = [ordered]@{'Any language'=$null}
foreach ($language in $options.languages.PSObject.Properties) {
    $mixedChoices["$($language.Value) ($($language.Name))"] = $language.Name
}
foreach ($index in 0, 1) {
    $name = 'mixed_language_' + $index
    $code = if ($settings.mixed_languages -and $settings.mixed_languages.Count -eq 2) { $settings.mixed_languages[$index] } else { $null }
    $settings | Add-Member -NotePropertyName $name -NotePropertyValue $code -Force
    Add-Setting (4 + $index) $name ('Mixed language ' + (1 + $index)) $mixedChoices
}
$mixedFirst = $fields['mixed_language_0']
$mixedSecond = $fields['mixed_language_1']
$fields.Remove('mixed_language_0')
$fields.Remove('mixed_language_1')
$updateMixedLanguages = {
    $enabled = $fields['language'].Tag[$fields['language'].SelectedItem] -eq 'multilingual'
    $mixedFirst.Enabled = $enabled
    $mixedSecond.Enabled = $enabled
}
$fields['language'].Add_SelectedIndexChanged($updateMixedLanguages)
& $updateMixedLanguages
Add-Setting 6 'task' 'Task' ([ordered]@{'Transcribe'='transcribe'; 'Translate to English'='translate'})
Add-Setting 7 'output_format' 'Output format' ([ordered]@{
    'SubRip subtitles (.srt)'='srt'
    'Plain text (.txt)'='txt'
    'WebVTT subtitles (.vtt)'='vtt'
    'Tab-separated text (.tsv)'='tsv'
    'JSON (.json)'='json'
    'All formats'='all'
})

$wordTimestamps = [System.Windows.Forms.CheckBox]::new()
$wordTimestamps.Text = 'Word-by-word timing (SRT, VTT, JSON)'
$wordTimestamps.AccessibleName = 'Word-by-word timing'
$wordTimestamps.AutoSize = $true
$wordTimestamps.Checked = $settings.word_timestamps -is [bool] -and $settings.word_timestamps
$layout.Controls.Add($wordTimestamps, 1, 8)
$layout.SetColumnSpan($wordTimestamps, 2)
$toolTips = [System.Windows.Forms.ToolTip]::new()
$toolTips.AutoPopDelay = 15000
foreach ($combo in $mixedFirst, $mixedSecond) {
    $toolTips.SetToolTip($combo, 'Select two different languages to choose between for each speech chunk. Leave both as Any language for unrestricted detection. Short switches within a sentence can still be difficult.')
}
$toolTips.SetToolTip($wordTimestamps, 'SRT: one subtitle per word. VTT: inline word-start times. JSON: word start/end times. Also included with All formats.')
$outputFormat = $fields['output_format']
$updateWordTimestamps = {
    # Keep the setting visible and retain its preference for formats without word timing.
    $wordTimestamps.Enabled = $outputFormat.SelectedIndex -ge 0 -and
        $outputFormat.Tag[$outputFormat.SelectedItem] -in 'srt', 'vtt', 'json', 'all'
}
$outputFormat.Add_SelectedIndexChanged($updateWordTimestamps)
& $updateWordTimestamps

Add-Setting 9 'decoding_preset' 'Decoding preset' ([ordered]@{
    'Standard'='standard'
    'Accuracy (5 beams, slower)'='accuracy'
})
$normalizeAudio = [System.Windows.Forms.CheckBox]::new()
$normalizeAudio.Text = 'Normalize quiet speech (noise check only when boosting)'
$normalizeAudio.AccessibleName = 'Normalize quiet speech'
$normalizeAudio.AutoSize = $true
$normalizeAudio.Checked = $settings.normalize_audio -is [bool] -and $settings.normalize_audio
$layout.Controls.Add($normalizeAudio, 1, 10)
$layout.SetColumnSpan($normalizeAudio, 2)
$toolTips.SetToolTip($normalizeAudio, 'Raise quiet sections by at most 12 dB with peak protection. Reduce stationary noise gently only in boosted sections with a measurable noise floor. Original media and timestamps are preserved.')

$previousText = [System.Windows.Forms.CheckBox]::new()
$previousText.Text = 'Use previous text as context'
$previousText.AccessibleName = 'Use previous text as context'
$previousText.AutoSize = $true
$previousText.Checked = if ($settings.condition_on_previous_text -is [bool]) {
    $settings.condition_on_previous_text
} else { $settings.decoding_preset -ne 'accuracy' -and $settings.language -ne 'multilingual' }
$layout.Controls.Add($previousText, 1, 11)
$layout.SetColumnSpan($previousText, 2)
$toolTips.SetToolTip($previousText, 'Off helps prevent repetition and errors carrying into later windows. Vocabulary stays available with either choice. Selecting Accuracy turns this off; you can turn it back on.')
$fields['decoding_preset'].Add_SelectedIndexChanged({
    $preset = $fields['decoding_preset']
    $previousText.Checked = $preset.Tag[$preset.SelectedItem] -eq 'standard' -and $fields['language'].Tag[$fields['language'].SelectedItem] -ne 'multilingual'
})

$hallucinationFilter = [System.Windows.Forms.CheckBox]::new()
$hallucinationFilter.Text = 'Filter possible hallucinations near long silences'
$hallucinationFilter.AccessibleName = 'Filter silence hallucinations'
$hallucinationFilter.AutoSize = $true
$hallucinationFilter.Checked = $settings.hallucination_filter -is [bool] -and $settings.hallucination_filter
$layout.Controls.Add($hallucinationFilter, 1, 12)
$layout.SetColumnSpan($hallucinationFilter, 2)
$toolTips.SetToolTip($hallucinationFilter, 'Use word alignment to skip possible hallucinations around silences longer than 2 seconds. Can add processing time even for TXT/TSV. Test against quiet speech before relying on the filter.')

Add-Label 13 'Names / vocabulary'
$vocabulary = [System.Windows.Forms.TextBox]::new()
$vocabulary.AccessibleName = 'Names and vocabulary'
$vocabulary.Multiline = $true
$vocabulary.ScrollBars = 'Vertical'
$vocabulary.Height = 58
$vocabulary.Dock = 'Fill'
$vocabulary.Text = [string]$settings.vocabulary
$layout.Controls.Add($vocabulary, 1, 13)
$layout.SetColumnSpan($vocabulary, 2)
$toolTips.SetToolTip($vocabulary, 'Add names such as Ainhoa, Tzeitel, separated by commas, semicolons or new lines. These have priority over glossary terms. Hints guide recognition; they do not force replacements.')

Add-Label 14 'Glossary text file'
$glossaryPath = [System.Windows.Forms.TextBox]::new()
$glossaryPath.AccessibleName = 'Glossary text file'
$glossaryPath.Dock = 'Fill'
$glossaryPath.Text = [string]$settings.glossary_path
$layout.Controls.Add($glossaryPath, 1, 14)
$glossaryBrowse = [System.Windows.Forms.Button]::new()
$glossaryBrowse.Text = 'Browse...'
$glossaryBrowse.AccessibleName = 'Browse glossary'
$glossaryBrowse.AutoSize = $true
$layout.Controls.Add($glossaryBrowse, 2, 14)
$toolTips.SetToolTip($glossaryPath, 'Optional UTF-8 text file, one phrase per line; # starts a comment line. Relative paths refer to the launcher folder. Clear this field for recordings unrelated to the glossary.')
$glossaryBrowse.Add_Click({
    $dialog = [System.Windows.Forms.OpenFileDialog]::new()
    try {
        $dialog.Title = 'Choose vocabulary glossary'
        $dialog.Filter = 'Text files|*.txt|All files (*.*)|*.*'
        $dialog.InitialDirectory = $PSScriptRoot
        $dialog.RestoreDirectory = $true
        if ($dialog.ShowDialog($form) -eq 'OK') { $glossaryPath.Text = $dialog.FileName }
    } finally { $dialog.Dispose() }
})

$actions = [System.Windows.Forms.FlowLayoutPanel]::new()
$actions.AutoSize = $true
$actions.Dock = 'Fill'
$start = [System.Windows.Forms.Button]::new()
$start.Text = 'Transcribe'
$start.AutoSize = $true
$save = [System.Windows.Forms.Button]::new()
$save.Text = 'Save as defaults'
$save.AutoSize = $true
$cancel = [System.Windows.Forms.Button]::new()
$cancel.Text = 'Cancel'
$cancel.AutoSize = $true
$cancel.Enabled = $false
$actions.Controls.AddRange(@($start, $cancel, $save))
$layout.Controls.Add($actions, 0, 15)
$layout.SetColumnSpan($actions, 3)
$form.AcceptButton = $start

$status = [System.Windows.Forms.Label]::new()
$status.Text = 'Choose an audio or video file to get started.'
$status.AutoSize = $true
$layout.Controls.Add($status, 0, 16)
$layout.SetColumnSpan($status, 3)

$log = [System.Windows.Forms.TextBox]::new()
$log.AccessibleName = 'Transcription log'
$log.Multiline = $true
$log.ReadOnly = $true
$log.ScrollBars = 'Vertical'
$log.Dock = 'Fill'
$layout.Controls.Add($log, 0, 17)
$layout.SetColumnSpan($log, 3)
if ($settingsWarning) { $log.Text = $settingsWarning }

$browse.Add_Click({
    $dialog = [System.Windows.Forms.OpenFileDialog]::new()
    try {
        $dialog.Title = 'Choose audio or video to transcribe'
        $dialog.Filter = 'Audio and video files|*.aac;*.aiff;*.avi;*.flac;*.m4a;*.m4v;*.mkv;*.mov;*.mp3;*.mp4;*.mpeg;*.mpg;*.ogg;*.opus;*.wav;*.webm;*.wma;*.wmv|All files (*.*)|*.*'
        $dialog.CheckFileExists = $true
        $dialog.RestoreDirectory = $true
        if ($dialog.ShowDialog($form) -eq 'OK') { $mediaPath.Text = $dialog.FileName }
    } finally {
        $dialog.Dispose()
    }
})

$save.Add_Click({
    try {
        Save-Settings (Get-SelectedSettings | ConvertTo-Json)
        $status.Text = 'Saved these settings as defaults.'
    } catch {
        $status.Text = $_.Exception.Message
    }
})

$run = @{Process=$null; Settings=$null; Streams=[ordered]@{}; LogTail=''; Started=$null;
    Job=$null; Gate=$null; Cancelled=$false; CloseWhenFinished=$false; LogWriter=$null; LogPath=$null; LogError=$null}

function Write-RunLog([string]$Text) {
    if (-not $run.LogWriter) { return }
    try { $run.LogWriter.Write($Text) } catch {
        # A full disk must not stop pipe draining, cancellation or window shutdown.
        $run.LogError = $_.Exception.Message
        try { $run.LogWriter.Dispose() } catch { }
        $run.LogWriter = $null
    }
}

function Stop-Run {
    if (-not $run.Process -or $run.Cancelled) { return }
    # TerminateJobObject requests termination without waiting on Python or native inference.
    # The timer continues draining streams until the terminated processes release their pipes.
    $run.Job.Terminate()
    $run.Cancelled = $true
    $cancel.Enabled = $false
    $status.Text = 'Cancelling setup and transcription...'
}
$cancel.Add_Click({
    try { Stop-Run } catch { $status.Text = "Could not cancel. $($_.Exception.Message)" }
})

$timer = [System.Windows.Forms.Timer]::new()
$timer.Interval = 150
$timer.Add_Tick({
    # Keep the window visibly active while decoding, installing packages, or waiting for downloads.
    $elapsed = [DateTime]::UtcNow - $run.Started
    $activity = if ($run.Cancelled) { 'Cancelling setup and transcription...' } else { 'Running setup and transcription...' }
    $status.Text = '{0} {1} elapsed' -f $activity, $elapsed.ToString('hh\:mm\:ss')
    # Poll both redirected streams without blocking the form or filling either pipe.
    $lines = [Collections.Generic.List[string]]::new()
    foreach ($stream in @($run.Streams.Values)) {
        for ($i = 0; $i -lt 16 -and $stream.Pending -and $stream.Pending.IsCompleted; $i++) {
            $length = $stream.Pending.GetAwaiter().GetResult()
            $stream.Pending = $null
            if ($length -eq 0) {
                Add-LogChunk $stream "`n" $lines
                break
            }
            $chunk = [string]::new($stream.Buffer, 0, $length)
            Write-RunLog $chunk
            Add-LogChunk $stream $chunk $lines
            $stream.Pending = $stream.Reader.ReadAsync($stream.Buffer, 0, $stream.Buffer.Length)
        }
    }

    # Only replace the unfinished lines at the end, leaving completed messages in place.
    $unfinished = foreach ($stream in $run.Streams.Values) {
        $line = $stream.Line.ToString()
        if (-not [string]::IsNullOrWhiteSpace($line)) { $line }
    }
    $tail = $unfinished -join "`r`n"
    if ($lines.Count -or $tail -cne $run.LogTail) {
        $completed = if ($lines.Count) { ($lines -join "`r`n") + "`r`n" } else { '' }
        $log.Select($log.TextLength - $run.LogTail.Length, $run.LogTail.Length)
        $log.SelectedText = $completed + $tail
        $log.SelectionStart = $log.TextLength
        $log.ScrollToCaret()
        $run.LogTail = $tail
    }

    if ($run.Process.HasExited -and -not ($run.Streams.Values | Where-Object { $_.Pending })) {
        $timer.Stop()
        $status.Text = if ($run.Cancelled) {
            'Cancelled. Choose a smaller model or click Transcribe to start again.'
        } elseif ($run.Process.ExitCode -eq 0) {
            'Transcription complete. The log shows where your files were saved.'
        } else {
            'Transcription failed. See the log for details.'
        }
        Write-RunLog ("`r`n{0} Runner exit code: {1}.`r`n" -f $status.Text, $run.Process.ExitCode)
        if ($run.LogWriter) { $run.LogWriter.Dispose() }
        $run.LogWriter = $null
        if ($run.LogError) {
            $log.AppendText("`r`nCould not finish saving log $($run.LogPath): $($run.LogError)`r`n")
        } else {
            $log.AppendText("`r`nLog saved to $($run.LogPath)`r`n")
        }
        $run.Process.Dispose()
        $run.Process = $null
        $run.Job.Dispose()
        $run.Job = $null
        $run.Gate.Dispose()
        $run.Gate = $null
        $run.Streams.Clear()
        [IO.File]::Delete($run.Settings)
        $run.Settings = $null
        $start.Enabled = $true
        $cancel.Enabled = $false
        if ($run.CloseWhenFinished) { $form.Close() }
    }
})

$start.Add_Click({
    try {
        $json = Get-SelectedSettings | ConvertTo-Json
        $path = $mediaPath.Text.Trim().Trim('"')
        $file = if ($path) { Get-Item -LiteralPath $path -ErrorAction SilentlyContinue }
        if ($file -isnot [IO.FileInfo]) { throw 'Choose an existing audio or video file.' }

        # Give each run its own preset so saving defaults cannot change a run during setup.
        $run.Settings = [IO.Path]::GetTempFileName()
        [IO.File]::WriteAllText($run.Settings, $json)
        $runner = Join-Path $PSScriptRoot 'Run-Whisper.ps1'
        $info = [Diagnostics.ProcessStartInfo]::new()
        $info.FileName = Join-Path $env:SystemRoot 'System32\WindowsPowerShell\v1.0\powershell.exe'
        # The runner waits for assignment to its job before it may spawn any children.
        $gateName = 'Local\Whisper-' + [guid]::NewGuid().ToString('N')
        $run.Gate = [Threading.EventWaitHandle]::new($false, [Threading.EventResetMode]::ManualReset, $gateName)
        $run.Job = [LauncherProcessJob]::new()
        $info.Arguments = '-NoProfile -NonInteractive -ExecutionPolicy Bypass -File "{0}" -MediaPath "{1}" -SettingsPath "{2}" -LauncherGate "{3}" -OpenOutput' -f $runner, $file.FullName, $run.Settings, $gateName
        $info.UseShellExecute = $false
        $info.CreateNoWindow = $true
        $info.RedirectStandardOutput = $true
        $info.RedirectStandardError = $true
        $info.StandardOutputEncoding = [Text.Encoding]::UTF8
        $info.StandardErrorEncoding = [Text.Encoding]::UTF8

        $logDirectory = Join-Path $PSScriptRoot '.whisper-runner\logs'
        [void][IO.Directory]::CreateDirectory($logDirectory)
        $run.LogPath = Join-Path $logDirectory ('run-{0}-{1}.log' -f [DateTime]::Now.ToString('yyyyMMdd-HHmmss'), [guid]::NewGuid().ToString('N'))
        $run.LogWriter = [IO.StreamWriter]::new($run.LogPath, $false, [Text.UTF8Encoding]::new($false))
        $run.LogWriter.AutoFlush = $true
        $run.LogError = $null
        $run.LogWriter.WriteLine("Selected: $($file.FullName)`r`nSettings: $json")
        $run.Cancelled = $false
        $run.CloseWhenFinished = $false
        $run.Process = [Diagnostics.Process]::Start($info)
        $run.Job.Assign($run.Process)
        [void]$run.Gate.Set()
        foreach ($name in 'StandardOutput', 'StandardError') {
            $reader = $run.Process.$name
            $buffer = [char[]]::new(4096)
            $run.Streams[$name] = @{
                Reader=$reader
                Buffer=$buffer
                Pending=$reader.ReadAsync($buffer, 0, $buffer.Length)
                Line=[Text.StringBuilder]::new()
                CarriageReturn=$false
            }
        }
        $log.Clear()
        $run.LogTail = ''
        $start.Enabled = $false
        $cancel.Enabled = $true
        $status.Text = 'Running setup and transcription...'
        $run.Started = [DateTime]::UtcNow
        $timer.Start()
    } catch {
        # No setup or inference may survive a partially initialized launch.
        if ($run.Process) {
            if (-not $run.Process.HasExited) { $run.Process.Kill() }
            $run.Process.Dispose()
            $run.Process = $null
        }
        if ($run.Job) { $run.Job.Dispose(); $run.Job = $null }
        if ($run.Gate) { $run.Gate.Dispose(); $run.Gate = $null }
        if ($run.LogWriter) {
            $run.LogWriter.Dispose()
            $run.LogWriter = $null
        }
        $run.Streams.Clear()
        $timer.Stop()
        $start.Enabled = $true
        $cancel.Enabled = $false
        if ($run.Settings) {
            [IO.File]::Delete($run.Settings)
            $run.Settings = $null
        }
        $status.Text = $_.Exception.Message
    }
})

$form.Add_FormClosing({
    param($sender, $eventArgs)
    if ($run.Process) {
        $eventArgs.Cancel = $true
        try {
            $run.CloseWhenFinished = $true
            Stop-Run
        } catch {
            $run.CloseWhenFinished = $false
            $status.Text = "Could not stop the runner. $($_.Exception.Message)"
        }
    }
})

try {
    [void]$form.ShowDialog()
} finally {
    if ($run.Job) { $run.Job.Dispose() }
    if ($run.Gate) { $run.Gate.Dispose() }
    if ($run.LogWriter) { $run.LogWriter.Dispose() }
    $timer.Dispose()
    $toolTips.Dispose()
    $form.Dispose()
}
