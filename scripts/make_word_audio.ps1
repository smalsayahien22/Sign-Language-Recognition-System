# Writes one WAV per word with the Arabic voice of Windows (WinRT SpeechSynthesizer, voice "Microsoft Naayf", ar-SA).
#   powershell -ExecutionPolicy Bypass -File scripts/make_word_audio.ps1 -Json words.json -OutDir src/game/web/words_audio
# words.json: {"0160": "يأكل", ...}. Called by scripts/make_word_audio.py.
param([Parameter(Mandatory=$true)][string]$Json, [Parameter(Mandatory=$true)][string]$OutDir)
$ErrorActionPreference = "Stop"
Add-Type -AssemblyName System.Runtime.WindowsRuntime
[void][Windows.Media.SpeechSynthesis.SpeechSynthesizer, Windows.Media.SpeechSynthesis, ContentType=WindowsRuntime]
[void][Windows.Storage.Streams.DataReader, Windows.Storage.Streams, ContentType=WindowsRuntime]
$asTask = ([System.WindowsRuntimeSystemExtensions].GetMethods() | Where-Object { $_.Name -eq 'AsTask' -and $_.GetParameters().Count -eq 1 -and $_.GetParameters()[0].ParameterType.Name -eq 'IAsyncOperation`1' })[0]
function Await($op, [Type]$type) { $t = $asTask.MakeGenericMethod($type).Invoke($null, @($op)); $t.Wait(-1) | Out-Null; $t.Result }
$voice = [Windows.Media.SpeechSynthesis.SpeechSynthesizer]::AllVoices | Where-Object { $_.Language -like 'ar*' } | Select-Object -First 1
if (-not $voice) { Write-Error "no Arabic voice installed"; exit 2 }
$synth = New-Object Windows.Media.SpeechSynthesis.SpeechSynthesizer
$synth.Voice = $voice
New-Item -ItemType Directory -Force $OutDir | Out-Null
$words = Get-Content -Raw -Encoding UTF8 $Json | ConvertFrom-Json
foreach ($p in $words.PSObject.Properties) {
  $stream = Await ($synth.SynthesizeTextToStreamAsync($p.Value)) ([Windows.Media.SpeechSynthesis.SpeechSynthesisStream])
  $reader = New-Object Windows.Storage.Streams.DataReader($stream)
  [void](Await ($reader.LoadAsync([uint32]$stream.Size)) ([uint32]))
  $bytes = New-Object byte[] ([int]$stream.Size)
  $reader.ReadBytes($bytes)
  [System.IO.File]::WriteAllBytes((Join-Path $OutDir ($p.Name + ".wav")), $bytes)
}
Write-Output ("voice: " + $voice.DisplayName + " (" + $voice.Language + "), words: " + @($words.PSObject.Properties).Count)
