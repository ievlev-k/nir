"""Локальный синтез System.Speech в PCM16, моно 24 кГц."""

import base64
import json
import subprocess
from xml.sax.saxutils import escape

import numpy as np


_SCRIPT = r"""
$ErrorActionPreference = 'Stop'
Add-Type -AssemblyName System.Speech
$voice = [Text.Encoding]::UTF8.GetString([Convert]::FromBase64String([Console]::ReadLine()))
$payload = [Text.Encoding]::UTF8.GetString([Convert]::FromBase64String([Console]::ReadLine())) | ConvertFrom-Json
$synth = [System.Speech.Synthesis.SpeechSynthesizer]::new()
$memory = [IO.MemoryStream]::new()
try {
    $synth.SelectVoice($voice)
    $format = [System.Speech.AudioFormat.SpeechAudioFormatInfo]::new(24000, 16, 1)
    $synth.SetOutputToAudioStream($memory, $format)
    if ($payload.ssml) {
        $culture = $synth.Voice.Culture.Name
        $synth.SpeakSsml('<speak version="1.0" xml:lang="' + $culture +
            '" xmlns="http://www.w3.org/2001/10/synthesis">' + $payload.ssml + '</speak>')
    } else {
        $available = @($synth.GetInstalledVoices() | Where-Object Enabled | ForEach-Object {$_.VoiceInfo.Name})
        $prompt = [System.Speech.Synthesis.PromptBuilder]::new($synth.Voice.Culture)
        foreach ($part in $payload.parts) {
            if ($part.voice) {
                if ($part.voice -notin $available) { throw 'Requested local voice is unavailable' }
                $prompt.StartVoice([string]$part.voice)
                $prompt.AppendText([string]$part.text)
                $prompt.EndVoice()
            } else {
                $prompt.AppendBreak([TimeSpan]::FromMilliseconds($part.pause_ms))
            }
        }
        $synth.Speak($prompt)
    }
    $synth.SetOutputToNull()
    [Console]::WriteLine([Convert]::ToBase64String($memory.ToArray()))
} finally {
    $synth.Dispose()
    $memory.Dispose()
}
"""


def synthesize(timeline, voice, *, rate_percent=0, lowered_voice=None):
    if not any(item["type"] == "speech" and item["text"].strip() for item in timeline):
        return np.empty(0, dtype=np.int16)

    parts = []
    for item in timeline:
        if item["type"] != "speech":
            parts.append(dict(pause_ms=round(item["duration"] * 1000)))
        elif item["text"].strip():
            name = item.get("tts_voice", voice)
            lower = lowered_voice is not None and name == lowered_voice
            parts.append(dict(voice=voice if lower else name, text=item["text"], lower=lower))

    if any(part.get("voice", voice) != voice for part in parts):
        payload = dict(parts=parts)
    else:
        content = []
        for part in parts:
            if "text" in part:
                text = escape(part["text"])
                if part["lower"]:
                    text = f'<prosody pitch="-20%">{text}</prosody>'
                content.append(text)
            else:
                content.append(f'<break time="{part["pause_ms"]}ms"/>')
        ssml = " ".join(content)
        if rate_percent:
            ssml = f'<prosody rate="{100 + rate_percent}%">{ssml}</prosody>'
        payload = dict(ssml=ssml)
    # Текст передаётся как данные stdin, отдельно от команды PowerShell.
    data = b"\n".join(base64.b64encode(value.encode("utf-8"))
                      for value in (voice, json.dumps(payload))) + b"\n"
    command = base64.b64encode(_SCRIPT.encode("utf-16-le")).decode("ascii")
    result = subprocess.run(
        ["powershell.exe", "-NoProfile", "-NonInteractive", "-EncodedCommand", command],
        input=data, capture_output=True, timeout=20, creationflags=subprocess.CREATE_NO_WINDOW)
    if result.returncode:
        raise RuntimeError("Локальный синтез System.Speech завершился с ошибкой")
    return np.frombuffer(base64.b64decode(result.stdout.strip(), validate=True), dtype="<i2")
