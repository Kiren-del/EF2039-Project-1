# Purpose: generate a synthetic Korean "lecture" WAV with Windows text-to-speech (Microsoft Heami
#          voice) so the pipeline can be tested without recording a real lecture.
# Input:   none (the lecture sentences are written below).
# Output:  samples/sample_lecture.wav (16 kHz, 16-bit, mono, ~104 s).
# Author:  Team (shared sample data)
# Usage: powershell -ExecutionPolicy Bypass -File tools/make_sample.ps1 [-Out samples/sample_lecture.wav]
param([string]$Out = "samples/sample_lecture.wav")

Add-Type -AssemblyName System.Speech
$outPath = Join-Path (Get-Location) $Out
New-Item -ItemType Directory -Force (Split-Path $outPath) | Out-Null

$lecture = @(
  "안녕하세요. 오늘은 딥러닝의 기본 개념인 신경망과 역전파에 대해 이야기해 보겠습니다.",
  "신경망은 여러 층의 뉴런으로 구성되어 있고, 각 층은 입력에 가중치를 곱한 뒤 활성화 함수를 통과시킵니다.",
  "학습은 손실 함수를 최소화하는 방향으로 가중치를 조정하는 과정이며, 이때 경사하강법을 사용합니다.",
  "역전파는 출력층에서 계산된 오차를 입력층 방향으로 전달하면서 각 가중치의 기울기를 구하는 알고리즘입니다.",
  "제 경험상 실무에서는 학습률을 너무 크게 잡으면 학습이 발산하고, 너무 작게 잡으면 시간이 오래 걸립니다.",
  "그래서 저는 보통 학습률 스케줄러를 사용해서 처음에는 크게, 나중에는 작게 조정하는 편입니다.",
  "또 하나 중요한 문제는 과적합입니다. 훈련 데이터에는 잘 맞지만 새로운 데이터에서는 성능이 떨어지는 현상이죠.",
  "과적합을 막기 위해 드롭아웃이나 데이터 증강을 쓰는데, 어느 쪽이 더 효과적인지는 아직 논란이 있습니다.",
  "최근에는 트랜스포머 구조와 어텐션 메커니즘이 자연어 처리뿐 아니라 음성 인식에도 널리 쓰이고 있습니다.",
  "예를 들어 Whisper 모델은 트랜스포머 기반의 음성 인식 모델로, 다양한 언어를 지원합니다.",
  "다음 시간에는 GPU를 이용해서 PyTorch로 직접 모델을 학습시켜 보겠습니다. 오늘 수업은 여기까지입니다."
)

$synth = New-Object System.Speech.Synthesis.SpeechSynthesizer
$synth.SelectVoice("Microsoft Heami Desktop")
$format = New-Object System.Speech.AudioFormat.SpeechAudioFormatInfo(16000, [System.Speech.AudioFormat.AudioBitsPerSample]::Sixteen, [System.Speech.AudioFormat.AudioChannel]::Mono)
$synth.SetOutputToWaveFile($outPath, $format)

$prompt = New-Object System.Speech.Synthesis.PromptBuilder
foreach ($sentence in $lecture) {
  $prompt.AppendText($sentence)
  $prompt.AppendBreak([TimeSpan]::FromMilliseconds(700))
}
$synth.Speak($prompt)
$synth.Dispose()
Write-Output "Wrote $outPath"
