# Local engine (Ollama)

`engine = "local"` runs the whole voice loop on your machine: no OpenAI key and
no cloud audio.

```text
pw-record → energy endpointing → whisper.cpp server → Ollama → TTS command → pw-cat
```

The same tools and policy gate apply as in the other engines: deny rules,
spoken confirmation for gated actions, and the muted-by-default microphone.

## Requirements

| Piece | Default | Notes |
| --- | --- | --- |
| Language model | Ollama at `http://127.0.0.1:11434/v1` | Pick a model that supports tool calling |
| Speech to text | whisper.cpp `whisper-server` at `http://127.0.0.1:8080/inference` | Any server accepting a multipart `file` and returning `{"text": ...}` works |
| Text to speech | `piper --output-raw` | Must read text on stdin and write raw 16-bit mono PCM to stdout |
| Audio | PipeWire (`pw-record`, `pw-cat`) | Same as the other engines |

## Setup

```sh
ollama pull qwen3:8b
whisper-server -m ~/models/ggml-base.en.bin --port 8080   # whisper.cpp
```

```toml
engine = "local"

[local]
model = "qwen3:8b"
tts_command = "piper --model /path/to/voice.onnx --output-raw"
tts_rate = 22050          # must match the voice's sample rate
```

Run `omarchy-voice doctor` to check configuration and whether the servers
answer, then `omarchy-voice run --engine local`. `omarchy-voice say` also uses
the local model while `engine = "local"`.

## Behavior and limits

- Audio is half duplex: the microphone is ignored while a request runs or a
  reply plays, so the assistant cannot hear itself. `barge_in` does not apply.
- Utterances end after `silence_seconds` of quiet. Raise `speech_level` in
  noisy rooms; lower it if quiet speech is missed.
- Replies are spoken after the model finishes each message, so latency depends
  on your hardware. Smaller models are faster but call tools less reliably.
- `base_url` and `stt_url` must be HTTPS or loopback HTTP; redirects are refused.
  Pointing them at another machine sends audio and desktop state there.
- Camera inspection and durable task workers keep their own provider settings
  (see [OMA Vision](vision.md): Ollama works there with `protocol =
  "chat_completions"` and `base_url = "http://127.0.0.1:11434/v1"`). Task
  workers default to cloud providers.
