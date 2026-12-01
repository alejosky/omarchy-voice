"""The local engine: speech in, speech out, nothing leaves the machine.

    pw-record ──▶ energy endpointing ──▶ whisper.cpp server (speech to text)
                                              │
                                              ▼
                       Ollama / OpenAI-compatible chat, with tools
                                              │
                      policy gate ◀───────────┤
                                              ▼
                     TTS command (raw PCM16) ──▶ pw-cat

It runs the same tools through `tools.Executor`, so the deny/confirm policy
applies exactly as in the other engines. Audio is half duplex: the microphone
is ignored while a request is running or a reply is playing, because without
echo cancellation the assistant would hear and obey its own voice.
"""

from __future__ import annotations

import asyncio
import collections
import contextlib
import io
import json
import os
import re
import shlex
import shutil
import time
import urllib.error
import urllib.request
import uuid
import wave
from urllib.parse import urlsplit

from . import capabilities
from .config import Config
from .feedback import Feedback
from .persona import PERSONA
from .planner import to_chat_tools
from .realtime import (ECHO_TAIL_SECONDS, GATE_TOOLS, REALTIME_PERSONA, Speaker,
                       _run_until_done, default_source, frame_level)
from .session import ControlServer, _matches
from .tools import Executor, tools_for

FRAME_SECONDS = 0.02
PREROLL_SECONDS = 0.3
MIN_SPEECH_SECONDS = 0.25
MAX_RESPONSE_BYTES = 4_000_000
LOOPBACK = {"localhost", "127.0.0.1", "::1"}
_THINK = re.compile(r"<think>.*?(?:</think>|$)", re.S | re.I)
# whisper.cpp reports silence and noise as bracketed tags, e.g. [BLANK_AUDIO].
_NOISE = re.compile(r"^\s*[\[(*][^\])*]*[\])*]\s*$")


class LocalUnavailable(RuntimeError):
    """Something the local engine needs is missing."""


def validate_url(name: str, value: str) -> None:
    url = urlsplit(value)
    local_http = url.scheme == "http" and url.hostname in LOOPBACK
    if (not url.hostname or url.username or url.password or url.query or url.fragment
            or any(c.isspace() for c in value) or not (url.scheme == "https" or local_http)):
        raise ValueError(f"local.{name} must be HTTPS or loopback HTTP, without "
                         "credentials, query or fragment")


def config_problems(config: Config) -> list[str]:
    problems = []
    for name in ("base_url", "stt_url"):
        try:
            validate_url(name, getattr(config, f"local_{name}"))
        except ValueError as exc:
            problems.append(str(exc))
    if not config.local_model:
        problems.append("local.model is empty")
    if config.local_api_key_env and not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", config.local_api_key_env):
        problems.append("local.api_key_env must name an environment variable")
    try:
        tts = shlex.split(config.local_tts_command)
    except ValueError:
        tts = []
    if not tts:
        problems.append("local.tts_command is empty or malformed")
    elif not shutil.which(tts[0]):
        problems.append(f"{tts[0]} is missing (install it, or set local.tts_command)")
    for tool in ("pw-record", "pw-cat"):
        if not shutil.which(tool):
            problems.append(f"{tool} is missing (install pipewire-audio)")
    if not 8000 <= config.local_sample_rate <= 48000:
        problems.append("local.sample_rate must be between 8000 and 48000")
    return problems


def reachability(config: Config) -> list[str]:
    """Which local servers are not answering. Informational: they may start later."""
    down = []
    for label, url in (("LLM server", config.local_base_url.rstrip("/") + "/models"),
                       ("speech-to-text server", config.local_stt_url)):
        try:
            _open(urllib.request.Request(url), 3)
        except urllib.error.HTTPError:
            pass  # it answered; the method or path just was not what we sent
        except (OSError, ValueError):
            down.append(f"{label} is not reachable at {url}")
    return down


# --- HTTP -------------------------------------------------------------------

class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        return None


def _open(request: urllib.request.Request, timeout: float) -> bytes:
    with urllib.request.build_opener(_NoRedirect).open(request, timeout=timeout) as response:
        data = response.read(MAX_RESPONSE_BYTES + 1)
    if len(data) > MAX_RESPONSE_BYTES:
        raise LocalUnavailable("server response exceeded its size limit")
    return data


def wav_bytes(pcm: bytes, rate: int) -> bytes:
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(rate)
        wav.writeframes(pcm)
    return buffer.getvalue()


def transcribe(config: Config, pcm: bytes) -> str:
    boundary = uuid.uuid4().hex
    fields = {"response_format": "json", "temperature": "0.0"}
    if config.local_stt_model:
        fields["model"] = config.local_stt_model
    body = b"".join(
        f'--{boundary}\r\nContent-Disposition: form-data; name="{k}"\r\n\r\n{v}\r\n'.encode()
        for k, v in fields.items())
    body += (f'--{boundary}\r\nContent-Disposition: form-data; name="file"; '
             'filename="speech.wav"\r\nContent-Type: audio/wav\r\n\r\n').encode()
    body += wav_bytes(pcm, config.local_sample_rate) + f"\r\n--{boundary}--\r\n".encode()
    request = urllib.request.Request(
        config.local_stt_url, body,
        {"Content-Type": f"multipart/form-data; boundary={boundary}"})
    try:
        text = json.loads(_open(request, config.local_timeout_seconds)).get("text", "")
    except urllib.error.HTTPError as exc:
        raise LocalUnavailable(f"speech-to-text server returned HTTP {exc.code}") from None
    except (OSError, ValueError) as exc:
        raise LocalUnavailable(f"speech-to-text failed: {type(exc).__name__}") from None
    text = " ".join(str(text).split())
    return "" if _NOISE.match(text) else text


def chat(config: Config, messages: list[dict], tools: list[dict]) -> dict:
    headers = {"Content-Type": "application/json"}
    if config.local_api_key_env:
        key = os.environ.get(config.local_api_key_env)
        if not key:
            raise LocalUnavailable(f"{config.local_api_key_env} is not set")
        headers["Authorization"] = "Bearer " + key
    body = json.dumps({"model": config.local_model, "messages": messages,
                       "tools": tools, "tool_choice": "auto"}).encode()
    request = urllib.request.Request(
        config.local_base_url.rstrip("/") + "/chat/completions", body, headers)
    try:
        return json.loads(_open(request, config.local_timeout_seconds))
    except urllib.error.HTTPError as exc:
        # The body can echo prompts and desktop state; report only the status.
        hint = " (is the model pulled, and does it support tools?)" if exc.code in (400, 404) else ""
        raise LocalUnavailable(f"language model server returned HTTP {exc.code}{hint}") from None
    except (OSError, ValueError) as exc:
        raise LocalUnavailable(f"language model request failed: {type(exc).__name__}") from None


def clean_reply(text: str) -> str:
    return _THINK.sub("", text or "").strip()


def trim_history(history: list[dict], limit: int) -> list[dict]:
    """Keep the newest messages, starting on a user turn so no tool result is orphaned."""
    if len(history) <= limit:
        return history
    history = history[-limit:]
    while history and history[0].get("role") != "user":
        history = history[1:]
    return history


# --- engine -----------------------------------------------------------------

class LocalSession:
    def __init__(self, config: Config):
        self.config = config
        self.feedback = Feedback(config)
        self.executor = Executor(config, on_action=self._on_action)
        self.speaker = Speaker(config.local_tts_rate)
        self.active = False  # always starts muted; only the toggle opens the microphone
        self.loop: asyncio.AbstractEventLoop | None = None
        self._active_event = asyncio.Event()
        self._stop = asyncio.Event()
        self._queue: asyncio.Queue[str | None] = asyncio.Queue()
        self._mic: asyncio.subprocess.Process | None = None
        self._busy = False
        self._history: list[dict] = []
        self._tools = to_chat_tools(tools_for(config)) + [
            {"type": "function", "function": {
                "name": g["name"], "description": g["description"], "parameters": g["parameters"]}}
            for g in GATE_TOOLS]
        self._user_turn_since_hold = False
        self._user_quit = False
        self._exit_code = 0

    def _on_action(self, name: str, description: str) -> None:
        self.feedback.state("acting", description)
        self.feedback.log(f"action  {description}")

    # -- control ------------------------------------------------------------
    def _control(self, command: str) -> str:
        if self.loop is None:
            return "not ready"
        verb, _, rest = command.partition(" ")
        if verb == "quit":
            self._user_quit = True
            self.loop.call_soon_threadsafe(self._stop.set)
            return "stopping"
        handlers = {
            "toggle": lambda: self._set_active(not self.active),
            "start": lambda: self._set_active(True),
            "stop": lambda: self._set_active(False),
            "say": lambda: self._inject(rest),
            "confirm": self._local_confirm,
            "cancel": self._local_cancel,
        }
        if verb not in handlers:
            return f"unknown command {verb!r}"
        future = asyncio.run_coroutine_threadsafe(handlers[verb](), self.loop)
        try:
            return future.result(timeout=10)
        except Exception as exc:
            return f"error: {type(exc).__name__}: {exc}"

    async def _set_active(self, active: bool) -> str:
        self.active = active
        if active:
            self._active_event.set()
        else:
            self._active_event.clear()
            await self._kill_mic()
            await self.speaker.interrupt()
            await asyncio.to_thread(self.executor.vision.stop_owned)
        self.feedback.state("listening" if active else "idle")
        self.feedback.notify("Listening" if active else "Sleeping")
        self.feedback.log(f"gate    {'listening' if active else 'muted'}")
        return "listening" if active else "idle"

    async def _inject(self, text: str) -> str:
        text = text.strip()
        if not text:
            return "nothing to say"
        self.feedback.log(f"typed   {text!r}")
        self._queue.put_nowait(text)
        return "sent"

    async def _local_confirm(self) -> str:
        if not self.executor.pending:
            return "nothing to confirm"
        held = self.executor.describe(*self.executor.pending)
        self.feedback.log(f"confirm local release: {held}")
        result = await asyncio.to_thread(self.executor.run_pending)
        self._settle()
        return result.as_tool_result()

    async def _local_cancel(self) -> str:
        held = self.executor.drop_pending()
        if held is None:
            return "nothing to cancel"
        self.feedback.log(f"cancel  {held}")
        self._settle()
        return f"Cancelled: {held}. It was not run."

    def _settle(self) -> None:
        if self.executor.pending:
            held = self.executor.describe(*self.executor.pending)
            self.feedback.state("confirm", held)
            self.feedback.notify("Waiting for confirmation", held, urgency="normal")
        else:
            self.feedback.state("listening" if self.active else "idle")

    # -- microphone ---------------------------------------------------------
    async def _mic_loop(self) -> None:
        cfg = self.config
        frame_bytes = int(cfg.local_sample_rate * FRAME_SECONDS) * 2
        while not self._stop.is_set():
            waiter = asyncio.create_task(self._active_event.wait())
            stopper = asyncio.create_task(self._stop.wait())
            _, pending = await asyncio.wait({waiter, stopper}, return_when=asyncio.FIRST_COMPLETED)
            for task in pending:
                task.cancel()
            if self._stop.is_set():
                return
            cmd = ["pw-record", "--rate", str(cfg.local_sample_rate), "--channels", "1",
                   "--format", "s16", "--latency", "20ms"]
            if cfg.device:
                cmd += ["--target", cfg.device]
            try:
                self._mic = await asyncio.create_subprocess_exec(
                    *cmd, "-", stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.DEVNULL)
            except FileNotFoundError:
                self.feedback.log("error   pw-record is missing — install pipewire-audio")
                self._exit_code = 1
                self._stop.set()
                return
            self.feedback.log("mic     capturing")
            try:
                await self._capture(self._mic.stdout, frame_bytes)
            finally:
                await self._kill_mic()
                self.feedback.level(0.0)
                self.feedback.log("mic     stopped")

    async def _capture(self, stdout, frame_bytes: int) -> None:
        cfg = self.config
        preroll: collections.deque[bytes] = collections.deque(
            maxlen=max(1, int(PREROLL_SECONDS / FRAME_SECONDS)))
        speech: list[bytes] = []
        speaking, quiet, loud = False, 0, 0
        max_frames = int(cfg.local_max_utterance_seconds / FRAME_SECONDS)
        end_quiet = max(1, int(cfg.local_silence_seconds / FRAME_SECONDS))
        while self._active_event.is_set() and not self._stop.is_set():
            frame = await _read_frame(stdout, frame_bytes)
            if frame is None:
                if self._active_event.is_set() and not self._stop.is_set():
                    self.feedback.log("error   pw-record ended unexpectedly")
                    self._exit_code = 1
                    self._stop.set()
                return
            # Half duplex: drain the recorder but ignore what it hears while
            # a request runs or a reply plays.
            if self._busy or self.speaker.is_playing(ECHO_TAIL_SECONDS):
                preroll.clear()
                speech.clear()
                speaking, quiet, loud = False, 0, 0
                self.feedback.level(0.0, self.speaker.level_now())
                continue
            level = frame_level(frame)
            self.feedback.level(level, 0.0)
            is_speech = level >= cfg.local_speech_level
            if not speaking:
                preroll.append(frame)
                loud = loud + 1 if is_speech else 0
                if loud >= 3:
                    speaking, quiet = True, 0
                    speech = list(preroll)
                    self.feedback.state("listening")
                continue
            speech.append(frame)
            quiet = 0 if is_speech else quiet + 1
            if quiet >= end_quiet or len(speech) >= max_frames:
                voiced = len(speech) - quiet
                if voiced * FRAME_SECONDS >= MIN_SPEECH_SECONDS:
                    self._busy = True  # claim the turn before the next frame arrives
                    self._queue.put_nowait(b"".join(speech))
                speech, speaking, quiet, loud = [], False, 0, 0
                preroll.clear()

    async def _kill_mic(self) -> None:
        proc, self._mic = self._mic, None
        if proc is None or proc.returncode is not None:
            return
        proc.terminate()
        with contextlib.suppress(asyncio.TimeoutError, ProcessLookupError):
            await asyncio.wait_for(proc.wait(), 2)
        if proc.returncode is None:
            with contextlib.suppress(ProcessLookupError):
                proc.kill()

    # -- turns --------------------------------------------------------------
    async def _worker(self) -> None:
        while not self._stop.is_set():
            item = await self._queue.get()
            if item is None:
                return
            self._busy = True
            try:
                self.feedback.state("thinking")
                if isinstance(item, bytes):
                    text = await asyncio.to_thread(transcribe, self.config, item)
                    if not text:
                        continue
                    self.feedback.log(f"heard   {text!r}")
                else:
                    text = item
                await self._turn(text)
            except LocalUnavailable as exc:
                self.feedback.log(f"error   {exc}")
                self.feedback.state("error", str(exc))
                self.feedback.notify("Voice error", str(exc), urgency="normal")
            except Exception as exc:  # one bad turn must not end the daemon
                self.feedback.log(f"error   {type(exc).__name__}: {exc}")
                self.feedback.state("error", type(exc).__name__)
            finally:
                self._busy = False
                self._settle()

    async def _system_prompt(self) -> str:
        from .tasks import ROUTING
        from .vision import ROUTING as VISION_ROUTING
        manifest, live = await asyncio.gather(
            asyncio.to_thread(capabilities.manifest), asyncio.to_thread(capabilities.live_state))
        return "\n\n".join([
            PERSONA, REALTIME_PERSONA, ROUTING if self.config.tasks_enabled else "",
            VISION_ROUTING if self.config.vision_enabled else "", manifest,
            "# The desktop right now\n\n" + live])

    async def _turn(self, text: str) -> None:
        self._user_turn_since_hold = True
        self._history.append({"role": "user", "content": text})
        self._history = trim_history(self._history, self.config.local_history_messages)
        system = {"role": "system", "content": await self._system_prompt()}
        for round_number in range(self.config.max_turns):
            data = await asyncio.to_thread(chat, self.config, [system, *self._history], self._tools)
            message = ((data.get("choices") or [{}])[0].get("message")) or {}
            said = clean_reply(message.get("content") or "")
            calls = message.get("tool_calls") or []
            entry = {"role": "assistant", "content": said}
            if calls:
                entry["tool_calls"] = calls
            self._history.append(entry)
            if said:
                self.feedback.log(f"reply   {said!r}")
                self.feedback.notify(said)
                await self._speak(said)
            if not calls:
                return
            created_hold = False
            for call in calls:
                output, held = await self._run_call(call, created_hold)
                created_hold = created_hold or held
                self._history.append({"role": "tool", "tool_call_id": call.get("id", ""),
                                      "content": output})
        self.feedback.log(f"guard   stopped after {self.config.max_turns} tool rounds "
                          "with no new user turn")
        self.feedback.notify("OMA stopped", "Too many steps without a new instruction.")

    async def _run_call(self, call: dict, created_hold: bool) -> tuple[str, bool]:
        fn = call.get("function") or {}
        name = fn.get("name", "")
        try:
            args = json.loads(fn.get("arguments") or "{}")
            if not isinstance(args, dict):
                raise ValueError("arguments must be an object")
        except ValueError as exc:
            return f"ERROR: could not parse arguments: {exc}", False
        if name == "confirm_last":
            if created_hold or not self._user_turn_since_hold:
                self.feedback.log("reject  same-batch or no-new-turn confirm_last")
                return ("ERROR: confirmation must come from a new user turn after the action "
                        "was held. Do not call confirm_last in the same response as the "
                        "gated tool."), False
            return await self._confirm(str(args.get("heard_phrase", ""))), False
        if name == "cancel_last":
            held = self.executor.drop_pending()
            if held is None:
                return "Nothing was being held.", False
            self.feedback.log(f"cancel  {held}")
            return f"Cancelled: {held}. It was not run.", False
        result = await asyncio.to_thread(self.executor.call, name, args)
        if self.executor.pending:
            self._user_turn_since_hold = False
            return result.as_tool_result(), True
        return result.as_tool_result(), False

    async def _confirm(self, heard_phrase: str) -> str:
        """The model reports what it heard; this code decides whether that counts."""
        if not self.executor.pending:
            return "ERROR: nothing is waiting for confirmation. Do not call this again."
        held = self.executor.describe(*self.executor.pending)
        if not _matches(heard_phrase, self.config.confirm_words, allow_negation=False):
            self.feedback.log(f"reject  {heard_phrase!r} is not a confirmation of: {held}")
            phrases = ", ".join(f'"{w}"' for w in self.config.confirm_words)
            return (f"ERROR: {heard_phrase!r} is not a confirmation phrase, so {held} is "
                    f"still held. Ask the user to say one of: {phrases}.")
        self.feedback.log(f"confirm {heard_phrase!r} released: {held}")
        result = await asyncio.to_thread(self.executor.run_pending)
        return result.as_tool_result()

    # -- speech -------------------------------------------------------------
    async def _speak(self, text: str) -> None:
        try:
            proc = await asyncio.create_subprocess_exec(
                *shlex.split(self.config.local_tts_command),
                stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.DEVNULL)
        except (OSError, ValueError) as exc:
            self.feedback.log(f"error   TTS could not start: {type(exc).__name__}")
            return
        assert proc.stdin is not None and proc.stdout is not None
        try:
            proc.stdin.write(text.encode() + b"\n")
            await proc.stdin.drain()
            proc.stdin.close()
            while chunk := await proc.stdout.read(4096):
                await self.speaker.write(chunk[:len(chunk) // 2 * 2])
        except (BrokenPipeError, ConnectionResetError):
            pass
        finally:
            if proc.returncode is None:
                with contextlib.suppress(ProcessLookupError):
                    proc.kill()
            await proc.wait()

    # -- main loop ----------------------------------------------------------
    async def run(self) -> int:
        self.loop = asyncio.get_running_loop()
        control = ControlServer(self._control)
        control.start()
        tasks = [asyncio.create_task(self._mic_loop()), asyncio.create_task(self._worker())]
        self.feedback.state("idle")
        self.feedback.log(f"start   engine=local model={self.config.local_model} "
                          f"stt={self.config.local_stt_url} dry_run={self.config.dry_run}")
        self.feedback.log("gate    muted — press SUPER + SHIFT + V to start listening")
        try:
            await self._stop.wait()
        except asyncio.CancelledError:
            pass
        finally:
            self._stop.set()
            self._queue.put_nowait(None)
            for task in tasks:
                task.cancel()
            await self._kill_mic()
            await self.speaker.close()
            await asyncio.to_thread(control.stop)
            self.feedback.state("idle")
        return 0 if self._user_quit else self._exit_code


async def _read_frame(stdout, size: int) -> bytes | None:
    try:
        return await stdout.readexactly(size)
    except asyncio.IncompleteReadError:
        return None


def run(config: Config) -> int:
    problems = config_problems(config)
    if problems:
        for problem in problems:
            print(f"cannot start local engine: {problem}")
        return 1
    if not default_source():
        print("warning: PipeWire reports no audio input; `listen say` still works")
    for note in reachability(config):
        print(f"warning: {note}")
    try:
        return _run_until_done(LocalSession(config))
    except KeyboardInterrupt:
        return 0
