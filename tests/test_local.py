"""The local engine: URL boundaries, STT/LLM plumbing and the confirmation gate.

No microphone, model server, or desktop is used; HTTP and audio are faked.
"""

import json
import tempfile
import unittest
import urllib.error
from pathlib import Path
from unittest import mock

from omarchy_voice import feedback, local
from omarchy_voice.config import Config, load


def reply(content="", calls=None):
    message = {"content": content}
    if calls:
        message["tool_calls"] = calls
    return {"choices": [{"message": message}]}


def call(name, arguments, call_id="c1"):
    return {"id": call_id, "function": {"name": name, "arguments": json.dumps(arguments)}}


class HelperTests(unittest.TestCase):
    def test_urls_must_be_https_or_loopback_http(self):
        local.validate_url("base_url", "http://127.0.0.1:11434/v1")
        local.validate_url("base_url", "https://gpu.example.test/v1")
        for bad in ("http://192.168.1.5:11434/v1", "http://" + "name:value" + "@127.0.0.1/v1",
                    "http://127.0.0.1/v1?x=1", "ftp://127.0.0.1/", "http://127.0.0.1/ v1"):
            with self.subTest(url=bad), self.assertRaises(ValueError):
                local.validate_url("base_url", bad)

    def test_config_section_is_prefixed(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "config.toml"
            path.write_text('engine = "local"\n[local]\nmodel = "m"\nstt_url = "http://127.0.0.1:9/x"\n')
            config = load(path)
        self.assertEqual((config.engine, config.local_model, config.local_stt_url),
                         ("local", "m", "http://127.0.0.1:9/x"))
        self.assertEqual(config.unknown_keys, [])

    def test_history_trim_never_starts_on_a_tool_result(self):
        history = [{"role": "user"}, {"role": "assistant"}, {"role": "tool"},
                   {"role": "assistant"}, {"role": "user"}, {"role": "assistant"}]
        self.assertEqual(local.trim_history(history, 4), history[4:])

    def test_reasoning_blocks_are_not_spoken(self):
        self.assertEqual(local.clean_reply("<think>plan</think> Done."), "Done.")
        self.assertEqual(local.clean_reply("<think>unfinished"), "")

    def test_transcribe_drops_silence_tags_and_sends_wav(self):
        seen = {}

        def fake_open(request, timeout):
            seen["body"] = request.data
            return json.dumps({"text": " [BLANK_AUDIO] "}).encode()

        with mock.patch.object(local, "_open", fake_open):
            self.assertEqual(local.transcribe(Config(), b"\0\0" * 1600), "")
        self.assertIn(b"RIFF", seen["body"])

    def test_http_errors_do_not_echo_the_response_body(self):
        error = urllib.error.HTTPError("u", 500, "boom secret", {}, None)
        with mock.patch.object(local, "_open", side_effect=error):
            with self.assertRaises(local.LocalUnavailable) as caught:
                local.chat(Config(), [], [])
        self.assertNotIn("secret", str(caught.exception))


class SessionTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        for name, value in (("LOG_FILE", root / "session.log"), ("STATE_FILE", root / "state.json"),
                            ("STATE_DIR", root), ("RUNTIME_DIR", root)):
            patcher = mock.patch.object(feedback, name, value)
            patcher.start()
            self.addCleanup(patcher.stop)
        for name in ("manifest", "live_state"):
            patcher = mock.patch.object(local.capabilities, name, return_value="")
            patcher.start()
            self.addCleanup(patcher.stop)
        self.session = local.LocalSession(Config(dry_run=True, notify=False))
        self.session.speaker.write = mock.AsyncMock()
        self.spoken = []
        self.session._speak = mock.AsyncMock(side_effect=self.spoken.append)

    async def run_turn(self, text, *responses):
        with mock.patch.object(local, "chat", side_effect=list(responses)):
            await self.session._turn(text)

    async def test_tool_result_goes_back_to_the_model_then_it_speaks(self):
        await self.run_turn("what is open", reply("", [call("hypr_query", {"what": "clients"})]),
                            reply("Nothing much."))
        self.assertEqual(self.spoken, ["Nothing much."])
        self.assertEqual([m["role"] for m in self.session._history],
                         ["user", "assistant", "tool", "assistant"])

    async def test_denied_command_is_refused_locally(self):
        await self.run_turn("wipe it", reply("", [call("run_shell", {"command": "sudo rm -rf /"})]),
                            reply("No."))
        self.assertTrue(self.session._history[2]["content"].startswith("ERROR"))

    async def test_confirmation_must_come_from_a_new_user_turn(self):
        await self.run_turn(
            "reboot", reply("", [call("omarchy_cli", {"command": "reboot"}, "a"),
                                 call("confirm_last", {"heard_phrase": "confirm"}, "b")]),
            reply("Please confirm."))
        self.assertIsNotNone(self.session.executor.pending)
        self.assertIn("new user turn", self.session._history[3]["content"])

    async def test_bad_phrase_keeps_the_hold_and_good_phrase_releases_it(self):
        self.session.executor.call("omarchy_cli", {"command": "reboot"})
        await self.run_turn("they said yes", reply("", [call("confirm_last", {"heard_phrase": "ok"})]),
                            reply("Still waiting."))
        self.assertIsNotNone(self.session.executor.pending)
        await self.run_turn("confirm", reply("", [call("confirm_last", {"heard_phrase": "confirm"})]),
                            reply("Done."))
        self.assertIsNone(self.session.executor.pending)

    async def test_tool_rounds_are_bounded(self):
        self.session.config.max_turns = 2
        looping = reply("", [call("hypr_query", {"what": "clients"})])
        with mock.patch.object(local, "chat", return_value=looping) as chat:
            await self.session._turn("loop")
        self.assertEqual(chat.call_count, 2)
