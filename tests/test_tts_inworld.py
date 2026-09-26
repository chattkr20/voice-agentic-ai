"""Unit tests for tts_inworld: no network, no audio hardware (HTTP and sounddevice are faked)."""
from __future__ import annotations

import base64
import io
import json
import os
import subprocess
import sys
import threading
import types
import unittest
import wave
from pathlib import Path
from unittest import mock

import requests

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import tts_inworld  # noqa: E402
from tts_inworld import (  # noqa: E402
    FALLBACK_SPEECH,
    MAX_UNITS,
    STREAM_URL,
    SYNC_URL,
    InworldTTS,
    Speaker,
    TTSAuthError,
    TTSConfig,
    TTSError,
    auth_header,
    build_body,
    chunk_text,
    clean_for_speech,
    iter_stream_audio,
    normalize_api_key,
    pcm_duration,
    pcm_to_wav,
    speakable_text,
    utf16_len,
)

KEY = base64.b64encode(b"key-id:secret").decode()


def stream_line(audio: bytes) -> bytes:
    return json.dumps({"result": {"audioContent": base64.b64encode(audio).decode()}}).encode()


class FakeResponse:
    def __init__(self, status=200, lines=(), payload=None, text=""):
        self.status_code = status
        self._lines = list(lines)
        self._payload = payload
        self.text = text
        self.reason = "reason"
        self.closed = False
        self.raw = types.SimpleNamespace()
        self.iter_lines_kwargs = None

    def iter_lines(self, **kwargs):
        self.iter_lines_kwargs = kwargs
        for line in self._lines:
            if isinstance(line, Exception):
                raise line
            yield line

    def json(self):
        if self._payload is None:
            raise ValueError("not json")
        return self._payload

    def close(self):
        self.closed = True


def make_client(responses, **config):
    session = requests.Session()
    session.post = mock.Mock(side_effect=responses)
    return InworldTTS(TTSConfig(api_key=KEY, **config), session=session), session.post


class CleanForSpeechTests(unittest.TestCase):
    def test_plain_sentence_unchanged(self):
        text = "Alice Johnson is taught by Dr. Smith in CS498."
        self.assertEqual(clean_for_speech(text), text)

    def test_markdown_emphasis_unwrapped(self):
        self.assertEqual(
            clean_for_speech("**Alice** has a *very* high GPA of __3.9__ ~~not~~."),
            "Alice has a very high GPA of 3.9 not.",
        )

    def test_brackets_become_parentheses(self):
        self.assertEqual(clean_for_speech("Bob [senior] is enrolled."), "Bob (senior) is enrolled.")

    def test_markdown_link_keeps_label(self):
        self.assertEqual(clean_for_speech("See [the catalog](http://x.org/c)."), "See the catalog.")

    def test_ssml_like_tags_stripped(self):
        self.assertEqual(
            clean_for_speech('Hello <break time="1s"/> there <b>Bob</b>.'), "Hello there Bob."
        )

    def test_comparisons_are_spoken_not_stripped(self):
        self.assertEqual(
            clean_for_speech("Students with GPA <3.0 or >= 3.8."),
            "Students with GPA less than 3.0 or greater than or equal to 3.8.",
        )

    def test_emails_and_underscores_preserved(self):
        text = "Contact alice_johnson@example.com or first__last@uni.edu about my_course_id."
        self.assertEqual(clean_for_speech(text), text)

    def test_bracketed_email_kept(self):
        self.assertEqual(clean_for_speech("Email <bob@x.com> now."), "Email bob@x.com now.")

    def test_table_becomes_sentences(self):
        table = "| Name | GPA |\n|---|---|\n| Alice | 3.7 |\n| Bob | 3.2 |"
        self.assertEqual(clean_for_speech(table), "Name, GPA. Alice, 3.7. Bob, 3.2.")

    def test_headings_bullets_and_code(self):
        text = "# Results\n- Alice\n- Bob\n```sql\nSELECT 1\n```\nUse `SELECT`."
        self.assertEqual(clean_for_speech(text), "Results. Alice. Bob. Use SELECT.")

    def test_urls_and_emoji(self):
        self.assertEqual(
            clean_for_speech("Great job 🎉👍🏽! Details at https://lms.example.com/x."),
            "Great job! Details at link.",
        )

    def test_degree_sign_kept(self):
        self.assertEqual(clean_for_speech("It is 20° outside."), "It is 20° outside.")


class SpeakableTextTests(unittest.TestCase):
    def test_error_answers_become_apology(self):
        for answer in (
            "Error: 503 UNAVAILABLE",
            "Error generating SQL: quota exceeded",
            "LMS Error: boom",
            "  error: lowercase",
        ):
            with self.subTest(answer=answer):
                self.assertEqual(speakable_text(answer), FALLBACK_SPEECH)

    def test_empty_or_symbol_only_becomes_apology(self):
        for answer in (None, "", "   ", "***", "🎉"):
            with self.subTest(answer=answer):
                self.assertEqual(speakable_text(answer), FALLBACK_SPEECH)

    def test_word_error_inside_normal_answer_is_spoken(self):
        answer = "Error rates in CS101 are not tracked, but Alice's GPA is 3.7."
        self.assertEqual(speakable_text(answer), answer)


class ChunkTextTests(unittest.TestCase):
    def test_utf16_len_counts_surrogates(self):
        self.assertEqual(utf16_len("abc"), 3)
        self.assertEqual(utf16_len("😀"), 2)
        self.assertEqual(utf16_len("é"), 1)

    def test_short_text_is_one_chunk(self):
        self.assertEqual(chunk_text("  One sentence.  "), ["One sentence."])
        self.assertEqual(chunk_text(""), [])

    def test_splits_on_sentence_boundaries(self):
        sentences = [f"Sentence number {i} is here." for i in range(10)]
        chunks = chunk_text(" ".join(sentences), max_units=60)
        self.assertTrue(all(utf16_len(c) <= 60 for c in chunks))
        self.assertTrue(all(c.endswith(".") for c in chunks))
        self.assertEqual(" ".join(chunks), " ".join(sentences))

    def test_default_limit_is_1500_units(self):
        text = " ".join(["This is a reasonably long sentence about course enrollments."] * 80)
        chunks = chunk_text(text)
        self.assertEqual(MAX_UNITS, 1500)
        self.assertGreater(len(chunks), 1)
        self.assertTrue(all(utf16_len(c) <= 1500 for c in chunks))
        self.assertEqual(" ".join(chunks), text)

    def test_long_sentence_falls_back_to_words(self):
        text = " ".join(["word"] * 100)  # no sentence breaks
        chunks = chunk_text(text, max_units=50)
        self.assertTrue(all(utf16_len(c) <= 50 for c in chunks))
        self.assertEqual(" ".join(chunks), text)

    def test_giant_word_is_hard_split_without_cutting_surrogates(self):
        chunks = chunk_text("😀" * 1000, max_units=1500)  # 2,000 UTF-16 units, one "word"
        self.assertEqual(len(chunks), 2)
        self.assertTrue(all(utf16_len(c) <= 1500 for c in chunks))
        self.assertEqual("".join(chunks), "😀" * 1000)

    def test_emoji_counted_as_two_units_when_packing(self):
        sentence = "😀" * 20 + "."  # 41 units
        chunks = chunk_text(" ".join([sentence] * 3), max_units=90)
        self.assertEqual(len(chunks), 2)
        self.assertTrue(all(utf16_len(c) <= 90 for c in chunks))


class ApiKeyTests(unittest.TestCase):
    def test_base64_key_passes_through(self):
        self.assertEqual(normalize_api_key(KEY), KEY)
        self.assertEqual(auth_header(KEY), f"Basic {KEY}")

    def test_quotes_whitespace_and_basic_prefix_stripped(self):
        for raw in (f'  "{KEY}"\n', f"'{KEY}'", f"Basic {KEY}", f"basic   {KEY}", f'"Basic {KEY}"'):
            with self.subTest(raw=raw):
                self.assertEqual(normalize_api_key(raw), KEY)

    def test_raw_id_secret_is_encoded_once(self):
        self.assertEqual(normalize_api_key("key-id:secret"), KEY)
        self.assertEqual(normalize_api_key(" Basic key-id:secret "), KEY)

    def test_empty_key_is_none(self):
        for raw in (None, "", "   ", '""', "Basic "):
            with self.subTest(raw=raw):
                self.assertIsNone(normalize_api_key(raw))


class ConfigTests(unittest.TestCase):
    def test_defaults(self):
        with mock.patch.dict(os.environ, {}, clear=True):
            config = TTSConfig.from_env()
        self.assertIsNone(config.api_key)
        self.assertFalse(config.available)
        self.assertEqual(
            (config.voice_id, config.model_id, config.sample_rate, config.speaking_rate),
            ("Ashley", "inworld-tts-2", 24000, 1.0),
        )
        self.assertEqual(config.normalization, "ON")
        self.assertIsNone(config.output_device)

    def test_env_values(self):
        env = {
            "INWORLD_API_KEY": f'"{KEY}"',
            "INWORLD_TTS_VOICE": "Dennis",
            "INWORLD_TTS_MODEL": "inworld-tts-2-flash",
            "INWORLD_TTS_SAMPLE_RATE": "48000",
            "INWORLD_TTS_SPEAKING_RATE": "1.2",
            "INWORLD_TTS_NORMALIZATION": "off",
            "INWORLD_TTS_OUTPUT_DEVICE": "pulse",
        }
        with mock.patch.dict(os.environ, env, clear=True):
            config = TTSConfig.from_env()
        self.assertTrue(config.available)
        self.assertEqual(config.api_key, KEY)
        self.assertEqual(
            (config.voice_id, config.model_id, config.sample_rate, config.speaking_rate),
            ("Dennis", "inworld-tts-2-flash", 48000, 1.2),
        )
        self.assertEqual(config.normalization, "OFF")
        self.assertEqual(config.output_device, "pulse")

    def test_kill_switch(self):
        for value in ("0", "false", "No", "off"):
            with self.subTest(value=value):
                env = {"INWORLD_API_KEY": KEY, "INWORLD_TTS_ENABLED": value}
                with mock.patch.dict(os.environ, env, clear=True):
                    self.assertFalse(TTSConfig.from_env().available)
        env = {"INWORLD_API_KEY": KEY, "INWORLD_TTS_ENABLED": "1"}
        with mock.patch.dict(os.environ, env, clear=True):
            self.assertTrue(TTSConfig.from_env().available)

    def test_overrides_win_unless_none_and_values_are_clamped(self):
        env = {"INWORLD_TTS_VOICE": "Dennis", "INWORLD_TTS_SPEAKING_RATE": "9"}
        with mock.patch.dict(os.environ, env, clear=True):
            config = TTSConfig.from_env(voice_id=None, model_id="inworld-tts-2-flash")
            self.assertEqual(config.voice_id, "Dennis")
            self.assertEqual(config.model_id, "inworld-tts-2-flash")
            self.assertEqual(config.speaking_rate, 1.5)
            self.assertEqual(TTSConfig.from_env(speaking_rate=0.1).speaking_rate, 0.5)
            self.assertEqual(TTSConfig.from_env(sample_rate=96000).sample_rate, 48000)

    def test_bad_numbers_fall_back_and_device_index_parsed(self):
        env = {
            "INWORLD_TTS_SAMPLE_RATE": "fast",
            "INWORLD_TTS_SPEAKING_RATE": "",
            "INWORLD_TTS_OUTPUT_DEVICE": "3",
            "INWORLD_TTS_NORMALIZATION": "auto",
        }
        with mock.patch.dict(os.environ, env, clear=True):
            config = TTSConfig.from_env()
        self.assertEqual((config.sample_rate, config.speaking_rate), (24000, 1.0))
        self.assertEqual(config.output_device, 3)
        self.assertIsNone(config.normalization)

    def test_key_not_in_repr(self):
        self.assertNotIn(KEY, repr(TTSConfig(api_key=KEY)))


class RequestBodyTests(unittest.TestCase):
    def test_body_shape(self):
        config = TTSConfig(api_key=KEY, voice_id="Ashley", model_id="inworld-tts-2", speaking_rate=1.2)
        body = build_body("Hello.", config)
        self.assertEqual(
            body,
            {
                "text": "Hello.",
                "voiceId": "Ashley",
                "modelId": "inworld-tts-2",
                "audioConfig": {
                    "audioEncoding": "PCM",
                    "sampleRateHertz": 24000,
                    "speakingRate": 1.2,
                },
                "applyTextNormalization": "ON",
            },
        )
        self.assertNotIn("speakingRate", {k for k in body if k != "audioConfig"})

    def test_sample_rate_override_and_unspecified_normalization(self):
        body = build_body("Hi", TTSConfig(api_key=KEY, normalization=None), sample_rate=44100)
        self.assertEqual(body["audioConfig"]["sampleRateHertz"], 44100)
        self.assertNotIn("applyTextNormalization", body)

    def test_session_headers(self):
        client, _ = make_client([])
        self.assertEqual(client._session.headers["Authorization"], f"Basic {KEY}")
        self.assertEqual(client._session.headers["Content-Type"], "application/json")

    def test_client_requires_key(self):
        with self.assertRaises(TTSError):
            InworldTTS(TTSConfig(api_key=None))


class StreamParsingTests(unittest.TestCase):
    def test_decodes_lines_and_skips_blank_and_usage_only(self):
        lines = [
            stream_line(b"\x01\x02"),
            b"",
            b"   ",
            json.dumps({"result": {"usage": {"processedCharactersCount": 5}}}).encode(),
            stream_line(b"\x03\x04").decode(),  # str lines work too
        ]
        self.assertEqual(list(iter_stream_audio(lines)), [b"\x01\x02", b"\x03\x04"])

    def test_odd_byte_carry(self):
        lines = [stream_line(b"\x01\x02\x03"), stream_line(b"\x04\x05"), stream_line(b"\x06")]
        out = list(iter_stream_audio(lines))
        self.assertEqual(out, [b"\x01\x02", b"\x03\x04", b"\x05\x06"])
        self.assertTrue(all(len(chunk) % 2 == 0 for chunk in out))

    def test_trailing_odd_byte_dropped(self):
        self.assertEqual(list(iter_stream_audio([stream_line(b"\x01\x02\x03")])), [b"\x01\x02"])

    def test_in_stream_error_after_audio(self):
        lines = [stream_line(b"\x01\x02"), b'{"error":{"code":3,"message":"Invalid request"}}']
        gen = iter_stream_audio(lines)
        self.assertEqual(next(gen), b"\x01\x02")  # audio before the error is kept
        with self.assertRaisesRegex(TTSError, "Invalid request"):
            next(gen)

    def test_malformed_line(self):
        with self.assertRaises(TTSError):
            list(iter_stream_audio([b"not json"]))

    def test_cancel_stops_iteration(self):
        cancel = threading.Event()
        cancel.set()
        self.assertEqual(list(iter_stream_audio([stream_line(b"\x01\x02")], cancel)), [])


@mock.patch("tts_inworld.time.sleep")
class StreamPcmTests(unittest.TestCase):
    def test_streams_audio_and_posts_body(self, sleep):
        response = FakeResponse(lines=[stream_line(b"\x01\x02"), stream_line(b"\x03\x04")])
        client, post = make_client([response])
        self.assertEqual(list(client.stream_pcm("Hello there.")), [b"\x01\x02", b"\x03\x04"])
        url = post.call_args.args[0]
        kwargs = post.call_args.kwargs
        self.assertEqual(url, STREAM_URL)
        self.assertTrue(kwargs["stream"])
        self.assertEqual(kwargs["json"]["text"], "Hello there.")
        self.assertEqual(kwargs["json"]["audioConfig"]["audioEncoding"], "PCM")
        self.assertIsNone(response.iter_lines_kwargs["chunk_size"])
        self.assertTrue(response.closed)
        sleep.assert_not_called()

    def test_requested_sample_rate_is_sent(self, sleep):
        client, post = make_client([FakeResponse(lines=[stream_line(b"\x00\x00")])])
        list(client.stream_pcm("Hi.", sample_rate=48000))
        self.assertEqual(post.call_args.kwargs["json"]["audioConfig"]["sampleRateHertz"], 48000)

    def test_retries_once_on_429(self, sleep):
        client, post = make_client([
            FakeResponse(status=429, payload={"code": 8, "message": "busy"}),
            FakeResponse(lines=[stream_line(b"\x01\x02")]),
        ])
        self.assertEqual(list(client.stream_pcm("Hi.")), [b"\x01\x02"])
        self.assertEqual(post.call_count, 2)
        sleep.assert_called_once()

    def test_retries_once_on_connection_error(self, sleep):
        client, post = make_client([
            requests.ConnectionError("down"),
            FakeResponse(lines=[stream_line(b"\x01\x02")]),
        ])
        self.assertEqual(list(client.stream_pcm("Hi.")), [b"\x01\x02"])
        self.assertEqual(post.call_count, 2)

    def test_gives_up_after_one_retry(self, sleep):
        client, post = make_client([
            FakeResponse(status=503, text="unavailable"),
            FakeResponse(status=500, payload={"error": {"message": "internal"}}),
        ])
        with self.assertRaisesRegex(TTSError, "HTTP 500: internal") as ctx:
            list(client.stream_pcm("Hi."))
        self.assertEqual(ctx.exception.status, 500)
        self.assertEqual(post.call_count, 2)

    def test_auth_errors_are_not_retried(self, sleep):
        for status in (401, 402, 403):
            with self.subTest(status=status):
                client, post = make_client([FakeResponse(status=status, payload={"code": 16, "message": "bad key"})])
                with self.assertRaises(TTSAuthError) as ctx:
                    list(client.stream_pcm("Hi."))
                self.assertEqual(ctx.exception.status, status)
                self.assertEqual(post.call_count, 1)
                self.assertNotIn(KEY, str(ctx.exception))

    def test_other_4xx_not_retried(self, sleep):
        client, post = make_client([FakeResponse(status=400, payload={"code": 3, "message": "too long"})])
        with self.assertRaisesRegex(TTSError, "too long"):
            list(client.stream_pcm("Hi."))
        self.assertEqual(post.call_count, 1)

    def test_no_retry_after_audio_played(self, sleep):
        text = "First sentence here. Second sentence here."
        with mock.patch.object(
            tts_inworld, "chunk_text", lambda t: ["First sentence here.", "Second sentence here."]
        ):
            client, post = make_client([
                FakeResponse(lines=[stream_line(b"\x01\x02")]),
                FakeResponse(status=503, text="unavailable"),
                FakeResponse(lines=[stream_line(b"\x03\x04")]),
            ])
            played = []
            with self.assertRaises(TTSError):
                for pcm in client.stream_pcm(text):
                    played.append(pcm)
        self.assertEqual(played, [b"\x01\x02"])
        self.assertEqual(post.call_count, 2)
        sleep.assert_not_called()

    def test_chunks_sent_sequentially(self, sleep):
        long_text = " ".join(["Alice is enrolled in CS101 this term."] * 60)  # > 1,500 units
        chunks = chunk_text(long_text)
        responses = [FakeResponse(lines=[stream_line(b"\x01\x02")]) for _ in chunks]
        client, post = make_client(responses)
        self.assertEqual(len(list(client.stream_pcm(long_text))), len(chunks))
        sent = [c.kwargs["json"]["text"] for c in post.call_args_list]
        self.assertEqual(sent, chunks)
        self.assertTrue(all(utf16_len(t) <= 1500 for t in sent))

    def test_in_stream_error_keeps_played_audio(self, sleep):
        response = FakeResponse(lines=[stream_line(b"\x01\x02"), b'{"error":{"code":8,"message":"limit"}}'])
        client, post = make_client([response])
        played = []
        with self.assertRaisesRegex(TTSError, "limit"):
            for pcm in client.stream_pcm("Hi."):
                played.append(pcm)
        self.assertEqual(played, [b"\x01\x02"])
        self.assertEqual(post.call_count, 1)
        self.assertTrue(response.closed)

    def test_read_error_before_audio_is_retried(self, sleep):
        client, post = make_client([
            FakeResponse(lines=[requests.exceptions.ChunkedEncodingError("reset")]),
            FakeResponse(lines=[stream_line(b"\x01\x02")]),
        ])
        self.assertEqual(list(client.stream_pcm("Hi.")), [b"\x01\x02"])
        self.assertEqual(post.call_count, 2)

    def test_abort_closes_active_response(self, sleep):
        response = FakeResponse(lines=[stream_line(b"\x01\x02"), stream_line(b"\x03\x04")])
        client, _ = make_client([response])
        gen = client.stream_pcm("Hi.")
        next(gen)
        client.abort()
        self.assertTrue(response.closed)
        gen.close()
        client.abort()  # nothing active: no-op

    def test_closing_generator_closes_response(self, sleep):
        response = FakeResponse(lines=[stream_line(b"\x01\x02"), stream_line(b"\x03\x04")])
        client, _ = make_client([response])
        gen = client.stream_pcm("Hi.")
        next(gen)
        gen.close()
        self.assertTrue(response.closed)


@mock.patch("tts_inworld.time.sleep")
class SynthesizeTests(unittest.TestCase):
    def test_non_streaming_request(self, sleep):
        client, post = make_client([FakeResponse(payload={"audioContent": base64.b64encode(b"\x01\x02\x03").decode()})])
        self.assertEqual(client.synthesize_pcm("Hello."), b"\x01\x02")  # odd byte trimmed
        self.assertEqual(post.call_args.args[0], SYNC_URL)
        self.assertFalse(post.call_args.kwargs["stream"])
        self.assertEqual(post.call_args.kwargs["json"]["modelId"], "inworld-tts-2")

    def test_missing_audio_is_an_error(self, sleep):
        client, _ = make_client([FakeResponse(payload={"code": 5, "message": "Voice not found"})])
        with self.assertRaisesRegex(TTSError, "Voice not found"):
            client.synthesize_pcm("Hello.")

    def test_retry_and_auth(self, sleep):
        audio = {"audioContent": base64.b64encode(b"\x01\x02").decode()}
        client, post = make_client([FakeResponse(status=502, text="bad gateway"), FakeResponse(payload=audio)])
        self.assertEqual(client.synthesize_pcm("Hello."), b"\x01\x02")
        self.assertEqual(post.call_count, 2)
        client, post = make_client([FakeResponse(status=401, text="unauthorized")])
        with self.assertRaises(TTSAuthError):
            client.synthesize_pcm("Hello.")
        self.assertEqual(post.call_count, 1)

    def test_synthesize_wav(self, sleep):
        audio = {"audioContent": base64.b64encode(b"\x01\x02" * 10).decode()}
        client, _ = make_client([FakeResponse(payload=audio)])
        with wave.open(io.BytesIO(client.synthesize_wav("Hello.")), "rb") as wav:
            self.assertEqual(wav.getframerate(), 24000)
            self.assertEqual(wav.getnframes(), 10)


class WavTests(unittest.TestCase):
    def test_pcm_to_wav_header(self):
        pcm = b"\x00\x01" * 2400
        data = pcm_to_wav(pcm, 24000)
        self.assertEqual(data[:4], b"RIFF")
        self.assertEqual(data[8:12], b"WAVE")
        with wave.open(io.BytesIO(data), "rb") as wav:
            self.assertEqual(
                (wav.getnchannels(), wav.getsampwidth(), wav.getframerate(), wav.getnframes()),
                (1, 2, 24000, 2400),
            )
            self.assertEqual(wav.readframes(2400), pcm)

    def test_duration(self):
        self.assertAlmostEqual(pcm_duration(b"\x00" * 48000, 24000), 1.0)


class FakeOutputStream:
    def __init__(self, sd, **kwargs):
        self.sd = sd
        self.kwargs = kwargs
        self.writes = []
        self.aborted = self.stopped = self.closed = False
        sd.streams.append(self)

    def start(self):
        pass

    def write(self, data):
        self.writes.append(bytes(data))
        if self.sd.on_write:
            self.sd.on_write(self)

    def abort(self):
        self.aborted = True

    def stop(self):
        self.stopped = True

    def close(self):
        self.closed = True


def fake_sounddevice(accept_rates=(24000,), default_rate=48000.0):
    sd = types.ModuleType("sounddevice")
    sd.streams = []
    sd.on_write = None
    sd.PortAudioError = type("PortAudioError", (Exception,), {})

    def check_output_settings(device=None, channels=None, dtype=None, samplerate=None):
        if samplerate not in accept_rates:
            raise sd.PortAudioError("Invalid sample rate")

    sd.check_output_settings = check_output_settings
    sd.query_devices = lambda device=None, kind=None: {"default_samplerate": default_rate}
    sd.RawOutputStream = lambda **kwargs: FakeOutputStream(sd, **kwargs)
    return sd


class FakeTTS:
    """Stands in for InworldTTS inside Speaker tests."""

    def __init__(self, chunks=(b"\x01\x02" * 2400,), error=None, sample_rate=24000):
        self.config = TTSConfig(api_key=KEY, sample_rate=sample_rate)
        self.chunks = list(chunks)
        self.error = error
        self.calls = []
        self.aborts = 0

    def stream_pcm(self, text, sample_rate=None, cancel=None):
        self.calls.append((text, sample_rate))
        for chunk in self.chunks:
            if cancel is not None and cancel.is_set():
                return
            yield chunk
        if self.error is not None:
            raise self.error

    def abort(self):
        self.aborts += 1


class SpeakerTests(unittest.TestCase):
    def setUp(self):
        self.messages = []

    def speaker(self, tts, sd):
        patcher = mock.patch.dict(sys.modules, {"sounddevice": sd})
        patcher.start()
        self.addCleanup(patcher.stop)
        return Speaker(tts, notify=self.messages.append)

    def test_stop_is_idempotent_and_safe_before_speaking(self):
        speaker = Speaker(None)
        speaker.stop()
        speaker.stop()
        self.assertFalse(speaker.is_speaking)
        self.assertFalse(speaker.speak("Hello"))
        self.assertFalse(speaker.replay())

    def test_speaks_in_slices_and_caches_audio(self):
        sd = fake_sounddevice()
        tts = FakeTTS()
        speaker = self.speaker(tts, sd)
        self.assertTrue(speaker.speak("**Alice** has a 3.7 GPA."))
        self.assertTrue(speaker.wait(5))
        stream = sd.streams[0]
        self.assertEqual(tts.calls, [("Alice has a 3.7 GPA.", 24000)])
        self.assertEqual(stream.kwargs["samplerate"], 24000)
        self.assertEqual(stream.kwargs["dtype"], "int16")
        self.assertEqual(len(stream.writes), 2)  # 0.1 s of audio in 50 ms slices of 2,400 bytes
        self.assertTrue(all(len(w) == 2400 for w in stream.writes))
        self.assertTrue(stream.stopped and stream.closed and not stream.aborted)
        self.assertEqual(speaker.last_pcm, tts.chunks[0])
        self.assertGreater(speaker.finished_at, 0)
        self.assertGreaterEqual(speaker.finished_at, speaker.audio_started_at)

    def test_replay_uses_cache_without_api_call(self):
        sd = fake_sounddevice()
        tts = FakeTTS()
        speaker = self.speaker(tts, sd)
        speaker.speak("Hello.")
        speaker.wait(5)
        self.assertTrue(speaker.replay())
        speaker.wait(5)
        self.assertEqual(len(tts.calls), 1)
        self.assertEqual(b"".join(sd.streams[1].writes), tts.chunks[0])

    def test_error_answer_is_spoken_as_apology(self):
        sd = fake_sounddevice()
        tts = FakeTTS()
        speaker = self.speaker(tts, sd)
        speaker.speak("Error: 500 INTERNAL")
        speaker.wait(5)
        self.assertEqual(tts.calls[0][0], FALLBACK_SPEECH)

    def test_muted_speaker_is_silent(self):
        sd = fake_sounddevice()
        tts = FakeTTS()
        speaker = self.speaker(tts, sd)
        speaker.muted = True
        self.assertFalse(speaker.speak("Hello."))
        self.assertEqual(tts.calls, [])

    def test_stop_interrupts_and_aborts_stream(self):
        sd = fake_sounddevice()
        tts = FakeTTS(chunks=[b"\x01\x02" * 24000] * 5)  # 5 s of audio
        speaker = self.speaker(tts, sd)
        wrote = threading.Event()
        release = threading.Event()

        def on_write(stream):
            wrote.set()
            release.wait(5)

        sd.on_write = on_write
        speaker.speak("Hello.")
        self.assertTrue(wrote.wait(5))
        self.assertTrue(speaker.is_speaking)
        threading.Timer(0.05, release.set).start()
        speaker.stop()
        self.assertFalse(speaker.is_speaking)
        stream = sd.streams[0]
        self.assertTrue(stream.aborted and stream.closed)
        self.assertLess(len(stream.writes), 5 * 20)
        self.assertEqual(speaker.last_pcm, b"")  # incomplete audio is not cached
        self.assertGreaterEqual(tts.aborts, 1)  # stop() also closes the HTTP response
        speaker.stop()  # idempotent

    def test_device_rate_fallback_requests_that_rate(self):
        sd = fake_sounddevice(accept_rates=(48000,), default_rate=48000.0)
        tts = FakeTTS()
        speaker = self.speaker(tts, sd)
        speaker.speak("Hello.")
        speaker.wait(5)
        self.assertEqual(tts.calls[0][1], 48000)
        self.assertEqual(sd.streams[0].kwargs["samplerate"], 48000)
        self.assertTrue(any("48000" in m for m in self.messages))

    def test_auth_error_disables_tts_for_session(self):
        sd = fake_sounddevice()
        tts = FakeTTS(chunks=[], error=TTSAuthError("HTTP 401", 401))
        speaker = self.speaker(tts, sd)
        speaker.speak("Hello.")
        speaker.wait(5)
        self.assertIsNone(speaker.tts)
        self.assertFalse(speaker.speak("Again."))
        self.assertEqual(len([m for m in self.messages if "401" in m]), 1)

    def test_stream_error_keeps_speaker_enabled(self):
        sd = fake_sounddevice()
        tts = FakeTTS(error=TTSError("stream error"))
        speaker = self.speaker(tts, sd)
        speaker.speak("Hello.")
        speaker.wait(5)
        self.assertIs(speaker.tts, tts)
        self.assertEqual(len(sd.streams[0].writes), 2)  # partial audio was played
        self.assertEqual(speaker.last_pcm, b"")
        self.assertTrue(speaker.speak("Again."))
        speaker.wait(5)

    def test_port_audio_error_disables_playback(self):
        sd = fake_sounddevice()

        def broken(**kwargs):
            raise sd.PortAudioError("no device")

        sd.RawOutputStream = broken
        speaker = self.speaker(FakeTTS(), sd)
        speaker.speak("Hello.")
        speaker.wait(5)
        self.assertFalse(speaker.available)
        self.assertFalse(speaker.speak("Again."))
        self.assertTrue(any("WSL2" in m for m in self.messages))

    def test_missing_sounddevice_disables_playback(self):
        speaker = self.speaker(FakeTTS(), None)  # sys.modules[name] = None -> ImportError
        speaker.speak("Hello.")
        speaker.wait(5)
        self.assertFalse(speaker.available)


class LazyImportTests(unittest.TestCase):
    def test_modules_import_without_sounddevice(self):
        code = (
            "import sys; sys.modules['sounddevice'] = None\n"
            "import tts_inworld, voice_commands\n"
            "assert sys.modules['sounddevice'] is None\n"
            "print('ok')\n"
        )
        result = subprocess.run(
            [sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True, timeout=60
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stdout.strip(), "ok")


if __name__ == "__main__":
    unittest.main()
