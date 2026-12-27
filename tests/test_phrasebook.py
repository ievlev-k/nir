"""Проверка передачи радиофразеологии без загрузки моделей."""

from contextlib import redirect_stderr
import io
import json
import logging
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from nir import llm, pipeline as p
from nir.phrasebook import (MAX_PHRASEBOOK_BYTES, MAX_PHRASEBOOK_CHARS,
                            MAX_PHRASEBOOK_PHRASES, load_phrasebook)


LOG = logging.getLogger("phrasebook-tests")
LOG.addHandler(logging.NullHandler())


class PhrasebookTests(unittest.TestCase):
    def test_cli_loads_utf8_and_ignores_comments_and_duplicates(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "phrases.txt"
            path.write_text("# Пример\n Принял.\n\nОжидайте ответа.\nПринял.\n",
                            encoding="utf-8-sig")
            args = p.build_arg_parser().parse_args(["unused.wav", "--phrasebook", str(path)])
        self.assertEqual(args.phrasebook, ("Принял.", "Ожидайте ответа."))

    def test_invalid_and_overlong_inputs_are_rejected(self):
        cases = (
            b"# Comment only\n",
            b"\xff",
            b" " * (MAX_PHRASEBOOK_BYTES + 1),
            ("a" * (MAX_PHRASEBOOK_CHARS + 1)).encode(),
            "\n".join(str(i) for i in range(MAX_PHRASEBOOK_PHRASES + 1)).encode(),
        )
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "phrases.txt"
            for raw in cases:
                path.write_bytes(raw)
                with self.assertRaises(ValueError):
                    load_phrasebook(path)
            with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                p.build_arg_parser().parse_args(["unused.wav", "--phrasebook", str(path)])

    def test_whisper_receives_prompt_only_when_enabled(self):
        args = p.build_arg_parser().parse_args(["unused.wav"])
        transcribe = Mock(return_value=([], SimpleNamespace(language="ru", language_probability=.9)))
        model = SimpleNamespace(transcribe=transcribe)
        with patch.dict(sys.modules, {"faster_whisper": SimpleNamespace(WhisperModel=Mock(return_value=model))}):
            p.transcribe_audio(args, LOG)
            self.assertNotIn("initial_prompt", transcribe.call_args.kwargs)
            args.phrasebook = ("Принял.", "Ожидайте ответа.")
            p.transcribe_audio(args, LOG)
        p.collect_nbest(model, args.audio, [], 2, 2.5, -.8, .4, LOG,
                        phrasebook=args.phrasebook)
        for call in transcribe.call_args_list[1:]:
            self.assertEqual(call.kwargs["initial_prompt"], "Принял.\nОжидайте ответа.")

    def test_restore_uses_context_in_text_and_json_modes(self):
        source = [dict(type="speech", text="[...] сообщение", start=0., end=2., block_id="b0000")]
        marks = dict(pre_deduped=source, lost_fragments_detected=0, unclear_words_detected=1)
        args = p.build_arg_parser().parse_args(["unused.wav", "--no-verify"])
        args.keep_intermediate = False
        args.phrasebook = ("Принял сообщение.",)
        responses = {
            False: p.RESTORE_MARKER + "\nПринял сообщение.",
            True: json.dumps({"blocks": [dict(id="b0000", type="speech", text="Принял сообщение.")]}),
        }
        for structured, response in responses.items():
            args.structured_llm = structured
            with self.subTest(structured=structured), \
                    patch.object(llm, "chat", return_value=response) as chat:
                result = p.restore_content(args, None, SimpleNamespace(language="ru"), marks, "test", "", LOG)
            self.assertIn('["Принял сообщение."]', chat.call_args.kwargs["user"])
            self.assertEqual(result["restored"][0]["text"], "Принял сообщение.")

    def test_gap_hint_does_not_authorize_new_numeric_tokens(self):
        timeline = [dict(type="speech", text="Принял передачу."), dict(type="lost", duration=2.),
                    dict(type="speech", text="Ожидайте ответа.")]
        phrase = "Борт AB-123, курс 270."
        with patch.object(llm, "chat", return_value=p.GAP_FILL_MARKER + "\n" + phrase) as chat:
            restored, filled = p.restore_gaps_with_llm(None, "model", timeline, "", LOG,
                                                       phrasebook=(phrase,))
        self.assertIn(phrase, chat.call_args.kwargs["user"])
        self.assertEqual((restored, filled), (timeline, 0))


if __name__ == "__main__":
    unittest.main()
