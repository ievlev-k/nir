"""Контрольный файловый прогон без моделей и сетевого синтеза."""

import json
import logging
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import AsyncMock, Mock, patch

import numpy as np

from nir import audio_io, llm, losses, pipeline, synthesis, timeline


class PipelineRunTests(unittest.TestCase):
    def test_legacy_imports_reference_the_shared_implementations(self):
        self.assertIs(pipeline.decode_audio_to_pcm, audio_io.decode_audio_to_pcm)
        self.assertIs(pipeline.build_timeline, losses.build_timeline)
        self.assertIs(pipeline.ollama_chat, llm.ollama_chat)
        self.assertIs(pipeline.merge_duplicates, timeline.merge_duplicates)
        self.assertIs(pipeline.render_timeline, synthesis.render_timeline)

    def test_file_pipeline_with_and_without_tts(self):
        segments = [
            SimpleNamespace(start=start, end=start + 1, avg_logprob=-0.1,
                            words=[SimpleNamespace(word=word, probability=0.99)])
            for start, word in [(0, "Radio check"), (3, "Ready to receive")]
        ]
        whisper = Mock(return_value=Mock(transcribe=Mock(return_value=(
            segments, SimpleNamespace(language="en", language_probability=0.99, duration=4)
        ))))
        restore = ("###РЕЗУЛЬТАТ###\nRadio check\n[[ПРОПУСК 2.0с]]\n"
                   "Ready to receive\n[[ПАУЗА 5.0с]]")
        translation = ("###ПЕРЕВОД###\nЭто проверка связи\n[[ПРОПУСК 2.0с]]\n"
                       "Мы готовы вас принять\n[[ПРОПУСК 3.0с]]")

        for no_tts in (False, True):
            with self.subTest(no_tts=no_tts), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                source = root / "input.wav"
                source.touch()
                argv = ["pipeline", str(source), "--pause-gap", "1", "--no-warmup",
                        "--no-verify", "--no-gap-fill", "--tts-jobs", "1"]
                if no_tts:
                    argv.append("--no-tts")
                with patch.object(sys, "argv", argv), \
                        patch.dict(sys.modules, faster_whisper=SimpleNamespace(WhisperModel=whisper)), \
                        patch.object(pipeline, "setup_logging", return_value=Mock(spec=logging.Logger)), \
                        patch.object(losses, "make_gap_classifier", return_value=lambda a, b: True), \
                        patch.object(llm, "ollama_chat", side_effect=[restore, translation]) as chat, \
                        patch.object(synthesis, "synth_block_to_file", new_callable=AsyncMock) as synth, \
                        patch.object(synthesis, "decode_mp3_to_pcm",
                                     return_value=np.ones(24000, dtype=np.int16)), \
                        patch.object(synthesis, "encode_pcm_to_mp3") as encode:
                    pipeline.main()
                self.assertEqual(chat.call_count, 2)
                self.assertEqual(
                    (root / "input_translated.txt").read_text(encoding="utf-8").splitlines(),
                    ["Это проверка связи", "[[ПРОПУСК 2.0с]]", "Мы готовы вас принять"],
                )
                report = json.loads((root / "input_report.json").read_text(encoding="utf-8"))
                self.assertEqual(report["lost_fragments_unrecoverable"], 1)
                self.assertEqual(report["invented_pauses_removed"], 2)
                self.assertTrue(report["translation_passed_language_check"])
                self.assertEqual(report["tts_skipped"], no_tts)
                self.assertEqual(report["target_speech_duration_s"], 4 if no_tts else 2)
                if no_tts:
                    self.assertIsNone(report["output_audio"])
                    self.assertIsNone(report["final_speech_duration_s"])
                    synth.assert_not_awaited()
                    encode.assert_not_called()
                else:
                    self.assertEqual(report["final_speech_duration_s"], 2)
                    self.assertEqual([call.args[:3] for call in synth.await_args_list],
                                     [("Это проверка связи", "ru-RU-DmitryNeural", 0),
                                      ("Мы готовы вас принять", "ru-RU-DmitryNeural", 0)])
                    pcm, sample_rate, output = encode.call_args.args
                    self.assertEqual((sample_rate, output), (24000, str(root / "input_ru.mp3")))
                    self.assertEqual(report["output_audio"], output)
                    np.testing.assert_array_equal(pcm, np.repeat([1, 0, 1], [24000, 48000, 24000]))
