import logging
import unittest
from unittest.mock import patch

from nir.translation import is_name_list, translate_radio_window, translation_quality_ok


class RadioTranslationTest(unittest.TestCase):
    def setUp(self):
        self.log = logging.getLogger("radio-test")
        self.source = [dict(type="speech", text="Boston 1, Halifax 0, Forest Green 2.",
                            start=0, end=4, tts_voice="aidar")]

    def test_names_and_scores(self):
        with patch("nir.translation.edit_structured_timeline") as edit:
            edit.side_effect = lambda _, model, items, *a, **k: [
                dict(items[0], text="Бостон, Галифакс, Форест Грин.")]
            result, stats = translate_radio_window(None, "test", self.source, self.log)
        self.assertEqual(edit.call_args.args[2][0]["text"], "Boston, Halifax, Forest Green")
        self.assertEqual(result[0]["text"], "Бостон 1, Галифакс 0, Форест Грин 2")
        self.assertEqual(result[0]["tts_voice"], "aidar")
        self.assertEqual(stats["rejections"], [])
        self.assertEqual(self.source[0]["text"], "Boston 1, Halifax 0, Forest Green 2.")

    def test_missing_entries_or_inserted_scores_get_rejected(self):
        with patch("nir.translation.edit_structured_timeline") as edit:
            edit.side_effect = [[dict(self.source[0], text=text)] for text in
                                ["Бостон, Форест Грин", "Бостон 3, Галифакс, Форест Грин"]]
            result, stats = translate_radio_window(None, "test", self.source, self.log)
        self.assertIs(result, self.source)
        self.assertEqual(stats["rejections"], ["invalid_name_list"] * 2)

    def test_only_mixed_script_endings_in_lists_are_repaired(self):
        source = [dict(type="speech", text="Dundee 1, Falkirk 0, Dundee United 1.")]
        with patch("nir.translation.edit_structured_timeline") as edit:
            edit.return_value = [dict(source[0], text="Данди, Фалкirk, Данди Юнайтед")]
            result, _ = translate_radio_window(None, "test", source, self.log)
            self.assertEqual(result[0]["text"], "Данди 1, Фалкирк 0, Данди Юнайтед 1")
            edit.return_value = [dict(source[0], text="Данди, Falkirk, Данди Юнайтед")]
            rejected, _ = translate_radio_window(None, "test", source, self.log)
            self.assertIs(rejected, source)

    def test_ordinary_speech_cannot_bypass_language_check(self):
        self.assertFalse(is_name_list("Please call us, I will answer, See you later"))
        self.assertFalse(is_name_list("What, is, this?"))
        translit = "плиз кол ас ай вил ансер"
        self.assertFalse(translation_quality_ok(translit))
        source = [dict(type="speech", text="Please call us, I will answer")]
        with patch("nir.translation.edit_structured_timeline") as edit:
            edit.side_effect = [[dict(source[0], text=translit)], source]
            result, stats = translate_radio_window(None, "test", source, self.log)
        self.assertIs(result, source)
        self.assertEqual(stats["rejections"], ["language_check", "untranslated_speech"])

    def test_retry_excludes_previous_context_and_retains_roles(self):
        source = [dict(type="speech", text="I have", tts_voice="xenia"),
                  dict(type="pause", duration=0.25),
                  dict(type="speech", text="an idea", tts_voice="aidar")]
        target = [dict(source[0], text="У меня"), source[1], dict(source[2], text="есть идея")]
        with patch("nir.translation.edit_structured_timeline") as edit:
            edit.side_effect = [None, target]
            translated, stats = translate_radio_window(None, "test", source, self.log, "context only")
        self.assertIn("context only", edit.call_args_list[0].args[3])
        self.assertNotIn("context only", edit.call_args_list[1].args[3])
        self.assertEqual(stats["rejections"], ["invalid_structure"])
        self.assertEqual(translated, target)


if __name__ == "__main__":
    unittest.main()
