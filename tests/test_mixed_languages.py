"""Verify constrained language detection without downloading or running a model."""

import importlib.util
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np


spec = importlib.util.spec_from_file_location("pair_transcribe", Path(__file__).resolve().parents[1] / "transcribe.py")
transcribe = importlib.util.module_from_spec(spec)
spec.loader.exec_module(transcribe)


class PairSettingsTests(unittest.TestCase):
    def test_pair_validation_and_legacy_defaults(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "settings.json"

            def load(**options):
                path.write_text(json.dumps(dict(model="small", language="multilingual", task="transcribe",
                                                output_format="srt", **options)), encoding="utf-8")
                return transcribe.load_settings(path)

            self.assertIsNone(load().get("mixed_languages"))
            self.assertIsNone(load(mixed_languages=None)["mixed_languages"])
            self.assertEqual(load(mixed_languages=["cs", "en"])["mixed_languages"], ["cs", "en"])
            for value in ([], ["cs"], ["cs", "cs"], ["cs", "en", "es"], "cs,en",
                          [None, "en"], [[], "en"], ["xx", "en"], ["CS", "en"]):
                with self.subTest(value=value), self.assertRaisesRegex(ValueError, "two different"):
                    load(mixed_languages=value)


class RestrictedDetectionTests(unittest.TestCase):
    def test_every_chunk_selects_best_allowed_language_and_delegates_inference(self):
        native = Mock()
        native.detect_language.side_effect = [
            [[("<|es|>", .8), ("<|cs|>", .15), ("<|en|>", .05)]],
            [[("<|de|>", .7), ("<|en|>", .2), ("<|cs|>", .1)]],
        ]
        restricted = transcribe.RestrictedLanguageModel(native, ["cs", "en"])
        self.assertEqual(restricted.detect_language("first")[0][0], ("<|cs|>", .15))
        self.assertEqual(restricted.detect_language("second")[0][0], ("<|en|>", .2))
        restricted.generate("encoded", beam_size=5)
        native.generate.assert_called_once_with("encoded", beam_size=5)

    def test_missing_model_language_fails_instead_of_guessing_outside_pair(self):
        native = Mock()
        native.detect_language.return_value = [[("<|en|>", 1.0)]]
        with self.assertRaisesRegex(ValueError, "support both"):
            transcribe.RestrictedLanguageModel(native, ["cs", "en"]).detect_language("chunk")

    def test_public_backend_detector_uses_restricted_native_interface(self):
        from faster_whisper import WhisperModel

        # Use the installed pinned backend's real detection code, with only native inference stubbed.
        model = object.__new__(WhisperModel)
        model.feature_extractor = SimpleNamespace(nb_max_frames=3000)
        model.encode = Mock(return_value="encoded")
        native = Mock()
        native.detect_language.return_value = [[("<|es|>", .8), ("<|en|>", .12), ("<|cs|>", .08)]]
        model.model = transcribe.RestrictedLanguageModel(native, ["cs", "en"])
        language, probability, candidates = model.detect_language(features=np.zeros((80, 3000)))
        self.assertEqual((language, probability), ("en", .12))
        self.assertEqual(candidates, [("en", .12), ("cs", .08)])

    def test_runner_applies_pair_without_changing_clips_or_timestamps(self):
        from faster_whisper import WhisperModel

        segment = SimpleNamespace(start=12.5, end=14.0, text=" Hello")
        for pair in (None, ["cs", "en"]):
            with self.subTest(pair=pair), patch("faster_whisper.WhisperModel", spec=WhisperModel) as factory:
                model = factory.return_value
                native = model.model = Mock()
                model.transcribe.return_value = (iter([segment]), SimpleNamespace(duration=20))
                clips = [12.5, 14.0]
                result = transcribe.run_mixed_model(np.zeros(320000), clips,
                    dict(model="small", task="transcribe", mixed_languages=pair), "cpu", "cache")
                self.assertEqual(result, [segment])
                options = model.transcribe.call_args.kwargs
                self.assertEqual(options["clip_timestamps"], clips)
                self.assertTrue(options["multilingual"])
                if pair:
                    self.assertIsInstance(model.model, transcribe.RestrictedLanguageModel)
                else:
                    self.assertIs(model.model, native)
