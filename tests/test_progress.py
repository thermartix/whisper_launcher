"""Completion progress must account for silence without hiding failures."""
import importlib.util
import io
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

spec = importlib.util.spec_from_file_location("progress_transcribe", Path(__file__).resolve().parents[1] / "transcribe.py")
transcribe = importlib.util.module_from_spec(spec)
spec.loader.exec_module(transcribe)


class CompletionProgressTests(unittest.TestCase):
    def test_installed_whisper_silence_branch_counts_all_frames(self):
        try:
            import numpy as np
            import torch
            backend = importlib.import_module("whisper.transcribe")
        except ModuleNotFoundError:
            self.skipTest("Run in the standard Whisper environment for backend integration.")
        # Run the installed decoding loop without a model download or neural inference.
        model = SimpleNamespace(
            device=torch.device("cpu"), is_multilingual=True, num_languages=99,
            dims=SimpleNamespace(n_mels=80, n_audio_ctx=1500, n_text_ctx=448),
            decode=lambda mel, options: SimpleNamespace(
                no_speech_prob=1.0, avg_logprob=-2.0, compression_ratio=0.0, tokens=[]),
        )
        output = io.StringIO()
        with patch("sys.stderr", output), transcribe.completed_whisper_progress():
            result = backend.transcribe(model, np.zeros(16000, dtype=np.float32),
                                        language="en", fp16=False, verbose=False)
        self.assertEqual(result["segments"], [])
        self.assertIn("100%", output.getvalue())

    def test_skipped_silence_finishes_at_100_and_restores_backend(self):
        original = object()
        backend = SimpleNamespace(tqdm=original)
        output = io.StringIO()
        with patch.object(transcribe.importlib, "import_module", return_value=backend):
            with transcribe.completed_whisper_progress():
                with backend.tqdm.tqdm(total=100, file=output, mininterval=0) as progress:
                    progress.update(79)
                    # The remaining frames take a silence branch with no update.
        self.assertEqual(progress.n, 100)
        self.assertIn("100%", output.getvalue())
        self.assertIs(backend.tqdm, original)

    def test_failure_and_interruption_preserve_incomplete_progress(self):
        for error in (RuntimeError("decode failed"), KeyboardInterrupt()):
            with self.subTest(error=type(error).__name__):
                original = object()
                backend = SimpleNamespace(tqdm=original)
                output = io.StringIO()
                with patch.object(transcribe.importlib, "import_module", return_value=backend):
                    with self.assertRaises(type(error)), transcribe.completed_whisper_progress():
                        with backend.tqdm.tqdm(total=100, file=output, mininterval=0) as progress:
                            progress.update(79)
                            raise error
                self.assertEqual(progress.n, 79)
                self.assertNotIn("100%", output.getvalue())
                self.assertIs(backend.tqdm, original)


if __name__ == "__main__":
    unittest.main()
