import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import torch
import transformers

if transformers.__version__ != "5.25.1":
    raise unittest.SkipTest("Kimi K2.5 capture uses Transformers 5.25.1.")

from PIL import Image

from kimi_k25_trace import export, input_image, inputs_for, media_inputs, model_for, record, VIDEO_HEIGHT, video_frames


class KimiK25CaptureTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_capture_preserves_upstream_logits(self):
        arguments = inputs_for(input_image(None), "圖")
        model = model_for(17)
        steps, measured = record(model, arguments)
        with torch.inference_mode():
            control = model(**arguments)
        torch.testing.assert_close(measured.logits, control.logits, rtol=0, atol=0)
        self.assertEqual(len(steps), 25)

    def test_video_capture_matches_upstream_and_temporal_average(self):
        arguments = media_inputs(video_frames(None), VIDEO_HEIGHT, "影片", video=True)
        model = model_for(42, frames=3)
        steps, measured = record(model, arguments)
        with torch.inference_mode():
            control = model(**arguments)
            vision = model.model.vision_tower(arguments["pixel_values_videos"], arguments["video_grid_thw"])
        torch.testing.assert_close(measured.logits, control.logits, rtol=0, atol=0)
        averaged = vision.last_hidden_state.reshape(3, 8, 32).mean(dim=0)
        packed = averaged[[0, 1, 4, 5, 2, 3, 6, 7]].reshape(2, 4, 32)
        torch.testing.assert_close(packed, vision.pooler_output)
        self.assertEqual(len(steps), 27)
        attention = next(step for step in steps if step["id"] == "v1-attn")
        self.assertEqual(attention["shape"], [1, 4, 24, 24])
        self.assertFalse(attention["truncated"])
        self.assertGreater(attention["variants"][0]["values"][0][23], 0)

    def test_custom_clip_uses_first_middle_and_last_frames(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "clip.gif"
            frames = [Image.new("RGB", (24, 12), (red, 0, 0)) for red in (10, 20, 30, 40, 50)]
            frames[0].save(path, save_all=True, append_images=frames[1:], duration=100)
            self.assertEqual([frame[0] for frame in video_frames(path)], [10, 30, 50])

    def test_bundled_fixtures_match_capture(self):
        dist = Path(__file__).resolve().parents[1] / "dist"
        for video in (False, True):
            with self.subTest(video=video):
                fixture = dist / ("kimi_k25-video-pytorch-example.json" if video else "kimi_k25-pytorch-example.json")
                expected = json.loads(fixture.read_text())
                actual = export(expected["inputs"]["source"], expected["runtime"]["seed"], video=video)
                for saved, observed in zip(expected["steps"], actual["steps"], strict=True):
                    torch.testing.assert_close(torch.tensor(saved["values"]), torch.tensor(observed["values"]))
                    self.assertEqual(saved["capture"], observed["capture"])
                    self.assertEqual(saved["shape"], observed["shape"])


if __name__ == "__main__":
    unittest.main()
