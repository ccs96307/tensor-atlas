import json
from pathlib import Path
from tempfile import TemporaryDirectory
from PIL import Image
import unittest

import torch
import transformers

if transformers.__version__ != "5.25.1":
    raise unittest.SkipTest("Qwen3-VL capture uses Transformers 5.25.1.")

from image_inputs import pixel_tensor, read_image
from qwen3_vl_trace import arguments_for, export, model_for, read_clip, record, video_arguments


class Qwen3VlCaptureTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_captured_deepstack_and_logits_match_upstream(self):
        rgb = read_image()
        arguments = arguments_for(rgb, "看圖")
        model = model_for(42)
        steps, measured = record(model, arguments)
        with torch.inference_mode():
            control = model(**arguments, output_attentions=True)
            different_image = model(**arguments_for(bytes(len(rgb)), "看圖"))
        torch.testing.assert_close(measured.logits, control.logits, rtol=0, atol=0)
        self.assertFalse(torch.allclose(control.logits[:, -1], different_image.logits[:, -1]))
        self.assertEqual(len(steps), 40)

        observed = {step["id"]: step for step in steps}
        for index, heads in enumerate(control.attentions, 1):
            actual = torch.tensor([head["values"] for head in observed[f"d{index}-attn"]["variants"]])
            torch.testing.assert_close(actual, heads[0], rtol=0, atol=0)
        for index, feature in enumerate(control.image_outputs.deepstack_features, 1):
            step = observed[f"d{index}-inject"]
            after, before, addend = [torch.tensor(view["values"]) for view in step["variants"]]
            torch.testing.assert_close(addend, feature[0][:, :16], rtol=0, atol=0)
            expected = before.clone()
            expected[1:5] += addend
            torch.testing.assert_close(after, expected, rtol=0, atol=0)
        self.assertEqual([axis[:6] for axis in observed["mrope"]["values"]],
                         [[0, 1, 1, 1, 1, 3], [0, 1, 1, 2, 2, 3], [0, 1, 2, 1, 2, 3]])

    def test_packed_input_matches_spatial_neighbors_and_repeats_still_frame(self):
        rgb = read_image()
        image = pixel_tensor(rgb)[0]
        packed = arguments_for(rgb, "")["pixel_values"].view(16, 3, 2, 4, 4)
        for i, patch in enumerate(packed):
            group, offset = divmod(i, 4)
            y = ((group // 2) * 2 + offset // 2) * 4
            x = ((group % 2) * 2 + offset % 2) * 4
            torch.testing.assert_close(patch[:, 0], image[:, y:y + 4, x:x + 4], rtol=0, atol=0)
            torch.testing.assert_close(patch[:, 1], patch[:, 0], rtol=0, atol=0)

    def test_video_prefill_and_temporal_attention_match_upstream(self):
        frames, times = read_clip()
        args = video_arguments(frames, times, "看影片")
        model = model_for(42, video=True)
        steps, measured = record(model, args)
        with torch.inference_mode():
            control = model(**args, output_attentions=True)
        torch.testing.assert_close(measured.logits, control.logits, rtol=0, atol=0)
        observed = {step["id"]: step for step in steps}
        ids = args["input_ids"][0].tolist()
        slots = [i for i, token in enumerate(ids) if token == 260]
        self.assertEqual(slots, [15, 16, 32, 33])
        self.assertEqual([observed["mrope"]["values"][0][i] for i in slots], [15, 15, 32, 32])
        packed = args["pixel_values_videos"].view(2, 8, 3, 2, 4, 4)
        for t in range(2):
            for f in range(2):
                rgb = torch.tensor(list(frames[t * 2 + f])).view(8, 16, 3).permute(2, 0, 1) / 127.5 - 1
                for i in range(8):
                    row, col = (i % 4) // 2, i // 4 * 2 + (i % 2)
                    torch.testing.assert_close(packed[t, i, :, f], rgb[:, row * 4:row * 4 + 4, col * 4:col * 4 + 4])
        for layer in range(1, 4):
            vision = observed[f"v{layer}-attn"]
            self.assertEqual(vision["shape"], [1, 4, 8, 8])
            self.assertEqual(len(vision["variants"]), 8)
            variants = observed[f"d{layer}-inject"]["variants"]
            after, before, addend = [torch.tensor(view["values"]) for view in variants]
            expected = before.clone()
            expected[slots] += addend
            torch.testing.assert_close(after, expected, rtol=0, atol=0)

    def test_animated_clip_sampling_preserves_timestamps(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "test.gif"
            pictures = [Image.new("RGB", (20, 10), (i * 25, 80, 150)) for i in range(7)]
            pictures[0].save(path, save_all=True, append_images=pictures[1:], duration=[100, 200, 100, 300, 100, 200, 500])
            frames, times = read_clip(path)
            self.assertEqual(times, [0, 300, 700, 1000])
            self.assertEqual([frame[0] for frame in frames], [0, 50, 100, 150])

    def test_fixture_is_reproducible(self):
        dist = Path(__file__).resolve().parents[1] / "dist"
        for name, video in (("qwen3_vl-pytorch-example.json", False), ("qwen3_vl-video-pytorch-example.json", True)):
            with self.subTest(video=video):
                fixture = json.loads((dist / name).read_text())
                self.assertEqual(fixture, export(fixture["inputs"]["source"], fixture["runtime"]["seed"], video=video))


if __name__ == "__main__":
    unittest.main()
