import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch
from torch.utils.data import DataLoader

from hicom.eval.video import inference_video_mcqa_videomme as mme


class VideoMmeBatchTest(unittest.TestCase):
    def test_all_videos_and_subtitles_are_written(self):
        entries = [{
            "video": None if i == 2 else torch.zeros(1),
            "subtitle": f"subtitle-{i}",
            "record": {"video_id": i, "youtube_id": str(i),
                       "questions": [{"question": "Which?", "choices": ["A. Yes.", "B. No."]}]},
        } for i in range(5)]
        for size in (1, 2, 3):
            with self.subTest(size=size), tempfile.TemporaryDirectory() as root:
                out = Path(root) / "answers.json"
                args = SimpleNamespace(dtype="float16", model_path="", attn_implementation=None,
                                       answer_file=str(out))
                loader = DataLoader(entries, batch_size=size, collate_fn=mme.collate_fn)

                def infer(video, prompt, **kwargs):
                    return "B" if "subtitles are listed below" in prompt else "A"

                with patch.object(mme, "disable_torch_init"), \
                     patch.object(mme, "model_init", return_value=(None, {"video": None}, None)), \
                     patch.object(mme, "build_videomme_eval", return_value=loader), \
                     patch.object(mme, "mm_infer", side_effect=infer):
                    mme.run_inference(args)

                for filename, answer in ((out, "A"), (out.with_name("answers_sub.json"), "B")):
                    rows = [json.loads(line.rstrip(",")) for line in filename.read_text().splitlines()]
                    self.assertEqual([row["video_id"] for row in rows], list(range(5)))
                    self.assertTrue(rows[2]["missing"])
                    for row in rows:
                        if not row["missing"]:
                            self.assertEqual(row["questions"][0]["response"], answer)
