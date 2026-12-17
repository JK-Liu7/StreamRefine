"""CPU smoke test with synthetic latent pairs. Run python ar/tests/test_pipeline.py."""

from contextlib import nullcontext
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import infer_sliding_window_streamrefine as infer
import train_streamrefine
import train_teacher
from streamrefine.config import ConfigError
from streamrefine.data import persistent_pair_dataset
from streamrefine.inference import runner
from streamrefine.inference.sliding_window import synchronized_sliding_refinement
from streamrefine.models.patchify3d import dense_coordinate_grid
from streamrefine.training import latent_stats, teacher, trainer


class SyntheticPairs(list):
    """In-memory counterpart of the persistent cache, before crop and augmentation."""

    @property
    def data(self):
        return self

    def __init__(self):
        super().__init__()
        rng = torch.Generator().manual_seed(19)
        shape = (4, 4, 6)
        valid = torch.ones(shape, dtype=torch.bool)
        for i in range(3):
            row = {
                "case_id": str(i), "global_coords_dhw": dense_coordinate_grid(shape),
                "valid_mask_latent_soft": valid.float(), "valid_mask_latent": valid,
                "valid_mask_latent_hard": valid, "pir_mask_latent_hard": valid,
                "anatomy_mask_latent_hard": valid,
                "latent_stats_mean": torch.zeros(16), "latent_stats_std": torch.ones(16),
            }
            for role in ("source", "target"):
                volume = torch.randn(16, *shape, generator=rng)
                for suffix in ("", "_raw", "_model"):
                    row[f"{role}_latent{suffix}"] = volume
            self.append(row)


class PipelineTest(unittest.TestCase):
    def test_refiner_presets_and_checkpoint_policy(self):
        parser = train_streamrefine.build_parser()
        infer_args = infer.build_parser().parse_args(["--print-config"])
        with self.assertRaisesRegex(ConfigError, "--teacher-checkpoint"):
            train_streamrefine.resolve_args_config(parser.parse_args(["--task", "ct_to_mr"]))
        for variant, mode in (("fixed_k", "fixed_k"), ("streamrefine", "anatomy_aware")):
            argv = ["--task", "ct_to_mr", "--variant", variant, "--print-config"]
            cfg = train_streamrefine.resolve_args_config(parser.parse_args(argv))
            self.assertEqual(cfg["model"]["depth"], 8)
            self.assertEqual(cfg["method"]["mode"], mode)
            self.assertIn("dmd", cfg)
            restored = infer.resolve_args_config(infer_args, checkpoint={"resolved_config": cfg})
            self.assertEqual(restored["method"], cfg["method"])
            self.assertNotIn("dmd", restored)
            other = "anatomy_aware" if mode == "fixed_k" else "fixed_k"
            with self.assertRaises(ConfigError):
                train_streamrefine.resolve_args_config(
                    parser.parse_args([*argv, "--set", f"method.mode={other}"])
                )

    def test_reverse_pair_moves_cache_guards_and_respects_explicit_rows(self):
        with tempfile.TemporaryDirectory() as tmp:
            manifest = Path(tmp) / "pairs.jsonl"
            for dataset, first, second in (("synthrad", "mr", "ct"), ("autopet", "ct", "pet")):
                row = dict(dataset=dataset, split="train", case_id="case1",
                           source_modality=first, target_modality=second,
                           source_cache_path="a.pt", target_cache_path="b.pt",
                           source_cache_file_guard={"sha256": "a" * 64},
                           target_cache_file_guard={"sha256": "b" * 64})
                options = dict(dataset=dataset, split="train", source=second, target=first)
                manifest.write_text(json.dumps(row) + "\n", encoding="utf-8")
                reverse, = persistent_pair_dataset._pair_rows(manifest, **options)
                self.assertEqual(reverse["source_cache_path"], "b.pt")
                self.assertEqual(reverse["target_cache_file_guard"], row["source_cache_file_guard"])
                explicit = dict(reverse, case_id="case2")
                with manifest.open("a", encoding="utf-8") as f:
                    f.write(json.dumps(explicit) + "\n")
                self.assertEqual(persistent_pair_dataset._pair_rows(manifest, **options), [explicit])

    def test_velocity_sign_time_and_mask(self):
        batch = {k: v.unsqueeze(0) for k, v in SyntheticPairs()[0].items() if torch.is_tensor(v)}
        target = batch["target_latent_model"]
        noise = torch.ones_like(target)
        batch["valid_mask_latent_soft"][..., -1] = 0

        def predict(**inputs):
            self.assertEqual(inputs["refinement_step"], 0)
            torch.testing.assert_close(inputs["noisy_state"], 0.75 * noise + 0.25 * target)
            velocity = target - noise
            velocity[..., -1] += 10
            return SimpleNamespace(velocity=velocity)

        loss = teacher.teacher_loss(predict, batch, noise=noise, flow_time=0.25)
        self.assertEqual(loss.item(), 0)

    def test_teacher_dmd_and_sliding_inference(self):
        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)
        pairs = SyntheticPairs()
        overrides = (
            "runtime.device=cpu", "train.precision=fp32", "data.num_workers=0",
            "data.pin_memory=false", "model.depth=1", "model.hidden_size=24", "model.num_heads=4",
            "latent.crop_size_dhw=[4,4,4]", "latent.image_crop_size_dhw=[16,32,32]",
            "inference.window_size_dhw=[4,4,4]", "train.batch_size_per_gpu=1",
            "train.grad_accumulation=1", "train.max_steps=2", "train.warmup_steps=0",
            "train.checkpoint_every=1", "train.validate_every=10", "train.ema_decay=0.5",
        )
        args = ["--task", "pet_to_ct"]
        for opt in overrides:
            args.extend(["--set", opt])
        provenance = {
            "latent_statistics_sha256": "a" * 64, "generation_contract_sha256": "b" * 64,
            "tokenizer_checkpoint_sha256": "c" * 64, "tokenizer_config_sha256": "d" * 64,
            "cache_schema": "streamrefine_kl_mean_v2_anatomy_mask",
        }
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.object(persistent_pair_dataset, "build_persistent_pair_dataset", return_value=pairs),
            patch.object(latent_stats, "prepare_training_latent_stats"),
            patch.object(trainer, "latent_provenance", return_value=provenance),
            patch.object(trainer, "build_vidtok_decoder", return_value=None),
        ):
            train_teacher.main(["--output-root", tmp, *args])
            teacher_dir = Path(tmp) / "autopet/pet_to_ct"
            export = teacher_dir / "teacher_best.pt"
            pretrained = torch.load(export, weights_only=True)
            self.assertEqual(pretrained["prediction"], "velocity")
            raw = torch.load(teacher_dir / "latest.pt", weights_only=False)
            key = "velocity_projection.weight"
            reference = pretrained["model"][key]
            self.assertTrue(torch.equal(reference, raw["ema"]["shadow"][key]))
            self.assertFalse(torch.equal(reference, raw["model"][key]))

            # Isolate DMD. Identical initial scores give a zero refiner update.
            # Once the fake score has learned, the next update must move the refiner.
            run = Path(tmp) / "refiner"
            train_streamrefine.main([
                "--teacher-checkpoint", str(export), "--output-dir", str(run), *args,
                "--set", "method.policy_warmup_steps=0", "--set", "dmd.lambda_aux=0",
                "--set", "train.weight_decay=0", "--set", "rollout.inner_steps=2",
                "--set", "rollout.k_max=2", "--set", "validation.fixed_k=2",
            ])
            first = torch.load(run / "step_00000001.pt", weights_only=False)
            last = torch.load(run / "last.pt", weights_only=False)
            self.assertEqual(last["dmd"]["updates"], 2)
            self.assertTrue(torch.equal(first["model"][key], reference))
            self.assertFalse(torch.equal(first["dmd"]["fake_score"][key], reference))
            self.assertFalse(torch.equal(last["model"][key], reference))
            options = infer.build_parser().parse_args(["--checkpoint", str(run / "last.pt")])
            config = infer.resolve_args_config(options)
            runner._assert_inference_compatible(last, config, provenance)
            self.assertEqual(config["data"]["pair"], "pet_to_ct")
            self.assertEqual(config["benefit"]["lambda_compute"], 0.1)
            self.assertNotIn("dmd", config)

        # The temporary files are gone. The refiner only gets the source.
        model = trainer.build_model(config).eval()
        runner._load_model_state(model, last, use_ema=True)
        sample = pairs[0]
        result = synchronized_sliding_refinement(
            source_latent=sample["source_latent_model"], valid_mask_soft=sample["valid_mask_latent_soft"],
            global_coordinates=sample["global_coords_dhw"], window_shape_dhw=config["inference"]["window_size_dhw"],
            predictor=runner.ModelWindowPredictor(model, config, nullcontext),
            controller=runner._stop_callable(config), k_max=2,
        )
        self.assertEqual(result.stop_step, 2)
        self.assertEqual(result.final_latent.shape, sample["source_latent_model"].shape)
        self.assertTrue(torch.isfinite(result.final_latent).all())


if __name__ == "__main__":
    unittest.main()
