"""Fine-tune the StoRM denoiser (E1), add a frozen-Teacher KD term on PVQD (E2) or on healthy noisy speech (E2b)."""

import argparse
from copy import deepcopy
import hashlib
import json
import math
import os
from pathlib import Path
import sys


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True, help="Prepared StoRM tr/cv/tt directory")
    parser.add_argument("--checkpoint", type=Path, required=True, help="Pretrained StoRM checkpoint")
    parser.add_argument("--run-dir", type=Path, required=True, help="New output directory")
    parser.add_argument("--alpha", type=float, required=True, help="0 for E1; 0.25 for the first E2 run")
    parser.add_argument("--l2-sp-lambda", type=float, default=0.0, help="Weight of the L2-SP starting-point penalty")
    parser.add_argument("--healthy-data-dir", type=Path, help="E2b: StoRM-style dir whose tr/noisy holds healthy noisy speech")
    parser.add_argument("--beta", type=float, default=0.0, help="E2b: weight of the KD term on healthy noisy batches")
    parser.add_argument("--seed", type=int, default=433)
    parser.add_argument("--lr", type=float, default=1e-5)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--ema-decay", type=float, default=0.99)
    parser.add_argument("--curriculum", type=Path, help="CSV with filename, teacher_si_sdr: train easiest-first (C1/C2)")
    parser.add_argument("--pacing", type=str, default="0.4,0.6,0.8,1.0,1.0",
                        help="With --curriculum: easiest fraction of PVQD train available in each epoch")
    parser.add_argument("--train-list", type=Path,
                        help="Augmentation manifest (filename, aug_index) listing every tr/ pair of --data-dir (A1/A2)")
    parser.add_argument("--steps-per-epoch", type=int,
                        help="With --train-list: steps per pseudo-epoch; samples drawn without replacement across epochs")
    parser.add_argument("--smoke", action="store_true",
                        help="Run one epoch (all epochs with --curriculum) capped at 10 train batches and 1 validation batch")
    args = parser.parse_args()
    if not 0 <= args.alpha < 1 or not 0 <= args.ema_decay < 1:
        parser.error("--alpha and --ema-decay must be in [0, 1)")
    if not math.isfinite(args.l2_sp_lambda) or args.l2_sp_lambda < 0 or (args.alpha and args.l2_sp_lambda):
        parser.error("Use a nonnegative --l2-sp-lambda with --alpha 0.")
    if not math.isfinite(args.beta) or args.beta < 0 or bool(args.beta) != bool(args.healthy_data_dir) \
            or (args.beta and args.l2_sp_lambda):
        parser.error("E2b needs --beta > 0 together with --healthy-data-dir, and --l2-sp-lambda 0.")
    if args.curriculum:
        try:
            args.pacing = [float(value) for value in args.pacing.split(",")]
        except ValueError:
            parser.error("--pacing must be comma-separated fractions")
        if len(args.pacing) != args.epochs or not all(0 < p <= 1 for p in args.pacing) \
                or args.pacing != sorted(args.pacing) or args.pacing[-1] != 1:
            parser.error("--pacing needs one nondecreasing fraction in (0, 1] per epoch, ending at 1")
    if bool(args.train_list) != bool(args.steps_per_epoch) or (args.steps_per_epoch or 1) < 1 \
            or (args.train_list and args.curriculum):
        parser.error("--train-list and a positive --steps-per-epoch go together, without --curriculum")
    if not math.isfinite(args.lr) or args.lr <= 0 or min(args.epochs, args.batch_size) < 1 or args.num_workers < 0:
        parser.error("Use positive --lr, --epochs and --batch-size, and nonnegative --num-workers")
    return args


def state_digest(tensors):
    digest = hashlib.sha256()
    for tensor in tensors:
        digest.update(tensor.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def main():
    args = parse_args()
    args.data_dir = args.data_dir.resolve(strict=True)
    args.checkpoint = args.checkpoint.resolve(strict=True)
    train_list = None
    if args.train_list:
        import csv
        with args.train_list.resolve(strict=True).open(newline="", encoding="utf-8") as stream:
            train_list = {row["filename"]: int(row["aug_index"]) for row in csv.DictReader(stream)}
    for folder, expected in (("tr", len(train_list) if train_list else 1230), ("cv", 269)):
        clean = {p.name for p in (args.data_dir / folder / "clean").glob("*.wav") if p.is_file()}
        noisy = {p.name for p in (args.data_dir / folder / "noisy").glob("*.wav") if p.is_file()}
        if clean != noisy or len(clean) != expected:
            raise ValueError(f"{folder}: expected {expected} valid, same-name clean/noisy pairs")
        if folder == "tr" and train_list and clean != set(train_list):
            raise ValueError("--train-list must list exactly the tr/ pairs of --data-dir")
    if args.healthy_data_dir:
        args.healthy_data_dir = args.healthy_data_dir.resolve(strict=True)
        clean = {p.name for p in (args.healthy_data_dir / "tr" / "clean").glob("*.wav")}
        noisy = {p.name for p in (args.healthy_data_dir / "tr" / "noisy").glob("*.wav")}
        if not noisy or clean != noisy:
            raise ValueError("healthy tr/: expected nonempty, same-name clean/noisy pairs")
    if args.curriculum:
        import csv
        with args.curriculum.resolve(strict=True).open(newline="", encoding="utf-8") as stream:
            difficulty = {row["filename"]: float(row["teacher_si_sdr"]) for row in csv.DictReader(stream)}
        train_names = {p.name for p in (args.data_dir / "tr" / "clean").glob("*.wav")}
        if set(difficulty) != train_names or not all(math.isfinite(v) for v in difficulty.values()):
            raise ValueError("--curriculum must give one finite teacher_si_sdr per PVQD train file")
    if args.run_dir.exists() or args.run_dir.is_symlink():
        raise FileExistsError(f"Choose a new run directory: {args.run_dir}")

    os.environ.setdefault("STORM_NATIVE_OPS", "1")
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "storm"))

    import pytorch_lightning as pl
    import torch
    from pytorch_lightning.callbacks import ModelCheckpoint
    from pytorch_lightning.loggers import CSVLogger
    from torch_ema import ExponentialMovingAverage

    from sgmse.model import DiscriminativeModel

    if not torch.cuda.is_available():
        raise RuntimeError("Run training on a Slurm compute node with an allocated CUDA GPU.")

    class AdaptationModel(DiscriminativeModel):
        def train(self, mode=True, no_ema=False):
            # Internal validation uses raw weights; the offline evaluator scores saved EMA.
            return torch.nn.Module.train(self, mode)

        def on_fit_start(self):
            self.ema.to(device=self.device)
            if self.teacher:
                self.teacher[0].to(self.device)
            if self.l2_sp_lambda:
                self.l2_sp_parameters = [
                    (p, p.detach().clone()) for p in self.parameters() if p.requires_grad
                ]
            if self.smoke:
                self.initial_student = state_digest(self.parameters())
                if self.teacher:
                    self.initial_teacher = state_digest(self.teacher[0].state_dict().values())
                    teacher_ids = {id(p) for p in self.teacher[0].parameters()}
                    optimizer_ids = {id(p) for group in self.optimizers().param_groups for p in group["params"]}
                    if teacher_ids & optimizer_ids:
                        raise RuntimeError("Teacher parameters appear in the Student optimizer.")

        def training_step(self, batch, batch_idx):
            clean, noisy = batch
            prediction = self(noisy)
            supervised = self._loss(clean, prediction)
            self.log("train_supervised", supervised, on_step=True, on_epoch=True)
            total = supervised
            if self.alpha:
                with torch.no_grad():
                    time = torch.ones(noisy.shape[0], device=noisy.device)
                    target = self.teacher[0](noisy, time)
                distillation = self._loss(target, prediction)
                self.log("train_kd", distillation, on_step=True, on_epoch=True)
                total = (1 - self.alpha) * supervised + self.alpha * distillation
            if self.beta:
                healthy = next(self.healthy_batches)[1].to(self.device)
                with torch.no_grad():
                    target = self.teacher[0](healthy, torch.ones(healthy.shape[0], device=self.device))
                healthy_kd = self._loss(target, self(healthy))
                self.log("train_healthy_kd", healthy_kd, on_step=True, on_epoch=True)
                total = total + self.beta * healthy_kd
            if self.l2_sp_lambda:
                distance = sum((p - initial).square().sum() for p, initial in self.l2_sp_parameters)
                penalty = self.l2_sp_lambda * distance
                self.log("train_l2_sp", penalty, on_step=True, on_epoch=True)
                total = total + penalty
            if not torch.isfinite(total.detach()):
                raise FloatingPointError(f"Non-finite training loss at step {self.global_step}")
            self.log("train_loss", total, on_step=True, on_epoch=True, prog_bar=True)
            return total

        def train_dataloader(self):
            if not (self.curriculum or self.train_list):
                return super().train_dataloader()
            from torch.utils.data import DataLoader

            train_set = self.data_module.train_set
            dm = self.data_module
            names = [Path(f).name for f in train_set.clean_files]
            if names != [Path(f).name for f in train_set.noisy_files]:
                raise ValueError("PVQD train clean/noisy files are not aligned")
            if self.train_list:
                # One seeded stream of back-to-back permutations, cut into pseudo-epochs:
                # no replacement within a pass, and the next pass continues across epoch boundaries.
                size = self.steps_per_epoch * dm.batch_size
                end = (self.current_epoch + 1) * size
                generator = torch.Generator().manual_seed(self.sample_seed)
                stream = []
                while len(stream) < end:
                    stream += torch.randperm(len(names), generator=generator).tolist()
                order = stream[end - size:end]
                stats = dict(epoch=self.current_epoch, samples=len(order), unique=len(set(order)),
                             original=sum(self.train_list[names[i]] == 0 for i in order),
                             first=[names[i] for i in order[:8]])
                print("train_list", json.dumps(stats), flush=True)
                with open(self.sample_log, "a") as stream_log:
                    stream_log.write(json.dumps(stats) + "\n")
                return DataLoader(train_set, batch_size=dm.batch_size, sampler=order,
                                  num_workers=dm.num_workers, pin_memory=dm.gpu)
            scores = [self.curriculum[n] for n in names]
            epoch = self.current_epoch
            # Easiest first: highest Teacher SI-SDR. Ties broken by filename so the order is reproducible.
            ranked = sorted(range(len(names)), key=lambda i: (-scores[i], names[i]))
            pool = ranked[:math.ceil(self.pacing[min(epoch, len(self.pacing) - 1)] * len(ranked))]
            generator = torch.Generator().manual_seed(self.curriculum_seed * 1000 + epoch)
            # Same number of samples (and steps) per epoch as E1: one pass over the pool,
            # topped up by sampling the pool with replacement, then shuffled together.
            extra = torch.randint(len(pool), (len(names) - len(pool),), generator=generator).tolist()
            order = [pool[i] for i in torch.randperm(len(pool), generator=generator).tolist()] + [pool[i] for i in extra]
            order = [order[i] for i in torch.randperm(len(order), generator=generator).tolist()]
            pool_scores = [scores[i] for i in pool]
            stats = dict(epoch=epoch, pool=len(pool), unique=len(set(order)), samples=len(order),
                         pool_min_teacher_si_sdr=round(min(pool_scores), 3),
                         pool_mean_teacher_si_sdr=round(sum(pool_scores) / len(pool), 3),
                         drawn_min_teacher_si_sdr=round(min(scores[i] for i in order), 3))
            print("curriculum", json.dumps(stats), flush=True)
            with open(self.curriculum_log, "a") as stream:
                stream.write(json.dumps(stats) + "\n")
            return DataLoader(train_set, batch_size=dm.batch_size, sampler=order,
                              num_workers=dm.num_workers, pin_memory=dm.gpu)

        def on_fit_end(self):
            if not self.smoke:
                return
            if state_digest(self.parameters()) == self.initial_student:
                raise RuntimeError("Smoke test failed: Student weights did not change.")
            if self.teacher:
                teacher = self.teacher[0]
                if (teacher.training or any(p.requires_grad or p.grad is not None for p in teacher.parameters())
                        or state_digest(teacher.state_dict().values()) != self.initial_teacher):
                    raise RuntimeError("Smoke test failed: Teacher was not frozen and in eval mode.")

    pl.seed_everything(args.seed, workers=True)
    student = AdaptationModel.load_from_checkpoint(
        str(args.checkpoint),
        map_location="cpu",
        base_dir=str(args.data_dir),
        format="wsj0",
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        dummy=False,
        num_eval_files=0,
        lr=args.lr,
        ema_decay=args.ema_decay,
        loss_type="mse",
    )
    if student.data_module.return_time or student.dnn.FORCE_STFT_OUT:
        raise ValueError("This training entry point expects an NCSN++ spectral denoiser.")
    used_pretrained_ema = not student._error_loading_ema
    if used_pretrained_ema:
        student.ema.copy_to(student.parameters())
    student.ema = ExponentialMovingAverage(student.parameters(), decay=args.ema_decay)
    student._error_loading_ema = False
    # A plain list keeps the Teacher out of Student module traversal and checkpoints.
    student.teacher = [deepcopy(student.dnn).eval().requires_grad_(False)] if args.alpha or args.beta else []
    student.alpha = args.alpha
    student.beta = args.beta
    if args.beta:
        from torch.utils.data import DataLoader
        from sgmse.data_module import Specs

        dm = student.data_module
        healthy_set = Specs(
            str(args.healthy_data_dir), "train", False, True, format="wsj0",
            spatial_channels=dm.spatial_channels, return_time=dm.return_time,
            stft_kwargs=dm.stft_kwargs, num_frames=dm.num_frames, spec_transform=dm.spec_fwd,
            **dm.stft_kwargs, **dm.kwargs,
        )
        generator = torch.Generator().manual_seed(args.seed)

        def endless():
            # One healthy batch per PVQD step; reshuffle on each pass so epochs stay PVQD-defined.
            while True:
                yield from DataLoader(healthy_set, batch_size=args.batch_size, shuffle=True, drop_last=True,
                                      num_workers=args.num_workers, generator=generator)
        student.healthy_batches = endless()
    student.l2_sp_lambda = args.l2_sp_lambda
    student.smoke = args.smoke
    student.curriculum = difficulty if args.curriculum else None
    student.pacing = args.pacing
    student.curriculum_seed = args.seed
    student.curriculum_log = args.run_dir / "curriculum.jsonl"
    student.train_list = train_list
    student.steps_per_epoch = args.steps_per_epoch
    student.sample_seed = args.seed
    student.sample_log = args.run_dir / "train_list.jsonl"

    args.run_dir.mkdir(parents=True, exist_ok=False)
    with args.checkpoint.open("rb") as source:
        digest = hashlib.sha256()
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    metadata = dict(vars(args), pretrained_sha256=digest.hexdigest(), used_pretrained_ema=used_pretrained_ema)
    (args.run_dir / "run.json").write_text(json.dumps(metadata, indent=2, default=str) + "\n")

    checkpoint = ModelCheckpoint(
        dirpath=str(args.run_dir / "checkpoints"),
        filename="epoch-{epoch:03d}",
        auto_insert_metric_name=False,
        save_top_k=-1,
        every_n_epochs=1,
        save_on_train_epoch_end=True,
    )
    trainer = pl.Trainer(
        accelerator="gpu",
        devices=1,
        max_epochs=(args.epochs if args.curriculum else 1) if args.smoke else args.epochs,
        limit_train_batches=10 if args.smoke else 1.0,
        limit_val_batches=1 if args.smoke else 1.0,
        num_sanity_val_steps=0,
        log_every_n_steps=1 if args.smoke else 10,
        logger=CSVLogger(str(args.run_dir), name="logs"),
        callbacks=[checkpoint],
        **({"reload_dataloaders_every_n_epochs": 1} if args.curriculum or args.train_list else {}),
    )
    trainer.fit(student)
    if not list((args.run_dir / "checkpoints").glob("*.ckpt")):
        raise RuntimeError("Training finished without saving a checkpoint.")
    if args.smoke:
        print("Smoke test passed: Student updated, Teacher checks passed when enabled, checkpoint saved.")


if __name__ == "__main__":
    main()
