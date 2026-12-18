"""Train the configured model/variant combinations without stopping on failures."""

import importlib
import logging
from pathlib import Path
import sys
from collections.abc import Mapping, Sequence


MODEL_ROOT = Path(__file__).resolve().parent
DEFAULT_VARIANTS = {
	"pose": ("3d_prompt", "regular_prompt", "3d_typed", "regular_typed"),
	"bigru": ("3d-simple_prompt", "3d_prompt", "3d-simple_typed", "3d_typed"),
	"sancd": ("3d-simple_prompt", "3d_prompt", "3d-simple_typed", "3d_typed"),
	"tcn": (
		"3d-raw_prompt", "3d_prompt", "3d-raw_typed", "3d_typed",
		"3d-raw_prompt_no-wrists", "3d_prompt_no-wrists",
		"3d-raw_typed_no-wrists", "3d_typed_no-wrists",
	),
}
TRAINERS = {
	"pose": ("Pose", "MLP"),
	"bigru": ("Contact", "BiGRU"),
	"sancd": ("Contact", "SANCD"),
	"tcn": ("Motion", "TCN"),
}
LOCAL_MODULES = {"MLP", "BiGRU", "BERT", "SANCD", "TCN", "data"}


class PlateauMonitor:
	def __init__(self, patience, min_delta):
		self.patience = patience
		self.min_delta = min_delta
		self.best_loss = float("inf")
		self.stale_epochs = 0
		self.plateaued = False

	def observe(self, validation_loss):
		if validation_loss < self.best_loss - self.min_delta:
			self.best_loss = validation_loss
			self.stale_epochs = 0
		else:
			self.stale_epochs += 1
		self.plateaued = self.stale_epochs >= self.patience
		return self.plateaued

	def start_next_cycle(self):
		self.stale_epochs = 0
		self.plateaued = False


def _load_trainer(model_name):
	"""Import a trainer with its sibling modules (especially ``data``) resolved locally."""
	directory_name, module_name = TRAINERS[model_name]
	model_directory = MODEL_ROOT / directory_name
	for name in LOCAL_MODULES:
		sys.modules.pop(name, None)

	sys.path.insert(0, str(model_directory))
	try:
		return importlib.import_module(module_name)
	finally:
		sys.path.remove(str(model_directory))


def _train_one(
		model_name,
		variant,
		*,
		max_epochs,
		patience,
		min_delta,
		plateau_monitor,
		num_workers):
	trainer = _load_trainer(model_name)
	if model_name == "pose":
		return trainer.main(
			variant=variant,
			epochs=max_epochs,
			patience=patience,
			min_delta=min_delta,
			plateau_monitor=plateau_monitor,
			num_workers=num_workers,
		)
	if model_name in {"bigru", "sancd"}:
		kwargs = {
			"variant": variant,
			"patience": patience,
			"min_delta": min_delta,
			"plateau_monitor": plateau_monitor,
			"num_workers": num_workers,
		}
		if model_name == "sancd":
			if max_epochs < 5:
				raise ValueError("SANCD requires max_epochs of at least 5")
			# One SANCD epoch setting expands to about five alternating phase epochs.
			kwargs["epochs"] = max_epochs // 5
		else:
			kwargs["epochs"] = max_epochs
		if model_name == "sancd":
			kwargs["bigru_path_"] = (
				MODEL_ROOT / "Contact" / "trained" / f"final_BiGRU_{variant}.pth"
			)
		return trainer.main(**kwargs)
	return trainer.main(
		variant=variant,
		epochs=max_epochs,
		patience=patience,
		min_delta=min_delta,
		plateau_monitor=plateau_monitor,
		num_workers=num_workers,
	)


def train_models(
	models: Mapping[str, Sequence[str]] | None = None,
	*,
	max_epochs: int = 50_000,
	patience: int = 25,
	min_delta: float = 1e-4,
	max_rounds: int | None = None,
	log_path: str | Path = MODEL_ROOT / "training.log",
	num_workers: int = 0,
) -> dict[str, bool]:
	"""Train variants in rotating epoch chunks until all plateau or stopped.

	``models`` maps trainer names (``pose``, ``bigru``, ``sancd``, ``tcn``) to
	variant names. When omitted, all configured variants are trained.
	Each active variant receives at most ``max_epochs`` epochs per turn.
	Chunks resume from saved weights, preferring ``_last`` checkpoints when available.
	``max_rounds=None`` runs indefinitely; finite values limit complete rounds.
	"""
	if max_epochs < 1:
		raise ValueError("max_epochs must be at least 1")
	if patience < 1:
		raise ValueError("patience must be at least 1")
	if min_delta < 0:
		raise ValueError("min_delta cannot be negative")
	if max_rounds is not None and max_rounds < 1:
		raise ValueError("max_rounds must be at least 1 or None")
	if num_workers < 0:
		raise ValueError("num_workers cannot be negative")

	selections = DEFAULT_VARIANTS if models is None else models
	if max_epochs < 5 and "sancd" in selections:
		raise ValueError("max_epochs must be at least 5 when training SANCD")
	log_file = Path(log_path)
	log_file.parent.mkdir(parents=True, exist_ok=True)
	logger = logging.getLogger(f"model_training_{id(log_file)}")
	logger.setLevel(logging.INFO)
	logger.propagate = False
	handler = logging.FileHandler(log_file, encoding="utf-8")
	handler.setFormatter(logging.Formatter(
		"%(asctime)s %(levelname)s %(message)s",
		datefmt="%Y-%m-%d %H:%M:%S",
	))
	logger.addHandler(handler)

	results = {}
	active = {}
	monitors = {}
	round_number = 0
	try:
		for model_name, variants in selections.items():
			if model_name not in TRAINERS:
				task = f"{model_name}:<all>"
				results[task] = False
				logger.error("Unknown trainer %r; skipping its variants", model_name)
				continue
			if isinstance(variants, str):
				variants = (variants,)
			for variant in variants:
				task = f"{model_name}:{variant}"
				monitor = PlateauMonitor(patience, min_delta)
				monitors[task] = monitor
				active[task] = (model_name, variant)

		paused = set()
		while active and (max_rounds is None or round_number < max_rounds):
			round_number += 1
			logger.info("Starting training round %d", round_number)

			for task, (model_name, variant) in tuple(active.items()):
				if task in paused:
					continue

				logger.info(
					"Training chunk for %s (round=%d, max_epochs=%d)",
					task,
					round_number,
					max_epochs,
				)
				print(f"######### Training {task} (round {round_number})")
				try:
					_train_one(
						model_name,
						variant,
						max_epochs=max_epochs,
						patience=patience,
						min_delta=min_delta,
						plateau_monitor=monitors[task],
						num_workers=num_workers,
					)
				except KeyboardInterrupt:
					raise
				except Exception:
					results[task] = False
					logger.exception("Training failed for %s; removing it from rotation", task)
					print(f"Training failed for {task}; see {log_file}")
					active.pop(task)
					paused.discard(task)
				else:
					results[task] = True
					if monitors[task].plateaued:
						paused.add(task)
						logger.info(
							"%s reached a plateau (%d stale epochs); pausing until cycle reset",
							task,
							monitors[task].stale_epochs,
						)
						print(f"{task} plateaued; pausing until all active models plateau")
					else:
						logger.info("Training chunk completed for %s", task)

			if active and set(active).issubset(paused):
				logger.info("All active models plateaued; starting another cycle")
				print("All active models plateaued; restarting the rotation")
				for task in active:
					monitors[task].start_next_cycle()
				paused.clear()
	except KeyboardInterrupt:
		logger.info("Training stopped by user")
		print("Training stopped by user; completed checkpoints are available to resume.")
	finally:
		handler.close()
		logger.removeHandler(handler)

	failed = [task for task, succeeded in results.items() if not succeeded]
	print(
		f"Training stopped after {round_number} rounds: "
		f"{len([succeeded for succeeded in results.values() if succeeded])} trained, "
		f"{len(failed)} failed. Log: {log_file}"
	)
	return results


if __name__ == "__main__":
	train_models()
