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


def _train_one(model_name, variant, *, max_epochs, patience, min_delta):
	trainer = _load_trainer(model_name)
	if model_name == "pose":
		return trainer.main(
			variant=variant,
			epochs=max_epochs,
			patience=patience,
			min_delta=min_delta,
		)
	if model_name in {"bigru", "sancd"}:
		kwargs = {
			"variant": variant,
			"epochs": max_epochs,
			"patience": patience,
			"min_delta": min_delta,
		}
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
	)


def train_models(
	models: Mapping[str, Sequence[str]] | None = None,
	*,
	max_epochs: int = 1_000,
	patience: int = 25,
	min_delta: float = 1e-4,
	log_path: str | Path = MODEL_ROOT / "training.log",
) -> dict[str, bool]:
	"""Train selected variants independently and log failures while continuing.

	``models`` maps trainer names (``pose``, ``bigru``, ``sancd``, ``tcn``) to
	variant names. When omitted, all currently generated variants are trained.
	"""
	if max_epochs < 1:
		raise ValueError("max_epochs must be at least 1")
	if patience < 1:
		raise ValueError("patience must be at least 1")
	if min_delta < 0:
		raise ValueError("min_delta cannot be negative")

	selections = DEFAULT_VARIANTS if models is None else models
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

				logger.info("Starting %s (max_epochs=%d, patience=%d)", task, max_epochs, patience)
				print(f"######### Training {task}")
				try:
					_train_one(
						model_name,
						variant,
						max_epochs=max_epochs,
						patience=patience,
						min_delta=min_delta,
					)
				except Exception:
					results[task] = False
					logger.exception("Training failed for %s", task)
					print(f"Training failed for {task}; see {log_file}")
				else:
					results[task] = True
					logger.info("Training completed: %s", task)
	finally:
		handler.close()
		logger.removeHandler(handler)

	failed = [task for task, succeeded in results.items() if not succeeded]
	print(
		f"Training run finished: {len(results) - len(failed)} succeeded, "
		f"{len(failed)} failed. Log: {log_file}"
	)
	return results


if __name__ == "__main__":
	train_models()
