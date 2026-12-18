import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from pathlib import Path
import shutil

import BiGRU
import BERT
from data import TestGeometricDataset, GeometricDataset, pad_variable

SEED = 0
VARIANT = "3d-simple"

class SANCD(nn.Module):
	def __init__(self, bigru_path, bert_path, confidence_threshold=0.45):
		super().__init__()
		self.threshold = confidence_threshold

		if bigru_path.exists():
			self.bigru = BiGRU.instantiate_model(bigru_path)
		else:
			raise FileNotFoundError(f"BiGRU path not found: {bigru_path}")
				
		if bert_path.exists():
			self.bert = BERT.instantiate_model(bert_path)
		else:
			raise FileNotFoundError(f"BERT path not found: {bert_path}")

	def forward(self, data):
		_, output = self.forward_components(data)
		return output

	def forward_components(self, data):
		# BiGRU produces one vocabulary distribution per touch location.
		output_logits = self.bigru(data)

		top1_value, top1_predicted = nn.functional.softmax(output_logits, dim=-1).max(dim=-1)

		# Low-confidence predictions are replaced with the mask-token, which BERT fills in
		filtered_input = torch.where(
			top1_value > self.threshold,
			top1_predicted,
			torch.full_like(top1_predicted, BERT.CharTokenizer().mask_token_id))

		output = self.bert(filtered_input)

		return output_logits, output


def save_checkpoint(model, destination, cleanup_previous=None):
	destination = Path(destination)
	temporary_path = destination.with_name(f".{destination.name}.tmp")
	if temporary_path.exists():
		shutil.rmtree(temporary_path)
	temporary_path.mkdir(parents=True)
	
	checkpoint = {
		"model_config": {
			"confidence_threshold": model.threshold,
		} }

	torch.save(checkpoint, temporary_path / "SANCD.pth")
	BiGRU.save_checkpoint(model.bigru, temporary_path / "BiGRU.pth")
	BERT.save_checkpoint(model.bert, temporary_path / "BERT.pth")

	backup_path = destination.with_name(f".{destination.name}.backup")
	if backup_path.exists():
		shutil.rmtree(backup_path)
	if destination.exists():
		destination.replace(backup_path)
	try:
		temporary_path.replace(destination)
	except Exception:
		if backup_path.exists():
			backup_path.replace(destination)
		raise
	if backup_path.exists():
		shutil.rmtree(backup_path)

	if cleanup_previous:
		for candidate in destination.parent.iterdir():
			if (
				candidate != destination
				and candidate.is_dir()
				and candidate.name.startswith(cleanup_previous)
			):
				shutil.rmtree(candidate)

def instantiate_model(model_path, **kwargs):
	device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
	model_path = Path(model_path)
	if not model_path.exists():
		print(f"Model checkpoint not found: {model_path}, instantiating new model")
		return SANCD(**kwargs)

	checkpoint = torch.load(model_path / "SANCD.pth", map_location=device, weights_only=False)
	model = SANCD(
		model_path / "BiGRU.pth",
		model_path / "BERT.pth",
		confidence_threshold=checkpoint["model_config"]["confidence_threshold"]
	).to(device)

	print("loaded model from saved weights")
	
	return model


def _loss_for_logits(logits, labels, loss_fn):
	if logits.dim() == 3:
		logits = logits.reshape(-1, logits.size(-1))
	labels = labels.reshape(-1)
	return loss_fn(logits, labels)


def _set_requires_grad(module, enabled):
	for parameter in module.parameters():
		parameter.requires_grad_(enabled)


def train_model(
	model,
	dataloader,
	checkpoint_path,
	*,
	bert_epochs=3,
	bigru_epochs=3,
	alternating_epochs=3,
	gradient_clip=None,
	use_amp=True,
	validation_dataloader=None,
	seed=SEED,
	patience=25,
	min_delta=0.0,
	plateau_monitor=None,
):
	"""Train BERT, then BiGRU, then alternate between both components."""
	device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
	model.to(device)
	loss_fn = nn.CrossEntropyLoss(ignore_index=-100)
	generator = torch.Generator(device=device).manual_seed(seed)
	amp_enabled = use_amp and device.type == "cuda"
	best_validation_loss = float("inf")
	best_state = None
	stale_epochs = 0

	def run_epoch(phase, epoch):
		model.train()
		_set_requires_grad(model.bert, phase == "bert")
		_set_requires_grad(model.bigru, phase == "bigru")
		optimizers = (model.bert.optimizer, model.bigru.optimizer)
		epoch_loss = 0.0
		batch_count = 0
 
		for batch_count, (labels, data) in enumerate(dataloader, start=1):
			data = data.to(device, non_blocking=True)
			data = BiGRU.augment_coordinates(data, generator)
			labels = labels.to(device, non_blocking=True)
			active_index = 0 if phase == "bert" else 1
			optimizer = optimizers[active_index]
			scaler = model.bert.scaler if active_index == 0 else model.bigru.scaler
			optimizer.zero_grad(set_to_none=True)

			with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=amp_enabled):
				output_logits, output = model.forward_components(data)
				logits = output if active_index == 0 else output_logits
				loss = _loss_for_logits(logits, labels, loss_fn)

			scaler.scale(loss).backward()
			if gradient_clip is not None:
				scaler.unscale_(optimizer)
				parameters = model.bert.parameters() if active_index == 0 else model.bigru.parameters()
				torch.nn.utils.clip_grad_norm_(parameters, gradient_clip)
			scaler.step(optimizer)
			scaler.update()
			epoch_loss += loss.detach().item()

			if active_index == 0:
				_set_requires_grad(model.bigru, False)
			else:
				_set_requires_grad(model.bert, False)

		if batch_count == 0:
			raise ValueError("The dataloader must contain at least one batch.")
			
		message = f"Epoch {epoch:<3n} -- {phase} loss: {epoch_loss / batch_count:.6f}"
		print(message)
		return epoch_loss / batch_count

	phase_schedule = (
		# Train the semantic component, then the geometric component, then alternate them.
		[("bert", epoch) for epoch in range(1, bert_epochs + 1)]
		+ [("bigru", epoch) for epoch in range(bert_epochs + 1, bert_epochs + bigru_epochs + 1)]
		+ [
			x		# The comprehension below require unfolding
			for xs in [(("bert", epoch), ("bigru", epoch+1)) for epoch in range(
				bert_epochs + bigru_epochs + 1,
				bert_epochs + bigru_epochs + (alternating_epochs*2) + 1,
				2)]
			for x in xs
		]
	)

	for phase, epoch in phase_schedule:
		run_epoch(phase, epoch)
		if validation_dataloader is not None:
			# Report the overall loss across both components after every phase epoch.
			validation_metrics = test_model(model, validation_dataloader, use_amp=use_amp)
			validation_loss = validation_metrics[0]
			print(
				f"Validation -- Overall loss: {validation_metrics[0]:.6f}, "
				f"Overall accuracy: {validation_metrics[1]:.4%}"
			)
			improved = validation_loss < best_validation_loss - min_delta
			if improved:
				best_validation_loss = validation_loss
				best_state = {
					name: value.detach().cpu().clone()
					for name, value in model.state_dict().items()
				}
				stale_epochs = 0
			if plateau_monitor is not None:
				plateaued = plateau_monitor.observe(validation_loss)
				if not improved:
					print(
						f"Validation plateau: "
						f"{plateau_monitor.stale_epochs}/{patience}"
					)
				if plateaued:
					print("Early stopping")
					break
			elif not improved:
				stale_epochs += 1
				print(f"Validation plateau: {stale_epochs}/{patience}")
				if stale_epochs >= patience:
					print("Early stopping")
					break
		checkpoint = checkpoint_path.with_stem(f"{checkpoint_path.name}_{phase}_{epoch}")
		save_checkpoint(model, checkpoint)

	_set_requires_grad(model.bert, True)
	_set_requires_grad(model.bigru, True)
	if best_state is not None:
		model.load_state_dict(best_state)
	return model

@torch.no_grad()
def test_model(
	model,
	dataloader,
	use_amp=True,
):
	"""Evaluate SANCD's final output and return token loss and accuracy."""
	device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
	model.to(device)
	model.eval()
	loss_fn = nn.CrossEntropyLoss(ignore_index=-100, reduction="sum")
	amp_enabled = use_amp and device.type == "cuda"
	total_bert_loss = 0.0
	total_bert_correct = 0
	total_count = 0
	batch_count = 0

	for labels, data in dataloader:
		data = data.to(device, non_blocking=True)
		labels = labels.to(device, non_blocking=True)

		with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=amp_enabled):
			_, bert_logits = model.forward_components(data)

		bert_loss = _loss_for_logits(bert_logits, labels, loss_fn)
		bert_predictions = bert_logits.argmax(dim=-1)
		valid_labels = labels.ne(-100)

		total_bert_loss += bert_loss.item()
		total_bert_correct += ((bert_predictions == labels) & valid_labels).sum().item()
		total_count += valid_labels.sum().item()
		batch_count += 1

	if batch_count == 0:
		raise ValueError("The dataloader must contain at least one batch.")


	overall_loss = total_bert_loss / total_count if total_count else 0.0
	overall_accuracy = total_bert_correct / total_count if total_count else 0.0

	return overall_loss, overall_accuracy


def main(
		train_path_=None,
		validation_path_=None,
		test_path_=None,
		bigru_path_=None,
		save_path_=None,
		variant=VARIANT,
		epochs=-1,
		patience=25,
		min_delta=0.0,
		plateau_monitor=None,
		num_workers=2):
	project_dir = Path(__file__).resolve().parent
	bigru_path = bigru_path_ or project_dir / "trained" / "final_BiGRU.pth"
	bert_path = project_dir / "trained" / "best_BERT.pth"
	if not bert_path.exists():
		bert_path = project_dir / "trained" / "final_BERT.pth"
	save_path = save_path_ or project_dir / "trained" / "final_SANCD"
	data_dir = project_dir / "data" / (variant or "geometric")
	train_split = "train" if variant else "train.csv"
	validation_split = "validation" if variant else "validation.csv"
	test_split = "test" if variant else "test.csv"
	train_path = train_path_ or data_dir / train_split
	validation_path = validation_path_ or data_dir / validation_split
	test_path = test_path_ or data_dir / test_split

	loader_kwargs = {
		"batch_size": 64,
		"collate_fn": pad_variable,
		"num_workers": num_workers,
		"pin_memory": True,
	}

	if not variant:
		train_dataloader = DataLoader(TestGeometricDataset(train_path), shuffle=True, **loader_kwargs)
		validation_dataloader = DataLoader(TestGeometricDataset(validation_path), shuffle=False, **loader_kwargs)
		test_dataloader = DataLoader(TestGeometricDataset(test_path), shuffle=False, **loader_kwargs)
	else:
		if bigru_path_ is None:
			bigru_path = bigru_path.with_stem(f"{bigru_path.stem}_{variant}")
		save_path = save_path.with_stem(f"{save_path.stem}_{variant}")

		train_dataloader = DataLoader(GeometricDataset(train_path), shuffle=True, **loader_kwargs)
		validation_dataloader = DataLoader(GeometricDataset(validation_path), shuffle=False, **loader_kwargs)
		test_dataloader = DataLoader(GeometricDataset(test_path), shuffle=False, **loader_kwargs)

	model = instantiate_model(save_path, bigru_path=bigru_path, bert_path=bert_path)

	print("data loaded")

	trained_model = train_model(
		model,
		train_dataloader,
		checkpoint_path=save_path.with_stem(save_path.stem.replace("final_", "")),
		bert_epochs=epochs,
		bigru_epochs=epochs,
		alternating_epochs=int(epochs * 1.5),
		gradient_clip=0.5,
		use_amp=True,
		validation_dataloader=validation_dataloader,
		patience=patience,
		min_delta=min_delta,
		plateau_monitor=plateau_monitor)

	print("training complete")
	save_checkpoint(trained_model, save_path,
		cleanup_previous=save_path.stem.replace("final_", ""))

	test_loss, test_accuracy = test_model(trained_model, test_dataloader)
	print(f"SANCD Test Loss: {test_loss:.6f}")
	print(f"SANCD Test Accuracy: {test_accuracy:.4%}")

if __name__ == "__main__":
	main()
	