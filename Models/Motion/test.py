# Test the implementation using data from an existing source
#
# Data from https://userinterfaces.aalto.fi/how-we-type/resources/HowWeType_CHI16.pdf
# NOTE: as published the data is in csv files, despite being in a tsv format. I changed the file extensions to reflect that

import editdistance
from collections import defaultdict
import random
import csv
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import DataLoader
from data import chars, TestMotionDataset

SEED = 0
dir_path = Path(r"C:\Users\mno64\Datasets\How we type\Motion Capture")

fingers = [digit + "4"				# They only use the fingertips
	for digit in "LRMIT"]			# little, ring, middle, index, thumb
markers = [ f"Hands_{hand}_{point}_{axis}"
	for hand in "LR"
	for point in fingers + ["Wout", "Win", "Aout", "Ain"]
	for axis in "xyz" ]

my_finger_names = {
	"Hands_L_L4": "l_little",
	"Hands_L_R4": "l_ring",
	"Hands_L_M4": "l_middle",
	"Hands_L_I4": "l_index",
	"Hands_L_T4": "l_thumb",
	"Hands_R_L4": "r_little",
	"Hands_R_R4": "r_ring",
	"Hands_R_M4": "r_middle",
	"Hands_R_I4": "r_index",
	"Hands_R_T4": "r_thumb",
}


def random_split(path):
	path = Path(path)
	data_dir = path if path.is_dir() else path.parent

	train_path = data_dir / "train"
	val_path = data_dir / "validation"
	test_path = data_dir / "test"
	output_dirs = (train_path, val_path, test_path)

	if not all(directory.is_dir() and any(directory.glob("*.csv")) for directory in output_dirs):
		if path.is_file():
			source_files = [path]
		elif data_dir.is_dir():
			source_files = sorted(
				file for file in data_dir.iterdir()
				if file.is_file()
				and file.suffix.lower() == ".tsv"
			)
		else:
			raise FileNotFoundError(f"Input path does not exist: {path}")
		if not source_files:
			raise FileNotFoundError(f"No TSV source files found in: {data_dir}")

		rows = []
		for source_file in source_files:
			print(f"processing {source_file}")
			with source_file.open('r', newline='', encoding="utf-8-sig") as source:
				next(source)	# Skip extra info
				next(source)
				reader = csv.DictReader(source, delimiter="\t")		# Despite being labeled csv they're actually tsv files

				required_columns = { "uid", "stimulus", *markers }
				missing = required_columns - set(reader.fieldnames or ())
				if missing:
					raise ValueError( f"{source_file} is missing columns: {', '.join(sorted(missing))}")

				batch = []
				prev_uid, prev_stimulus, prev_frame = None, None, None

				for row in reader:
					uid = row['uid']
					label = (row['stimulus'] or "").strip().lower()
					if any(char not in chars for char in label):
						continue

					data = np.asarray([row[column] for column in markers], dtype=float).reshape(2, 9, 3)

					# The final four markers per hand are Wout, Win, Aout, and Ain.
					wrist_positions = (data[:, 5] + data[:, 6]) / 2.0
					arm_positions = (data[:, 7] + data[:, 8]) / 2.0
					rotation_vectors = arm_positions - wrist_positions
					lengths = np.linalg.norm(rotation_vectors, axis=1, keepdims=True)
					wrist_rotations = rotation_vectors / lengths
					transformed_values = np.hstack((data[:, :5], [wrist_positions, wrist_rotations]))

					if uid != prev_uid or label != prev_stimulus:
						if prev_stimulus is not None:
							rows.append([prev_stimulus, batch])
						prev_uid, prev_stimulus = uid, label
						prev_frame = transformed_values
						batch = []
						continue

					deltas = np.reshape((transformed_values - prev_frame), -1).tolist()
					prev_frame = transformed_values
					batch.append(deltas)

				if prev_stimulus is not None:
					rows.append([prev_stimulus, batch])


		print("data loaded")
		if not rows:
			raise ValueError("No valid motion sequences were found in the input data")

		random.Random(SEED).shuffle(rows)

		train_end = int(len(rows) * 0.7)
		val_end = train_end + int(len(rows) * 0.15)

		for output_dir in output_dirs:
			output_dir.mkdir(parents=True, exist_ok=True)
			for stale_file in output_dir.glob("*.csv"):
				stale_file.unlink()

		feature_header = [f"feature_{index}" for index in range(len(markers))]
		for output_dir, split_rows in (
			(train_path, rows[:train_end]),
			(val_path, rows[train_end:val_end]),
			(test_path, rows[val_end:])):
			name_counts = defaultdict(lambda: 0)
			for stimulus, timesteps in split_rows:
				name_counts[stimulus] += 1
				duplicate_suffix = "" if name_counts[stimulus] == 1 else f"_{name_counts[stimulus]}"
				output_path = output_dir / f"{stimulus}{duplicate_suffix}.csv"
				with output_path.open("w", newline="", encoding="utf-8") as f:
					writer = csv.writer(f)
					writer.writerow(feature_header)
					writer.writerows(timesteps)

		print("Processing complete")
	else:
		print("Loaded existing split processed data directories")

	return train_path, val_path, test_path

def main():
	import TCN
	from BeamSearch import BeamSearcher, prefix_beam_search
	print()

	train_path, val_path, test_path = random_split(dir_path)
	project_dir = Path(__file__).resolve().parent
	llm_path = project_dir / "trained" / "best_LLM.pth"
	save_path = project_dir / "trained" / "test_TCN.pth"

	if True or not save_path.exists():
		print("######### Training and testing TCN")
		TCN.main(train_path, val_path, test_path, save_path, test=True)
	else:
		print("######### Testing TCN")
		tcn = TCN.instantiate_model(save_path).eval()
		device = next(tcn.parameters()).device
		loader_kwargs = {"batch_size": 64, "num_workers": 2, "pin_memory": True}
		loader = DataLoader(
			TestMotionDataset(test_path),
			shuffle=False,
			collate_fn=TCN.collate_batch,
			**loader_kwargs)
		TCN.test_model(tcn, loader)

		import LLM
		beam_searcher = BeamSearcher(LLM.instantiate_model(llm_path))
		print("######### Testing TCN with CTC prefix beam search")

		incorrect_chars = 0
		total_chars = 0
		incorrect_sequences = 0
		total_sequences = 0

		with torch.inference_mode():
			for features, labels, _, target_lengths in loader:
				features = features.to(device, non_blocking=True)
				logits = tcn(features)

				for sample_logits, label, target_length in zip(
					logits, labels, target_lengths,):

					sample_log_probabilities = torch.log_softmax(
						sample_logits, dim=-1).cpu().tolist()
					predicted_text = prefix_beam_search(
						sample_log_probabilities,
						beam_searcher)
					expected_text = "".join(chars[token] for token in label.tolist())

					incorrect_chars += editdistance.eval(expected_text, predicted_text)
					total_chars += int(target_length)
					incorrect_sequences += int(expected_text != predicted_text)
					total_sequences += 1

		character_accuracy = max(0.0, 1.0 - incorrect_chars / total_chars)
		word_accuracy = (max(0.0, 1.0 - incorrect_sequences / total_sequences))

		print(
			f"Character accuracy: {character_accuracy:.2%} "
			f"({incorrect_chars} edit(s) / {total_chars} reference characters)"
		)
		print(
			f"Sequence: {word_accuracy:.2%} "
			f"({incorrect_sequences} incorrect sequence(s) / {total_sequences} reference sequences)"
		)

if __name__ == "__main__":
	main()