# Modified version of this code
# https://zhaozeyu1995.github.io/CTC-Prefix-Beam-Search-Decoding-Algorithm-with-Language-Model/
# https://medium.com/corti-ai/ctc-networks-and-language-models-prefix-beam-search-explained-c11d1ee23306

from collections import defaultdict, deque
import editdistance
import math
import re
import numpy as np
import torch
from pathlib import Path
from torch.utils.data import DataLoader
import enchant

from data import chars, MotionDataset
import TCN



alphabet = chars + ['-']	# CTC blank (last column)
char_to_index = {character: index for index, character in enumerate(alphabet)}
UK = enchant.Dict("en_UK")


def _logaddexp(left, right):
	if left == -math.inf:
		return right
	if right == -math.inf:
		return left
	maximum = max(left, right)
	return maximum + math.log1p(math.exp(min(left, right) - maximum))


class BeamSearcher:
	def __init__(self, language_model):
		if language_model is None:
			raise ValueError("language_model is required")
		self.llm = language_model

		self.prev_Pb = defaultdict(lambda: -math.inf)
		self.prev_Pnb = defaultdict(lambda: -math.inf)
		self.prev_Pb[''] = 0.0
		self.previous_prefixes = None

	def incremental_prefix_beam_search(
		self,
		ctc,
		*,
		beam_width=100,
		alpha=1.5,
		beta=3,
		prune=0.001,
		convergence_delay=6
	):
		"""
		Args:
			ctc (array): Normalized log probabilities for the latest frame, in decoder alphabet order.
			beam_width (int): Keep the n most likely candidates at each timestep.
			alpha (float): The language model weight. Should usually be between 0 and 1.
			beta (float): The language model compensation term. The higher the 'alpha', the higher the 'beta'.
			prune (float): Probability threshold for extending prefixes.

		Returns:
			string: The decoded CTC output.
		"""

		if self.previous_prefixes is None:
			self.previous_prefixes = deque(maxlen=(convergence_delay if convergence_delay != 0 else 1))
			self.previous_prefixes.append([''])

		pruned_alphabet = [
			character for character, value in zip(alphabet, ctc)
			if value > math.log(prune)
		]

		Pb = defaultdict(lambda: -math.inf)
		Pnb = defaultdict(lambda: -math.inf)
		blank_log_prob = ctc[-1]

		lm_candidates = list(dict.fromkeys(		# Precalculate lm probabilities in batches
			(prefix + c).strip()
			for prefix in self.previous_prefixes[-1]
			for c in pruned_alphabet
			if c != '-' and not (prefix and c == prefix[-1])
			and len(prefix.replace(' ', '')) > 0 and c == ' '
		))
		lm_log_probabilities = dict(zip(
			lm_candidates,
			self.llm.get_word_log_probabilities(lm_candidates),
		))

		def add_log_score(scores, prefix, score):
			if score != -math.inf:
				scores[prefix] = _logaddexp(scores[prefix], score)

		for prefix in self.previous_prefixes[-1]:
			for c in pruned_alphabet:
				char_log_prob = ctc[char_to_index[c]]
				extended = prefix + c

				# Extending with a blank
				if c == '-':
					prefix_log_prob = _logaddexp(
						self.prev_Pb[prefix], self.prev_Pnb[prefix])
					add_log_score(
						Pb, prefix, blank_log_prob + prefix_log_prob)
				
				else:
					if (not prefix and c == " ") or (prefix and extended[-1] == prefix[-1] == " "):
						add_log_score(Pnb, prefix, self.prev_Pnb[prefix])
						add_log_score(Pb, prefix, self.prev_Pb[prefix])
						continue

					# Extending with the self.previous character
					elif prefix and c == prefix[-1]:
						add_log_score(
							Pnb, extended,
							char_log_prob + self.prev_Pb[prefix])
						add_log_score(
							Pnb, prefix,
							char_log_prob + self.prev_Pnb[prefix])

					# Extending with space/end character - triggers LM likelihood check
					elif len(prefix.replace(' ', '')) > 0 and c == ' ':
						lm_log_prob = lm_log_probabilities[extended.strip()]
						prefix_log_prob = _logaddexp(
							self.prev_Pb[prefix], self.prev_Pnb[prefix])
						add_log_score(
							Pnb, extended,
							char_log_prob + prefix_log_prob + alpha * lm_log_prob)
					# Extending with any other character
					else:
						prefix_log_prob = _logaddexp(
							self.prev_Pb[prefix], self.prev_Pnb[prefix])
						add_log_score(
							Pnb, extended, char_log_prob + prefix_log_prob)

					# Make use of discarded prefixes if they're available
					if extended not in self.previous_prefixes[-1]:
						previous_log_prob = _logaddexp(
							self.prev_Pb[extended], self.prev_Pnb[extended])
						add_log_score(
							Pb, extended,
							blank_log_prob + previous_log_prob)
						add_log_score(
							Pnb, extended,
							char_log_prob + self.prev_Pnb[extended])

		current_prefixes = {
			prefix: _logaddexp(Pb[prefix], Pnb[prefix])
			for prefix in Pb.keys() | Pnb.keys()
		}

		# if not all([UK.check(word) for word in [x.strip().rsplit(" ", 1)[1] for x in current_prefixes.keys() if " " in x.strip() and x[-1] == " "]]):
		# 	print(current_prefixes)
		
		# Select most probable prefixes
		word_count = lambda l: re.findall(r'\w+\s', l)
		scorer = lambda l: current_prefixes[l] + math.log(
			(len(word_count(l)) + 1) ** beta)
		ranked_prefixes = sorted(current_prefixes, key=scorer, reverse=True)

		if convergence_delay == 0:
			self.prev_Pb, self.prev_Pnb = Pb, Pnb
			current_prefixes = ranked_prefixes[:min(beam_width, len(ranked_prefixes))]
			self.previous_prefixes.append(current_prefixes)
			# print(self.previous_prefixes[-1])			
			return current_prefixes[0].strip()

		# Force convergence
		if len(self.previous_prefixes) < convergence_delay:
			self.prev_Pb, self.prev_Pnb = Pb, Pnb
			current_prefixes = sorted(current_prefixes, key=scorer, reverse=True)
			self.previous_prefixes.append(current_prefixes[:min(beam_width, len(current_prefixes))])
			return ''

		# The reason I select prefixes from convergence_delay frames ago is because in the prefixes from
		# this frame I can't tell when each character was added, so I can't select a stable sub-prefix
		irrelevance = {}
		max_log_probability = max(current_prefixes.values())
		for old_prefix in self.previous_prefixes[0]:
			score = 0
			for new_prefix in current_prefixes:
				levenshtein = editdistance.eval(old_prefix, new_prefix)
				relative_probability = math.exp(
					current_prefixes[new_prefix] - max_log_probability)
				score += relative_probability * levenshtein
			irrelevance[old_prefix] = score * (len(old_prefix) ** beta)
		converged_prefix = min(irrelevance)

		# Drop dead paths
		self.prev_Pb = defaultdict(lambda: -math.inf)
		self.prev_Pnb = defaultdict(lambda: -math.inf)
		for k, v in Pb.items():
			if k.startswith(converged_prefix):
				self.prev_Pb[k] = v
		for k, v in Pnb.items():
			if k.startswith(converged_prefix):
				self.prev_Pnb[k] = v
		current_prefixes = {k: v for k, v in current_prefixes.items() if k.startswith(converged_prefix)}

		current_prefixes = sorted(current_prefixes, key=scorer, reverse=True)[:min(beam_width, len(current_prefixes))]
		self.previous_prefixes.append(current_prefixes)

		return self.previous_prefixes[0][0].strip()

	def reset(self):
		self.previous_prefixes = None
		self.prev_Pb = defaultdict(lambda: -math.inf)
		self.prev_Pnb = defaultdict(lambda: -math.inf)
		self.prev_Pb[''] = 0.0

def prefix_beam_search(ctc, beam_searcher, **kwargs):
	"""Decode a complete CTC sequence """
	final_output = ''
	for frame in ctc:
		final_output = beam_searcher.incremental_prefix_beam_search(
			frame, convergence_delay=0, **kwargs)

	beam_searcher.reset()
	return final_output
	
def tune_alpha_beta(
	ctc_sequences,
	labels,
	language_model,
	*,
	alpha_values=(0, 0.01, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9),
	beta_values=(0, 1, 3, 5, 7, 9, 11, 13),
):
	""" Grid-search decoder weights on arrays or sentence-named .npy exports """

	if ctc_sequences is None:
		raise ValueError("CTC sequences are required")
	if labels is None:
		raise ValueError("texts are required")
	if not labels:
		raise ValueError("At least one CTC sequence is required for tuning")
	# if len(ctc_sequences) != len(texts):
	# 	raise ValueError("ctc_sequences and texts must have the same length.")


	beam_searcher = BeamSearcher(language_model)
	best_result = (99999, -1, -1)

	for alpha in alpha_values:
		for beta in beta_values:
			score = sum(
				editdistance.eval(
					prefix_beam_search(ctc, beam_searcher, alpha=alpha, beta=beta),
					expected)
				for ctc, expected in zip(ctc_sequences, labels))
			total_chars = sum([len(l) for l in labels])

			print(f"alpha: {alpha:<4g} beta: {beta:<2g} - edit distance: {score}/{total_chars}")

			if score < best_result[0]:
				print(f"new best - {score}")
				best_result = (score, alpha, beta)

	return (best_result[1], best_result[2], best_result[0])


def run_tuning():
	import LLM
	project_dir = Path(__file__).resolve().parent

	if False:
		print("Using pregenerated CTC output")
		data_path = project_dir / "data" / "beamsearch_test"
		ctc_outputs, ctc_labels = _load_sentence_named_ctc(data_path)
	else:
		print("Using TCN output")

		llm_path = project_dir / "trained" / "best_LLM.pth"
		tcn_path = project_dir / "trained" / "best_TCN_3d-raw.pth"
		data_path = project_dir / "data" / "3d-raw" / "train"

		tcn = TCN.instantiate_model(tcn_path).eval()
		device = next(tcn.parameters()).device
		loader_kwargs = {"batch_size": 64, "num_workers": 2, "pin_memory": True}
		loader = DataLoader(
			MotionDataset(data_path, augment=False),
			collate_fn=TCN.collate_batch,
			**loader_kwargs)

		ctc_outputs = []
		ctc_labels = []
		for batch in loader:
			features, labels, _, _ = batch
			logits = tcn(features.to(device, non_blocking=True))

			for sample_logits, label in zip(logits, labels):
				sample_log_probabilities = torch.log_softmax(
					sample_logits, dim=-1).cpu().tolist()

				ctc_outputs.append(sample_log_probabilities)
				ctc_labels.append(label)

			if len(ctc_labels) > 100:
				break

		print("Data loaded, running sweep")

	language_model = LLM.instantiate_model(llm_path)

	alpha, beta, score = tune_alpha_beta(ctc_outputs, ctc_labels, language_model)

	with open(llm_path.with_name("beamsearch_tuning_params.txt"), 'w') as file:
		file.write(f"alpha: {alpha}, beta: {beta}, edit distance: {score}")

	print(f"Best alpha: {alpha}")
	print(f"Best beta: {beta}")
	print(f"Best result (correct characters/total characters): {score:.2%}")

def greedy_decoder(ctc):
	# Collapse repeating characters
	arg_max = np.argmax(ctc, axis=1)
	repeat_filter = arg_max[1:] != arg_max[:-1]
	repeat_filter = np.concatenate([[True], repeat_filter])
	collapsed = arg_max[repeat_filter]

	# discard blank tokens (the blank is always last in the alphabet)
	blank_filter = np.where(collapsed < (len(alphabet) - 1))[0]
	final_sequence = collapsed[blank_filter]
	full_decode = ''.join([alphabet[letter_idx] for letter_idx in final_sequence])
	return full_decode.strip()


def _load_sentence_named_ctc(test_dir):
	"""Load filename-labeled wav2vec arrays as decoder-ordered log probabilities."""
	import torchaudio

	test_dir = Path(test_dir)
	if not test_dir.is_dir():
		raise FileNotFoundError(f"CTC test directory not found: {test_dir}")

	# This isn't great (maybe I'm doing something wrong), but it's good enough for testing
	model_labels = torchaudio.pipelines.WAV2VEC2_ASR_BASE_10M.get_labels()
	beam_alphabet = alphabet
	beam_indices = {character: index for index, character in enumerate(beam_alphabet)}
	ctc_files = sorted(test_dir.glob("*.npy"))
	if not ctc_files:
		raise FileNotFoundError(f"No .npy CTC arrays found in: {test_dir}")

	ctc_sequences = []
	texts = []
	for example_file in ctc_files[:30]:
		model_ctc = np.load(example_file, allow_pickle=False)
		if model_ctc.ndim != 2 or model_ctc.shape[1] != len(model_labels):
			raise ValueError(
				f"Expected a (time, {len(model_labels)}) CTC array in {example_file}; "
				f"got shape {model_ctc.shape}")

		# Wav2vec uses blank-first uppercase labels; the local decoder uses
		# lowercase labels and places blank last. Fold unsupported symbols into blank.
		ctc = np.zeros((model_ctc.shape[0], len(beam_alphabet)), dtype=np.float32)
		for model_index, label in enumerate(model_labels):
			if label == "-":
				beam_index = beam_indices["-"]
			elif label == "|":
				beam_index = beam_indices[" "]
			else:
				beam_index = beam_indices.get(label.lower(), beam_indices["-"])
			ctc[:, beam_index] += model_ctc[:, model_index]

		# gen.py suffixes repeated transcript filenames with _2, _3, etc.
		text = re.sub(r"_\d+$", "", example_file.stem)
		ctc_sequences.append(np.log(
			ctc,
			out=np.full_like(ctc, -np.inf),
			where=ctc > 0,
		))
		normalized_text = "".join(
			character if character in chars else " "
			for character in text.lower())
		texts.append(" ".join(normalized_text.split()))

	return ctc_sequences, texts


def test():
	llm_path = Path(__file__).resolve().parent / "trained" / "best_LLM.pth"
	test_dir = Path(__file__).resolve().parent / "data" / "beamsearch_test"
	ctc_sequences, texts = _load_sentence_named_ctc(test_dir)

	import LLM
	language_model = LLM.instantiate_model(llm_path)
	beam_searcher = BeamSearcher(language_model)
	for ctc, expected_text in zip(ctc_sequences, texts):
		pbs = prefix_beam_search(ctc, beam_searcher, beam_width=100)
		ed = editdistance.eval(pbs, expected_text)
		print()
		print(f"My Prefix Beam Search: {pbs}")
		print(f"Greedy decoder:        {greedy_decoder(ctc)}")
		print(f"Reference text:        {expected_text}")
		print(f"PBS-ref edit distance: {ed:>2g}/{len(expected_text):<3g} = {ed/len(expected_text):.4f}")
	

if __name__ == "__main__":
	test()
	