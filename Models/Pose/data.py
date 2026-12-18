import csv
import torch
from pathlib import Path
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA

chars = ['a', 'b', 'c', 'd', 'e', 'f', 'g', 'h', 'i', 'j', 'k', 'l', 'm', 'n', 'o', 'p', 'q', 'r', 's', 't', 'u', 'v', 'w', 'x', 'y', 'z', ' ']
SEED = 0

finger_list = ["l_little", "l_ring", "l_middle", "l_index", "l_thumb", "r_little", "r_ring", "r_middle", "r_index", "r_thumb"]
finger_to_keys = {
	"l_little": "qaz",
	"l_ring": "qazwsxe",
	"l_middle": "wsxedcrx",
	"l_index": "edcrfvtgbyh",
	"l_thumb": " ",
	"r_thumb": " ",
	"r_index": "yhbujnikm",
	"r_middle": "uikmol",
	"r_ring": "ikolp",
	"r_little": "lp" }

# key_to_finger = {}
# for char in 'abcdefghijklmnopqrstuvwxyz':
# 	tmp = []
# 	for key, value in finger_to_keys.items():
# 		if char in value:
# 			tmp.append(key)
# 	key_to_finger[char] = tmp

class PoseDataset(torch.utils.data.Dataset):
	"""Dataset of individual keypresses from a generated train/val/test CSV."""

	def __init__(self, path):
		self.path = Path(path)
		self.feature_columns = [f"feature_{i}" for i in range(25)]
		self.features = []
		self.fingers = []
		self.labels = []

		weird_finger_assignments = 0
		log_weird_presses = False

		with self.path.open("r", newline="", encoding="utf-8-sig") as file:
			reader = csv.DictReader(file)
			required = {"label", "finger", *self.feature_columns}
			missing = required - set(reader.fieldnames or ())
			if missing:
				raise ValueError(
					f"{self.path} is missing columns: {', '.join(sorted(missing))}"
				)

			for row_number, row in enumerate(reader, start=2):
				label = row["label"]
				if label not in chars:
					raise ValueError(
						f"{self.path}, row {row_number}: unknown label {label!r}"
					)

				try:
					features = [float(row[column]) for column in self.feature_columns]
				except (TypeError, ValueError) as err:
					raise ValueError(
						f"{self.path}, row {row_number}: invalid feature value"
					) from err

				finger = row['finger']

				try:
					self.labels.append(finger_to_keys[finger].index(label))
					self.features.append(features)
					self.fingers.append(finger)
				except ValueError:
					weird_finger_assignments += 1
					if log_weird_presses: print(f"Someone pressed {label} with {finger}")

		self.features = torch.tensor(self.features, dtype=torch.float32).reshape(-1, 25)
		self.labels = torch.tensor(self.labels, dtype=torch.long)

		if log_weird_presses: print(f"There were {weird_finger_assignments} times someone pressed a button with an unusual finger, which is {(weird_finger_assignments/(len(self.labels) + weird_finger_assignments)):.2%} of the total dataset")

	def __len__(self):
		return len(self.labels)

	def __getitem__(self, idx):
		return self.labels[idx], self.fingers[idx], self.features[idx]


####################################

scaler = None
pca = None

def fit_scaler(train_data):
	vectors = _frames_to_vectors(train_data)

	global scaler
	if scaler is None:
		scaler = StandardScaler()

	scaler.partial_fit(vectors)

def fit_pca(train_data, n_components=25):
	vectors = _frames_to_vectors(train_data)
	scaled = scaler.transform(vectors)
	component_count = min(n_components, scaled.shape[1])
	if scaled.shape[0] < component_count:
		raise ValueError(
			f"PCA needs at least {component_count} training contact frames; got {scaled.shape[0]}"
		)

	global pca
	pca = PCA(n_components=component_count)
	pca.fit(scaled)

def fit_preprocessor(train_data, n_components=25):
	"""Fit scaling and PCA once on the training contact events."""
	vectors = _frames_to_vectors(train_data)
	if not len(vectors):
		raise ValueError("Cannot fit the pose preprocessor without training contact frames")
	component_count = min(n_components, vectors.shape[1])
	if vectors.shape[0] < component_count:
		raise ValueError(
			f"PCA needs at least {component_count} training contact frames; got {vectors.shape[0]}"
		)
	global scaler, pca
	scaler = StandardScaler().fit(vectors)
	pca = PCA(n_components=component_count).fit(scaler.transform(vectors))

def get_preprocessor_state():
	return {
		"scaler": {
			"mean": np.asarray(scaler.mean_, dtype=np.float32).tolist(),
			"scale": np.asarray(scaler.scale_, dtype=np.float32).tolist(),
			"var": np.asarray(scaler.var_, dtype=np.float32).tolist(),
		},
		"pca": {
			"mean": np.asarray(pca.mean_, dtype=np.float32).tolist(),
			"components": np.asarray(pca.components_, dtype=np.float32).tolist(),
			"explained_variance": np.asarray(pca.explained_variance_, dtype=np.float32).tolist(),
			"n_components": int(pca.n_components_),
		},
	}

def load_preprocessor_state(state=None):
	if state is None:
		params_path = Path(__file__).parent / "data" / "preprocessor_params.npy"
		state = np.load(params_path, allow_pickle=True).item()
	elif isinstance(state, (str, Path)):
		state = np.load(state, allow_pickle=True).item()
	global scaler, pca

	scaler = StandardScaler()
	scaler.mean_ = np.asarray(state["scaler"]["mean"], dtype=np.float32)
	scaler.scale_ = np.asarray(state["scaler"]["scale"], dtype=np.float32)
	scaler.var_ = np.asarray(state["scaler"]["var"], dtype=np.float32)
	scaler.n_features_in_ = len(scaler.mean_)

	pca = PCA(n_components=int(state["pca"]["n_components"]))
	pca.mean_ = np.asarray(state["pca"]["mean"], dtype=np.float32)
	pca.components_ = np.asarray(state["pca"]["components"], dtype=np.float32)
	pca.explained_variance_ = np.asarray(state["pca"]["explained_variance"], dtype=np.float32)
	pca.n_features_in_ = len(pca.mean_)

def frame_to_vectors(frame, test=False):
	if test:
		# Use the midpoint between the two wrist markers.
		wrist = (frame[10] + frame[11]) / 2.0
		finger_pairs = (
			(frame[0], frame[1], wrist),  # Little
			(frame[2], frame[3], wrist),  # Ring
			(frame[4], frame[5], wrist),  # Middle
			(frame[6], frame[7], wrist),  # Index
			(frame[8], frame[9], wrist) ) # Thumb
	else:
		# Phase-2 frames are rows from parse_dataframe, with landmarks stored in
		# named XYZ columns. Contact rows identify which hand was used.
		hand = frame.get("hand")
		if hand not in {"left", "right"}:
			raise ValueError("frame must identify the contacting hand as 'left' or 'right'")

		hand_prefix = f"{hand}_hand"

		def landmark(name):
			return np.asarray(
				[frame[f"{hand_prefix}_{name}_{axis}"] for axis in "xyz"],
				dtype=np.float32,
			)

		wrist = landmark("wrist")
		finger_pairs = tuple(
			(landmark(f"{finger}_knuckle"), landmark(f"{finger}_fingertip"), wrist)
			for finger in ("little", "ring", "middle", "index", "thumb")
		)

	vectors = []
	for knuckle, fingertip, wrist in finger_pairs:
		# MF points from the knuckle to the fingertip; MW points to the wrist.
		mf = fingertip - knuckle
		mw = wrist - knuckle
		vectors.append(np.concatenate([mf, mw]))

	return np.asarray(vectors, dtype=np.float32).reshape(-1)

def _frames_to_vectors(frames):
	if isinstance(frames, dict) or (hasattr(frames, "get") and not hasattr(frames, "columns")):
		frames = [frames]
	else:
		array = np.asarray(frames)
		if array.ndim == 1 and array.size == 30 and array.dtype != object:
			return array.astype(np.float32, copy=False).reshape(1, 30)
		if array.ndim == 2 and array.shape[1] == 30 and array.dtype != object:
			return array.astype(np.float32, copy=False)
		frames = list(frames)
	if not frames:
		return np.empty((0, 30), dtype=np.float32)
	return np.stack([frame_to_vectors(frame) for frame in frames])

def _pose_adjustment(frame):
	if not hasattr(scaler, "mean_"):
		raise ValueError("Scaler has not been fitted")
	if not hasattr(pca, "components_"):
		raise ValueError("PCA has not been fitted")
	return pca.transform(scaler.transform(frame_to_vectors(frame).reshape(1, -1)))[0]

def transform(frames):
	vectors = _frames_to_vectors(frames)
	if not hasattr(scaler, "mean_"):
		raise ValueError("Scaler has not been fitted")
	if not hasattr(pca, "components_"):
		raise ValueError("PCA has not been fitted")
	return pca.transform(scaler.transform(vectors))

def interactive_transform(frame):
	return _pose_adjustment(frame)
