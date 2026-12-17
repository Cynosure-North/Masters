"""Parse the raw data from the experiment, apply the relevant processing for each model, and save it to that model's data dir"""

from collections import defaultdict
import hashlib
from hmac import digest_size
from pathlib import Path
import numpy as np
from calibration import calibrate_hand
import Pose.data as pose
import Contact.data as contact
import Motion.data as motion
from collections import defaultdict


raw_data_folder = Path(r"H:\Research_Data\Morgana North(MHIT)\phase1")
models_root = Path(__file__).resolve().parent 
# pose_data_dir = models_root / "Pose" / "data" / "training"
contact_data_dir = models_root / "contact" / "data" / "3d"
contact_data_dir_simple = models_root / "contact" / "data" / "3d-simple"
motion_data_dir = models_root / "Motion" / "data" / "3d"
motion_data_dir_raw = models_root / "Motion" / "data" / "3d-raw"
motion_data_dir_no_diff = models_root / "Motion" / "data" / "3d-raw_no-diff"
# data_dirs = [pose_data_dir, contact_data_dir, contact_data_dir_simple, motion_data_dir, motion_data_dir_raw]
data_dirs = [motion_data_dir_no_diff]
cache_dir = models_root / "_cache"
cache_dir.mkdir(exist_ok=True)

typo_ratios = defaultdict(lambda: defaultdict(list))
# Surface error averages -- table: 11.83% cushion: 13.38% pipe: 23.19% legs: 20.05% 

def file_generator(data_folder):
	for participant in sorted(data_folder.iterdir()):

		
		if participant.name not in ["session_62a08473", "session_79fedad0", "session_85ad194a", "session_582f5770", "session_874f6161", "session_2474e5e5", "session_bdd5e9a9", "session_f81263ce", "session_fce7566b"]:
			continue

		for surface in sorted(participant.iterdir()):

			if surface.is_file():
				continue

			for split in ["train", "validation", "test"]:
				for folder in data_dirs:
					(folder / split / surface.stem).mkdir(parents=True, exist_ok=True)


			calibration_files = set(surface.glob("calibration_[0-9]*"))
			sentence_files = [
				path for path in sorted(surface.iterdir())
				if path.is_file() and path not in calibration_files and "_typo" not in path.stem]


			typo_ratios[participant.stem][surface.stem].append(
				len(list(surface.glob("*_typo"))) / len(sentence_files))


			def parse(files, filename=True):
				out = []
				for f in files:
					record = eval(f.read_text(), {"__builtins__": {}, "array": np.array})
					# I collected the frame timestamp, but I'm not using it at the moment so only grab the frames
					frames = np.asarray([frame for _, frame in record])
					if frames.ndim < 2:
						# Catches 0-length records
						# print(f"Zero length record: {f}")
						continue
					if len(frames) < 10:
						# There are a handful of ultra short frames, idk why. Skip those
						continue

					frames = np.delete(frames, [0, 1, 7, 8], axis=1)

					if filename:
						out.append((f.stem, frames))
					else:
						out.append(frames)
				return out

			# TODO: There are no calibrations for phase 2
			calibrations = parse(calibration_files, filename=False)
			sentences = parse(sentence_files)


			# filter outliers
			# There were incidents of people accidentally double triggering submit resulting in a <2 frame submission
			#  and also some situations in which people stopped to ask questions, chat, or take a break
			calibration_mean = sum([len(calibration) for calibration in calibrations])/len(calibrations)
			calibrations = [x for x in calibrations if (calibration_mean/5 < len(x) and len(x) < calibration_mean*3)]

			sentence_mean = sum([len(sentence[1]) for sentence in sentences])/len(sentences)
			sentences = [x for x in sentences if (sentence_mean/5 < len(x[1]) and len(x[1]) < sentence_mean*3)]

			yield calibrations, sentences, participant.stem, surface.stem

def preprocess():

	for calibrations, sentences, participant, surface in file_generator(raw_data_folder):

		calibration_cache_path = cache_dir / f"{participant}_{surface}.npy"
		if calibration_cache_path.exists():
			left_hand, right_hand = np.load(calibration_cache_path, allow_pickle=True)
			print(f"loaded saved_calibration {calibration_cache_path}")
		else:
			# Each hand is calibrated based on the fingertip positions
			try:
				left_hand_calibration, right_hand_calibration = \
					[x[:, :7] for x in calibrations], [x[:, 7:] for x in calibrations]
				left_hand, right_hand = \
					calibrate_hand(left_hand_calibration, surface), calibrate_hand(right_hand_calibration, surface)
				print(
					f"{participant}\t{surface} left_hand.shape: {type(left_hand.shape).__name__}"
					f"\t right_hand.shape: {type(right_hand.shape).__name__}")
				np.save(calibration_cache_path, [left_hand, right_hand])
			except:
				print(f"Error calibrating {participant}/{surface}")
				raise

		for sentence, frames in sentences:
			filename = f"{participant.split('_')[1]}_{sentence}"
			# pose.fit_scaler(frames)
			
			split = ["validation", "test", "validation", "test", "validation", "test",
			 "train", "train", "train", "train", "train"][
				 int(hashlib.sha256(filename.encode('utf-8')).hexdigest(), 16) % 10 ]
			output_file = Path(split, surface, f"{filename}.npy")

			if all([(folder / output_file).exists() for folder in data_dirs]):
				print(f"Skipping existing file: {output_file}")
				continue
				# It's fairly unlikely the code will get interrupted in between save statements
				# and if it does and one or two files aren't saved as training data it's not a huge
				# deal, so only checking one file is fine
			print(f"Processing {output_file}")

			# contact_frames = contact.transform(frames, left_hand, right_hand)
			# np.save(contact_data_dir / output_file, contact_frames)
			# # Simplified version only has UV coordinates of contact points and hand rest position
			# np.save(contact_data_dir_simple / output_file, contact_frames[:, :4])

			# np.save(motion_data_dir / output_file, motion.transform(frames, left_hand, right_hand))
			np.save(motion_data_dir_no_diff / output_file, frames)

	# for _, sentences, _, _ in file_generator(raw_data_folder):
	# 	for _, frames in sentences:
	# 		pose.fit_pca(frames)

	# for _, sentences, participant, surface in file_generator(raw_data_folder):
	# 	for sentence, frames in sentences:
	#
	# 		filename = f"{participant.split('_')[1]}_{sentence}"
	#		split = ["validation", "test", "validation", "test", "validation", "test",
	#		 "train", "train", "train", "train", "train"][rand.randint(0,9)]
	#
	# 		np.save(pose.transform(frames), pose_data_dir / surface / split / filename)
	# 		# Scaler and PCA need to be fit on the full training set before transforming the data

	# Save scaler and PCA values with the data
	# preprocess_checkpoint = pose.get_preprocessor_state()
	# np.save(preprocess_checkpoint, pose_data_dir / "preprocessor_params")

	# participant_avg = defaultdict(list)
	# surface_avg = defaultdict(list)

	# for participant, surface in typo_ratios.items():
	# 	for vals in surface.values():
	# 		surface_avg[surface].append(vals)
	# 		participant_avg[surface].append(vals)
	
	# message = "Surface error averages -- "
	# for k, v in surface_avg:
	# 	message += f"{k}: {sum(v) / len(v):.2%} "
	# print(message)

	# message = "Participant error averages -- "
	# for k, v in participant_avg:
	# 	message += f"{k}: {sum(v) / len(v):.2%} "
	# print(message)


if __name__ == "__main__":
	preprocess()

# Typo rates by participant
# 'session_2474e5e5': 'cushion': [0.0666],	'legs': [0.0],		'pipe': [0.1428],	'table': [0.0714]	= 0.0702
# 'session_32d94b77': 'cushion': [0.1470],	'legs': [0.2121],	'pipe': [0.1129],	'table': [0.125]	= 0.1492
# 'session_4931439e': 'cushion': [0.0408],	'legs': [0.0222],	'pipe': [0.1764],	'table': [0.0769]	= 0.0790
# 'session_582f5770': 'cushion': [0.0],		'legs': [0.0909],	'pipe': [0.0],		'table': [0.0652]	= 0.0390
# 'session_62a08473': 'cushion': [0.0952],	'legs': [0.0270],	'pipe': [0.3428],	'table': [0.0]		= 0.1162
# 'session_70617e90': 'cushion': [0.1616],	'legs': [0.2048],	'pipe': [0.17],		'table': [0.1931]	= 0.1823
# 'session_75a19362': 'cushion': [0.0666],	'legs': [0.0178],	'pipe': [0.2203],	'table': [0.06]		= 0.0911
# 'session_79fedad0': 'cushion': [0.2261],	'legs': [0.1875],	'pipe': [0.4081],	'table': [0.1475]	= 0.2423
# 'session_85ad194a': 'cushion': [0.3720],	'legs': [1.3333],	'pipe': [0.26],		'table': [0.2549]	= 0.5550
# 'session_874f6161': 'cushion': [0.1363],	'legs': [0.1176],	'pipe': [0.1052],	'table': [0.0806]	= 0.1099
# 'session_a2598998': 'cushion': [0.7647],	'legs': [0.0740],	'pipe': [0.1333],	'table': [1.0344]	= 0.5016
# 'session_bdd5e9a9': 'cushion': [0.1176],	'legs': [0.0483],	'pipe': [0.0],		'table': [0.0612]	= 0.0567
# 'session_c562cfdc': 'cushion': [0.0],		'legs': [0.0937		'pipe': [0.0222],	'table': [0.0]		= 0.0289
# 'session_f81263ce': 'cushion': [0.125],	'legs': [0.05],		'pipe': [0.6],		'table': [0.2777]	= 0.2631
# 'session_fce7566b': 'cushion': [0.1707],	'legs': [0.0526],	'pipe': [0.5],		'table': [0.1489]	= 0.2180

# Typo rates by surface
# cushion	.1660
# legs		.1688
# pipe		.2129
# table		.1731


# Errors noticed while visualising data
# session_32d94b77 - allegedly the wrists are four metres from the fingertips
# session_62a08473   wrist vectors point quite steeply up
# session_75a19362 - allegedly the wrists are four metres from the fingertips
# session_79fedad0   wrist vectors point quite steeply up
# session_85ad194a   wrist vectors point quite steeply up
# session_582f5770   plane not flat
# session_874f6161   plane not flat, wrist vectors in plane
# session_2474e5e5   wrist vectors point akimbo
# session_70617e90 - allegedly the wrists are four metres from the fingertips
# session_4931439e - allegedly the wrists are four metres from the fingertips
# session_a2598998 - allegedly the wrists are four metres from the fingertips
# session_bdd5e9a9   no right wrist vector
# session_c562cfdc - allegedly the wrists are four metres from the fingertips
# session_f81263ce - wrist vectors point about 45deg off to the left
# session_fce7566b - wrists are facing in opposite directions and frequent wrist vector dropouts
#
# Fingertips only visualisation
# session_32d94b77 - all points in a line
# session_62a08473 
# session_75a19362 - all points in a line
# session_79fedad0 
# session_85ad194a 
# session_582f5770 
# session_874f6161 
# session_2474e5e5 
# session_70617e90 - all points in a line
# session_4931439e - all points in a line
# session_a2598998 - all points in a line
# session_bdd5e9a9
# session_c562cfdc - all points in a line
# session_f81263ce
# session_fce7566b - left hand at weird angle (could help overfitting?)

####################################

def dataframe_parser(path):
	"""Return per-frame landmarks and angles; accept wrist markers within 15 cm opposite the fingers."""
	import importlib.util
	import pandas as pd

	visualisation_path = Path(__file__).resolve().parent.parent / "Experiment" / "visualisation.py"
	spec = importlib.util.spec_from_file_location("experiment_visualisation", visualisation_path)
	if spec is None or spec.loader is None:
		raise ImportError(f"Unable to load visualisation helpers from {visualisation_path}")
	visualisation = importlib.util.module_from_spec(spec)
	spec.loader.exec_module(visualisation)

	description, records = visualisation.load_capture(path)
	columns = ["frame_number", "timestamp"]
	for hand in visualisation.HANDS:
		columns.extend(f"{hand}_{point}_{axis}" for point in ("wrist", "root") for axis in "xyz")
		for finger in visualisation.FINGERS:
			columns.extend(
				f"{hand}_{finger}_{point}_{axis}"
				for point in ("knuckle", "fingertip")
				for axis in "xyz"
			)
			columns.append(f"{hand}_{finger}_angle_rad")

	rows = []
	for frame_index, (timestamp, frame) in enumerate(records):
		row = {column: np.nan for column in columns}
		row["frame_number"] = getattr(getattr(frame, "prefix", None), "frame_number", frame_index)
		row["timestamp"] = timestamp
		for hand, skeleton in visualisation.find_hand_skeletons(frame, description).items():
			if skeleton is None or len(skeleton.rigid_bodies) <= 15:
				continue

			rigid_bodies = skeleton.rigid_bodies
			if not rigid_bodies[0].tracking_valid:
				continue

			root = np.asarray(rigid_bodies[0].pos, dtype=float)
			root_rotation = visualisation.quat_to_matrix(rigid_bodies[0].rot)
			for axis, coordinate in zip("xyz", root):
				row[f"{hand}_root_{axis}"] = coordinate

			fingertips = visualisation.fingertips_from_skeleton(skeleton, hand)
			hand_direction = np.mean(fingertips - root, axis=0)
			markers = np.asarray(frame.unlabeled_marker_pos, dtype=float)
			wrist = None
			if len(markers) and np.linalg.norm(hand_direction):
				marker_vectors = markers - root
				distances = np.linalg.norm(marker_vectors, axis=1)
				opposite_to_fingers = marker_vectors @ hand_direction < 0
				valid_markers = (distances <= 0.15) & opposite_to_fingers
				if np.any(valid_markers):
					valid_indices = np.flatnonzero(valid_markers)
					wrist = markers[valid_indices[np.argmin(distances[valid_indices])]]

			if wrist is not None:
				for axis, coordinate in zip("xyz", wrist):
					row[f"{hand}_wrist_{axis}"] = coordinate

			for finger, fingertip in zip(visualisation.FINGERS, fingertips):
				chain = visualisation.FINGER_CHAINS[finger]
				position = root
				rotation = root_rotation
				knuckle = None
				for bone_index in chain:
					bone = rigid_bodies[bone_index]
					position = position + rotation @ np.asarray(bone.pos, dtype=float)
					rotation = rotation @ visualisation.quat_to_matrix(bone.rot)
					if bone_index == chain[0]:
						knuckle = position

				for point, coordinates in (("knuckle", knuckle), ("fingertip", fingertip)):
					for axis, coordinate in zip("xyz", coordinates):
						row[f"{hand}_{finger}_{point}_{axis}"] = coordinate

				if wrist is not None:
					wrist_to_root = root - wrist
					root_to_knuckle = knuckle - root
					lengths = np.linalg.norm(wrist_to_root) * np.linalg.norm(root_to_knuckle)
					if lengths:
						cosine = np.dot(wrist_to_root, root_to_knuckle) / lengths
						row[f"{hand}_{finger}_angle_rad"] = np.arccos(np.clip(cosine, -1.0, 1.0))

		rows.append(row)

	return pd.DataFrame(rows, columns=columns)

def correlate_keyboard_contacting_frames(fingertip_positions, keystroke_log):
	"""Match in-range keypresses to frames; return rows, matched text, and omitted-key count."""
	import datetime as dt
	import pandas as pd

	if not isinstance(fingertip_positions, pd.DataFrame):
		raise TypeError("fingertip_positions must be a pandas DataFrame")
	if "timestamp" not in fingertip_positions.columns:
		raise ValueError("fingertip_positions must have a 'timestamp' column")
	if keystroke_log is None:
		raise TypeError("keystroke_log must be an iterable of (timestamp, character) pairs")

	presses = list(keystroke_log)
	for index, press in enumerate(presses):
		if not isinstance(press, (tuple, list)) or len(press) != 2:
			raise ValueError(f"keystroke_log entry {index} must be a (timestamp, character) pair")
		if not isinstance(press[1], str):
			raise TypeError(f"keystroke_log entry {index} has a non-string character")

	frame_columns = list(fingertip_positions.columns)
	result_columns = ["keystroke_timestamp", "character"] + [
		column for column in frame_columns if column not in {"keystroke_timestamp", "character"}
	]
	if fingertip_positions.empty or not presses:
		return pd.DataFrame(columns=result_columns), "", len(presses)

	def parse_timestamp(value):
		missing = pd.isna(value)
		if isinstance(missing, (bool, np.bool_)) and missing:
			raise ValueError("timestamps cannot be missing")
		if isinstance(value, np.datetime64):
			value = pd.Timestamp(value).to_pydatetime()
		if isinstance(value, (int, float, np.integer, np.floating)) and not isinstance(value, (bool, np.bool_)):
			value = float(value)
			if not np.isfinite(value):
				raise ValueError(f"invalid numeric timestamp: {value!r}")
			return value
		if isinstance(value, dt.datetime):
			return value
		if isinstance(value, dt.time):
			return value
		if isinstance(value, str):
			try:
				return dt.datetime.fromisoformat(value)
			except ValueError:
				try:
					return dt.time.fromisoformat(value)
				except ValueError as error:
					raise ValueError(f"invalid timestamp: {value!r}") from error
		raise TypeError(f"unsupported timestamp type: {type(value).__name__}")

	frame_stamps = [parse_timestamp(value) for value in fingertip_positions["timestamp"]]
	key_stamps = [parse_timestamp(timestamp) for timestamp, _ in presses]
	frame_numeric = all(isinstance(value, float) for value in frame_stamps)
	keys_numeric = all(isinstance(value, float) for value in key_stamps)

	if frame_numeric and keys_numeric:
		frame_times = frame_stamps
		key_times = key_stamps
	elif frame_numeric or keys_numeric:
		raise ValueError("frame and keystroke timestamps must use compatible numeric or clock formats")
	else:
		frame_has_date = any(isinstance(value, dt.datetime) for value in frame_stamps)

		def as_time(value):
			return value.time() if isinstance(value, dt.datetime) else value

		if frame_has_date:
			reference = next(value for value in frame_stamps if isinstance(value, dt.datetime))
			frame_datetimes = [
				value if isinstance(value, dt.datetime) else dt.datetime.combine(reference.date(), value)
				for value in frame_stamps
			]
		else:
			base_date = dt.date(2000, 1, 1)
			frame_datetimes = []
			day_offset = 0
			previous_seconds = None
			for value in frame_stamps:
				clock = as_time(value)
				seconds = clock.hour * 3600 + clock.minute * 60 + clock.second + clock.microsecond / 1_000_000
				if previous_seconds is not None and previous_seconds - seconds > 12 * 3600:
					day_offset += 1
				frame_datetimes.append(
					dt.datetime.combine(base_date + dt.timedelta(days=day_offset), clock)
				)
				previous_seconds = seconds
			reference = frame_datetimes[0]

		def datetime_microseconds(value):
			if value.utcoffset() is not None:
				value = value.astimezone(dt.timezone.utc).replace(tzinfo=None)
			seconds = (
				value.toordinal() * 86400
				+ value.hour * 3600
				+ value.minute * 60
				+ value.second
			)
			return seconds * 1_000_000 + value.microsecond

		frame_times = [datetime_microseconds(value) for value in frame_datetimes]
		frame_start, frame_end = min(frame_times), max(frame_times)
		date_start = min(value.date() for value in frame_datetimes) - dt.timedelta(days=1)
		date_end = max(value.date() for value in frame_datetimes) + dt.timedelta(days=1)
		reference_timezone = reference.tzinfo
		key_times = []
		for stamp in key_stamps:
			if isinstance(stamp, dt.datetime) and frame_has_date:
				key_times.append(datetime_microseconds(stamp))
				continue

			clock = as_time(stamp)
			if clock.tzinfo is None and reference_timezone is not None:
				clock = clock.replace(tzinfo=reference_timezone)
			candidates = []
			candidate_date = date_start
			while candidate_date <= date_end:
				candidates.append(datetime_microseconds(dt.datetime.combine(candidate_date, clock)))
				candidate_date += dt.timedelta(days=1)

			midpoint = (frame_start + frame_end) // 2
			key_times.append(min(
				candidates,
				key=lambda value: (
					max(frame_start - value, 0, value - frame_end),
					abs(value - midpoint),
				),
			))

	matched_rows = []
	matched_characters = []
	frame_start, frame_end = min(frame_times), max(frame_times)
	for (original_timestamp, character), timestamp in zip(presses, key_times):
		if timestamp < frame_start or timestamp > frame_end:
			continue
		frame_index = min(range(len(frame_times)), key=lambda index: abs(frame_times[index] - timestamp))
		row = fingertip_positions.iloc[frame_index].to_dict()
		row["keystroke_timestamp"] = original_timestamp
		row["character"] = character
		matched_rows.append(row)
		matched_characters.append(character)

	return (
		pd.DataFrame(matched_rows, columns=result_columns),
		"".join(matched_characters),
		len(presses) - len(matched_rows),
	)

####################################

# TODO: I'll want to fit a shape from finger positions at the point of contact
# TODO: I'll want to filter out the samples in which people were clearly practicing/messing with the keyboard