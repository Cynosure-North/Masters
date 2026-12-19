"""Parse the raw data from the experiment, apply the relevant processing for each model, and save it to that model's data dir"""

from collections import defaultdict
import csv
import hashlib
from hmac import digest_size
import logging
from pathlib import Path
import numpy as np
from calibration import calibrate_hand, simple_calibration
import Pose.data as pose
import Contact.data as contact
import Motion.data as motion
from collections import defaultdict
import json
import importlib.util
import pandas as pd
import datetime as dt
import editdistance
import time


raw_data_folder = Path(r"H:\Research_Data\Morgana North(MHIT)\phase1")
phase2_raw_data_folder = Path(r"H:\Research_Data\Morgana North(MHIT)\phase2")
models_root = Path(__file__).resolve().parent 
pose_data_dir = models_root / "Pose" / "data"
contact_data_dir = models_root / "contact" / "data" / "3d"
contact_data_dir_simple = models_root / "contact" / "data" / "3d-simple"
motion_data_dir = models_root / "Motion" / "data" / "3d"
motion_data_dir_raw = models_root / "Motion" / "data" / "3d-raw"
motion_data_dir_no_diff = models_root / "Motion" / "data" / "3d-raw_no-diff"
data_dirs = [pose_data_dir, contact_data_dir, contact_data_dir_simple, motion_data_dir, motion_data_dir_raw]
cache_dir = models_root / "_cache"
cache_dir.mkdir(exist_ok=True)
processing_log_path = models_root / "data_processing_errors.log"
processing_logger = logging.getLogger("models.data_processing")
processing_logger.setLevel(logging.WARNING)
processing_logger.propagate = False


def log_processing_issue(message):
	log_path = str(processing_log_path.resolve())
	if not any(
		getattr(handler, "baseFilename", None) == log_path
		for handler in processing_logger.handlers
	):
		handler = logging.FileHandler(processing_log_path, encoding="utf-8")
		handler.setFormatter(logging.Formatter(
			"%(asctime)s %(levelname)s %(message)s"
		))
		processing_logger.addHandler(handler)
	processing_logger.warning("%s", message)

typo_ratios = defaultdict(lambda: defaultdict(list))
# Surface error averages -- table: 11.83% cushion: 13.38% pipe: 23.19% legs: 20.05% 

def file_generator(data_folder):
	for participant in sorted(data_folder.iterdir()):

		
		if participant.name not in ["session_62a08473", "session_79fedad0", "session_85ad194a", "session_582f5770", "session_874f6161", "session_2474e5e5", "session_bdd5e9a9", "session_f81263ce", "session_fce7566b"]:
			continue

		for surface in sorted(participant.iterdir()):

			if surface.is_file():
				continue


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

def parse_dataframe(path):
	"""Return per-frame landmarks and angles; accept wrist markers within 15 cm opposite the fingers."""

	visualisation_path = Path(__file__).resolve().parent.parent / "Experiment" / "visualisation.py"
	spec = importlib.util.spec_from_file_location("experiment_visualisation", visualisation_path)
	if spec is None or spec.loader is None:
		raise ImportError(f"Unable to load visualisation helpers from {visualisation_path}")
	visualisation = importlib.util.module_from_spec(spec)
	spec.loader.exec_module(visualisation)

	description, records = visualisation.iter_capture(path)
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

def phase2_motion_points(parsed_frames):
	"""Convert phase-two landmarks to Motion's 14-point frame layout."""
	if not isinstance(parsed_frames, pd.DataFrame):
		raise TypeError("parsed_frames must be the DataFrame returned by parse_dataframe")

	frame_count = len(parsed_frames)
	valid_frames = np.ones(frame_count, dtype=bool)
	hand_points = []
	for hand in ("left_hand", "right_hand"):
		def coordinates(point):
			columns = [f"{hand}_{point}_{axis}" for axis in "xyz"]
			return parsed_frames[columns].to_numpy(dtype=float)

		wrist = coordinates("wrist")
		root = coordinates("root")
		fingertips = np.stack([
			coordinates(f"{finger}_fingertip")
			for finger in ("thumb", "index", "middle", "ring", "little")
		], axis=1)

		valid_frames &= (
			np.isfinite(root).all(axis=1)
			& np.isfinite(fingertips).all(axis=(1, 2))
		)
		wrist_tracked = np.isfinite(wrist).all(axis=1)
		wrist_position = np.where(wrist_tracked[:, None], wrist, root)
		wrist_to_root = root - wrist_position
		lengths = np.linalg.norm(wrist_to_root, axis=1, keepdims=True)
		wrist_direction = np.divide(
			wrist_to_root,
			lengths,
			out=np.zeros_like(wrist_to_root),
			where=lengths > 0,
		)
		hand_points.append(np.concatenate((
			wrist_position[:, None, :],
			wrist_direction[:, None, :],
			fingertips,
		), axis=1))

	points = np.concatenate(hand_points, axis=1)
	return points[valid_frames].astype(np.float32, copy=False)

def correlate_keyboard_contacting_frames(parsed_frames, keystroke_log):
	"""Match keystrokes to parsed frames and split rows by inferred hand.
	I don't want to just train on the quote, or just train on the final text, unfortunately the tracking data sometimes starts late and so misses button presses. That's why overlapping letters needs to be used
	"""
	if not isinstance(parsed_frames, pd.DataFrame):
		raise TypeError("parsed_frames must be the DataFrame returned by parse_dataframe")
	if "timestamp" not in parsed_frames.columns:
		raise ValueError("parsed_frames must have a 'timestamp' column")
	fingertip_columns = [
		column for column in parsed_frames.columns
		if "_fingertip_" in column and column.rsplit("_", 1)[-1] in {"x", "y", "z"}
	]
	if not fingertip_columns:
		raise ValueError("parsed_frames must include fingertip position columns from parse_dataframe")
	frame_columns = [column for column in ("frame_number", "timestamp") if column in parsed_frames.columns]
	fingertip_positions = parsed_frames[frame_columns + fingertip_columns]
	if keystroke_log is None:
		raise TypeError("keystroke_log must be an iterable of (timestamp, character) pairs")

	presses = list(keystroke_log)
	for index, press in enumerate(presses):
		if not isinstance(press, (tuple, list)) or len(press) != 2:
			raise ValueError(f"keystroke_log entry {index} must be a (timestamp, character) pair")
		if not isinstance(press[1], str):
			raise TypeError(f"keystroke_log entry {index} has a non-string character")

	if fingertip_positions.empty or not presses:
		return [], [], "", len(presses)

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

	left_hand_rows = []
	right_hand_rows = []
	matched_characters = []
	frame_start, frame_end = min(frame_times), max(frame_times)
	left_keys = set("qazwsxedcrfvtgby")
	right_keys = set("byhnujmikolp")
	def reach_scores(frame):
		"""Measure how far each hand's fingertips cross the midpoint between roots."""
		left_root = np.asarray([frame.get(f"left_hand_root_{axis}", np.nan) for axis in "xyz"], dtype=float)
		right_root = np.asarray([frame.get(f"right_hand_root_{axis}", np.nan) for axis in "xyz"], dtype=float)
		if not (np.isfinite(left_root).all() and np.isfinite(right_root).all()):
			return 0.0, 0.0, float("inf"), float("inf")
		axis = right_root - left_root
		axis_length = np.linalg.norm(axis)
		if not axis_length:
			return 0.0, 0.0, float("inf"), float("inf")
		axis /= axis_length
		midpoint = (left_root + right_root) / 2
		left_cross, right_cross = 0.0, 0.0
		left_thumb_gap, right_thumb_gap = float("inf"), float("inf")
		for hand, is_left in (("left_hand", True), ("right_hand", False)):
			for finger in ("thumb", "index", "middle", "ring", "little"):
				tip = np.asarray(
					[frame.get(f"{hand}_{finger}_fingertip_{coordinate}", np.nan) for coordinate in "xyz"],
					dtype=float,
				)
				if not np.isfinite(tip).all():
					continue
				projection = float(np.dot(tip - midpoint, axis))
				if finger == "thumb":
					if is_left:
						left_thumb_gap = abs(projection)
					else:
						right_thumb_gap = abs(projection)
				if is_left:
					left_cross = max(left_cross, projection)
				else:
					right_cross = max(right_cross, -projection)
		return left_cross, right_cross, left_thumb_gap, right_thumb_gap

	def select_hand(character, frame):
		"""Use the key's normal hand, unless the other hand clearly crosses over."""
		left_cross, right_cross, left_thumb_gap, right_thumb_gap = reach_scores(frame)
		crossing_margin = 0.02  # Ignore small excursions likely caused by tracking noise.
		left_reaching = left_cross > crossing_margin
		right_reaching = right_cross > crossing_margin
		if character in left_keys and character not in right_keys:
			return "right_hand" if right_reaching else "left_hand"
		if character in right_keys and character not in left_keys:
			return "left_hand" if left_reaching else "right_hand"
		if character == "b":
			return "right_hand" if right_reaching else "left_hand"
		if character == "y":
			return "left_hand" if left_reaching else "right_hand"
		if character == " ":
			return "left_hand" if left_thumb_gap <= right_thumb_gap else "right_hand"
		return None

	for keystroke_index, ((original_timestamp, character), timestamp) in enumerate(zip(presses, key_times)):
		if timestamp < frame_start or timestamp > frame_end:
			continue
		frame_index = min(range(len(frame_times)), key=lambda index: abs(frame_times[index] - timestamp))
		parsed_frame = parsed_frames.iloc[frame_index]
		hand = select_hand(character.lower(), parsed_frame)
		hand_landmark_columns = [
			column for column in parsed_frames.columns
			if hand
			and column.startswith(f"{hand}_")
			and column.rsplit("_", 1)[-1] in {"x", "y", "z"}
			and any(f"_{point}_" in column for point in ("wrist", "knuckle", "fingertip"))
		]
		row = parsed_frame[frame_columns + hand_landmark_columns].to_dict()
		row["keystroke_timestamp"] = original_timestamp
		row["keystroke_index"] = keystroke_index
		row["character"] = character
		row["hand"] = hand.removesuffix("_hand") if hand else None
		if hand == "left_hand":
			left_hand_rows.append(row)
		elif hand == "right_hand":
			right_hand_rows.append(row)
		matched_characters.append(character)

	return (
		left_hand_rows,
		right_hand_rows,
		"".join(matched_characters),
		len(presses) - len(matched_characters),
	)

def align_phase2_text_frames(prompt, overlapping_letters, left_contacting_frames, right_contacting_frames):
	"""Align observed keystrokes to prompt characters and retain both labels."""
	rows_by_keystroke = {}
	for row in left_contacting_frames + right_contacting_frames:
		keystroke_index = row.get("keystroke_index")
		if keystroke_index is not None:
			rows_by_keystroke.setdefault(keystroke_index, []).append(row)

	prompt_rows = {"left": [], "right": []}
	typed_rows = {"left": [], "right": []}
	prompt_characters = []
	typed_characters = []

	overlap_rows = [
		rows_by_keystroke[index]
		for index in sorted(rows_by_keystroke)
	]
	if len(overlap_rows) != len(overlapping_letters):
		raise ValueError("Overlapping letters do not match the contacting keystroke frames")

	prompt_index_by_overlap_index = {}
	distances = [[0] * (len(overlapping_letters) + 1) for _ in range(len(prompt) + 1)]
	for prompt_index in range(len(prompt) + 1):
		distances[prompt_index][0] = prompt_index
	for overlap_index in range(len(overlapping_letters) + 1):
		distances[0][overlap_index] = overlap_index
	for prompt_index in range(1, len(prompt) + 1):
		for overlap_index in range(1, len(overlapping_letters) + 1):
			substitution_cost = prompt[prompt_index - 1] != overlapping_letters[overlap_index - 1]
			distances[prompt_index][overlap_index] = min(
				distances[prompt_index - 1][overlap_index] + 1,
				distances[prompt_index][overlap_index - 1] + 1,
				distances[prompt_index - 1][overlap_index - 1] + substitution_cost,
			)

	prompt_index = len(prompt)
	overlap_index = len(overlapping_letters)
	while prompt_index or overlap_index:
		if (
			prompt_index
			and overlap_index
			and distances[prompt_index][overlap_index]
			== distances[prompt_index - 1][overlap_index - 1]
			+ (prompt[prompt_index - 1] != overlapping_letters[overlap_index - 1])
		):
			prompt_index_by_overlap_index[overlap_index - 1] = prompt_index - 1
			prompt_index -= 1
			overlap_index -= 1
		elif (
			prompt_index
			and distances[prompt_index][overlap_index]
			== distances[prompt_index - 1][overlap_index] + 1
		):
			prompt_index -= 1
		else:
			overlap_index -= 1

	for overlap_index, (typed_character, frame_rows) in enumerate(zip(overlapping_letters, overlap_rows)):
		for frame_row in frame_rows:
			row = dict(frame_row)
			row["character"] = typed_character
			hand = row.get("hand")
			if hand in typed_rows:
				typed_rows[hand].append(row)

		if frame_rows:
			typed_characters.append(typed_character)
		prompt_index = prompt_index_by_overlap_index.get(overlap_index)
		if prompt_index is None or not frame_rows:
			continue

		prompt_character = prompt[prompt_index]
		prompt_characters.append(prompt_character)
		for frame_row in frame_rows:
			row = dict(frame_row)
			row["character"] = prompt_character
			hand = row.get("hand")
			if hand in prompt_rows:
				prompt_rows[hand].append(row)

	return (
		"".join(prompt_characters),
		prompt_rows["left"],
		prompt_rows["right"],
		"".join(typed_characters),
		typed_rows["left"],
		typed_rows["right"],
	)
	

def phase_2_file_generator():
	data_dir = Path(__file__).parent.parent / "Data" / "phase2"
	
	for participant in data_dir.iterdir():
		for surface in participant.iterdir():
			if not surface.is_dir():
				continue
			

def phase_2_file_generator(data_folder):
	for participant in sorted(data_folder.iterdir()):
		for surface in sorted(participant.iterdir()):

			if surface.is_file():
				continue

			for split in ["train", "validation", "test"]:
				for folder in data_dirs:
					if folder == pose_data_dir:
						continue
					for variant in ("prompt", "typed"):
						variant_folder = folder.with_name(f"{folder.name}_{variant}")
						(variant_folder / split / surface.stem).mkdir(
							parents=True,
							exist_ok=True,
						)

			sentences = []
			for file in surface.glob("*.txt"):
				typing_data = json.loads((file.with_suffix(".json").read_text()))
				keystroke_log = typing_data["keyboard_log"]

				# Filter out the samples in which people were clearly practicing/messing with the keyboard
				typed = "".join(c for _, c in keystroke_log)
				quote = typing_data["quote"]
				if typed != typing_data["final_text"] or editdistance.eval(typed, quote) >= len(quote):
					continue

				try:
					frames = parse_dataframe(file)
				except (
					MemoryError,
					OSError,
					UnicodeError,
					SyntaxError,
					ValueError,
					TypeError,
					AttributeError,
					RecursionError,
				) as error:
					log_processing_issue(
						f"Capture parsing failed; skipping {file}: "
						f"{type(error).__name__}: {error}"
					)
					print(
						f"Capture parsing failed for {file}: {error}; see "
						f"{processing_log_path}",
						flush=True,
					)
					continue

				# TODO: I should probably move this out of file_generator
				left_contacting_frames, right_contacting_frames, overlapping_letters, missed_keys = \
						correlate_keyboard_contacting_frames(frames, keystroke_log)

				if len(frames) < 10:
					# There are a handful of ultra short frames, and maybe some 0-length ones idk why. Skip those
					print(f"Zero length record: {file}")
					log_processing_issue(
						f"Zero-length or too-short capture ({len(frames)} frames): {file}"
					)
					continue
				
				print(f"{missed_keys}/{len(keystroke_log)} missed keystrokes in {file}")
				if missed_keys:
					log_processing_issue(
						f"Missing keystrokes ({missed_keys}/{len(keystroke_log)}): {file}"
					)

				sentences.append((
					quote,
					frames,
					left_contacting_frames,
					right_contacting_frames,
					overlapping_letters))


			if not sentences:
				log_processing_issue(
					f"No valid captures remain after filtering; skipping {participant.stem}/{surface.stem}"
				)
				continue

			sentence_mean = sum([len(sentence[0]) for sentence in sentences])/len(sentences)
			sentences = [x for x in sentences if (sentence_mean/5 < len(x[0]) and len(x[0]) < sentence_mean*3)]
			if not sentences:
				log_processing_issue(
					f"No captures remain after outlier filtering; skipping {participant.stem}/{surface.stem}"
				)
				continue

			yield sentences, participant.stem, surface.stem

def preprocess_phase_2():
	pose_records = {
		variant: {"train": [], "validation": [], "test": []}
		for variant in ("prompt", "typed")
	}
	for quotes, participant, surface in phase_2_file_generator(phase2_raw_data_folder):

		def fingertip_positions(hand_name):
			columns = [
				f"{hand_name}_{finger}_fingertip_{axis}"
				for finger in ("thumb", "index", "middle", "ring", "little")
				for axis in "xyz"
			]
			positions = []
			for quote_data in quotes:
				frame_values = quote_data[1][columns].to_numpy(dtype=float).reshape(-1, 3)
				positions.extend(frame_values[np.isfinite(frame_values).all(axis=1)])
			if not positions:
				raise ValueError(f"No tracked fingertip positions found for {hand_name}")
			return positions

		def calibrate(hand_name):
			started = time.perf_counter()
			print(f"Collecting {hand_name} fingertip positions for {participant}/{surface}", flush=True)
			positions = fingertip_positions(hand_name)
			print(
				f"Calibrating {hand_name} with {len(positions)} points "
				f"({time.perf_counter() - started:.1f}s elapsed)",
				flush=True,
			)
			hand = simple_calibration(positions)
			print(
				f"Calibrated {hand_name} for {participant}/{surface} "
				f"({time.perf_counter() - started:.1f}s)",
				flush=True,
			)
			return hand

		try:
			left_hand = calibrate("left_hand")
			right_hand = calibrate("right_hand")
		except (RuntimeError, ValueError) as error:
			log_processing_issue(
				f"Hand calibration failed for {participant}/{surface}; skipping surface: {error}"
			)
			print(
				f"Hand calibration failed for {participant}/{surface}: {error}; see "
				f"{processing_log_path}",
				flush=True,
			)
			continue

		print(f"Hands calibrated for {participant}/{surface}", flush=True)

		for quote_index, (
			quote,
			frames,
			left_contacting_frames,
			right_contacting_frames,
			overlapping_letters,
		) in enumerate(quotes, start=1):
			quote_started = time.perf_counter()
			print(
				f"Preparing quote {quote_index}/{len(quotes)} for {participant}/{surface}",
				flush=True,
			)
			prompt_text, prompt_left, prompt_right, typed_text, typed_left, typed_right = \
				align_phase2_text_frames(
					quote,
					overlapping_letters,
					left_contacting_frames,
					right_contacting_frames,
				)
			print(
				f"Aligned quote {quote_index}/{len(quotes)} "
				f"({time.perf_counter() - quote_started:.1f}s)",
				flush=True,
			)

			variants = [
				("prompt", prompt_text, prompt_left, prompt_right),
				("typed", typed_text, typed_left, typed_right),
			]
			pose_geometry_cache = {}
			contact_geometry_cache = {}
			contact_feature_cache = {}
			motion_features = None
			motion_frames = phase2_motion_points(frames)
			if len(motion_frames) < 2:
				log_processing_issue(
					f"Skipping Motion output for {participant}/{surface}/{quote}: "
					f"only {len(motion_frames)} complete frames"
				)

			split_key = f"{participant.split('_')[1]}_{overlapping_letters}"
			for variant_name, variant_text, variant_left, variant_right in variants:
				if not variant_text:
					continue

				filename = f"{participant.split('_')[1]}_{variant_text}"
				split = ["validation", "test", "validation", "test", "validation", "test",
				 "train", "train", "train", "train", "train"][
					 int(hashlib.sha256(split_key.encode('utf-8')).hexdigest(), 16) % 10]
				output_file = Path(split, surface, f"{filename}.npy")

				variant_output_dirs = {
					folder: (
						folder / variant_name
						if folder == pose_data_dir
						else folder.with_name(f"{folder.name}_{variant_name}")
					)
					for folder in data_dirs
				}
				required_outputs = [
					output_dir / output_file
					for folder, output_dir in variant_output_dirs.items()
					if folder != pose_data_dir
				]

				contacting_frames = sorted(
					variant_left + variant_right,
					key=lambda row: (row["timestamp"], row.get("keystroke_index", 0)),
				)
				variant_started = time.perf_counter()
				print(
					f"Preparing {variant_name} features for {len(contacting_frames)} "
					f"keystrokes in {output_file}",
					flush=True,
				)
				for frame_index, contacting_frame in enumerate(contacting_frames, start=1):
					keystroke_index = contacting_frame["keystroke_index"]
					if keystroke_index not in contact_geometry_cache:
						hand_name = contacting_frame["hand"]
						hand = left_hand if hand_name == "left" else right_hand
						try:
							contact_geometry_cache[keystroke_index] = (
								contact.identify_phase2_finger(
									contacting_frame,
									hand,
								)
							)
						except (KeyError, TypeError, ValueError) as error:
							contact_geometry_cache[keystroke_index] = None
							log_processing_issue(
								f"Skipping Contact/Pose record for {output_file} "
								f"({variant_name}) at "
								f"{contacting_frame.get('timestamp')!r}: {error}"
							)

					if keystroke_index not in pose_geometry_cache:
						contact_geometry = contact_geometry_cache[keystroke_index]
						if contact_geometry is None:
							pose_geometry_cache[keystroke_index] = None
						else:
							contact_finger, _ = contact_geometry
							try:
								pose_vector = pose.frame_to_vectors(contacting_frame)
								pose_geometry_cache[keystroke_index] = (
									contact_finger,
									pose_vector,
								)
							except (KeyError, TypeError, ValueError) as error:
								pose_geometry_cache[keystroke_index] = None
								log_processing_issue(
									f"Skipping Pose record for {output_file} "
									f"({variant_name}) at "
									f"{contacting_frame.get('timestamp')!r}: {error}"
								)

					if frame_index % 25 == 0:
						print(
							f"Prepared {frame_index}/{len(contacting_frames)} "
							f"{variant_name} keystrokes in {output_file}",
							flush=True,
						)
					geometry = pose_geometry_cache[keystroke_index]
					if geometry is None:
						continue
					hand_name = contacting_frame["hand"]
					contact_finger, pose_vector = geometry
					finger_label = f"{hand_name[0]}_{contact_finger}"
					label = contacting_frame["character"].lower()
					if np.isfinite(pose_vector).all() and label in pose.finger_to_keys[finger_label]:
						pose_records[variant_name][split].append(
							(label, finger_label, contacting_frame)
						)

				if all(path.exists() for path in required_outputs):
					print(
						f"Skipping existing file: {output_file} ({variant_name}; "
						f"prepared in {time.perf_counter() - variant_started:.1f}s)",
						flush=True,
					)
					continue
				print(
					f"Processing {output_file} ({variant_name}; "
					f"prepared in {time.perf_counter() - variant_started:.1f}s)",
					flush=True,
				)

				for output_path in required_outputs:
					output_path.parent.mkdir(parents=True, exist_ok=True)

				missing_contact_rows = [
					row for row in contacting_frames
					if row["keystroke_index"] not in contact_feature_cache
				]
				for row in missing_contact_rows:
					keystroke_index = row["keystroke_index"]
					contact_geometry = contact_geometry_cache[keystroke_index]
					if contact_geometry is None:
						contact_feature_cache[keystroke_index] = None
						continue
					_, point = contact_geometry
					hand = left_hand if row["hand"] == "left" else right_hand
					try:
						features = contact.transform_phase2_point(point, hand)
						if features.shape != (16,) or not np.isfinite(features).all():
							raise ValueError("Contact features are not a finite 16-value vector")
						contact_feature_cache[keystroke_index] = features
					except (KeyError, TypeError, ValueError, FloatingPointError) as error:
						contact_feature_cache[keystroke_index] = None
						log_processing_issue(
							f"Skipping Contact output for {output_file} "
							f"({variant_name}) at {row.get('timestamp')!r}: {error}"
						)

				if any(
					contact_feature_cache[row["keystroke_index"]] is None
					for row in contacting_frames
				):
					print(
						f"Skipping Contact outputs for {output_file} ({variant_name}); "
						"one or more keystrokes have invalid fingertip data",
						flush=True,
					)
				else:
					contact_frames = (
						np.asarray([
							contact_feature_cache[row["keystroke_index"]]
							for row in contacting_frames
						], dtype=np.float32).reshape(-1, 16)
						if contacting_frames
						else np.empty((0, 16), dtype=np.float32)
					)
					np.save(
						variant_output_dirs[contact_data_dir] / output_file,
						contact_frames,
					)
					# Simplified version only has UV coordinates of contact points and hand rest position
					np.save(
						variant_output_dirs[contact_data_dir_simple] / output_file,
						contact_frames[:, :4],
					)

				if len(motion_frames) >= 2:
					if motion_features is None:
						motion_features = motion.transform(
							motion_frames,
							left_hand,
							right_hand,
						)
					np.save(variant_output_dirs[motion_data_dir] / output_file, motion_features)
					np.save(variant_output_dirs[motion_data_dir_raw] / output_file, motion_frames)

	training_frames = [
		record[2]
		for variant_records in pose_records.values()
		for record in variant_records["train"]
	]
	if len(training_frames) < 25:
		log_processing_issue(
			f"Skipping Pose output: only {len(training_frames)} training contact frames; "
			"at least 25 are required for PCA"
		)
		return

	pose.fit_preprocessor(training_frames)
	feature_columns = [f"feature_{index}" for index in range(25)]
	for variant_name, variant_records in pose_records.items():
		for split, records in variant_records.items():
			variant_pose_data_dir = pose_data_dir / variant_name
			output_path = variant_pose_data_dir / f"{split}.csv"
			output_path.parent.mkdir(parents=True, exist_ok=True)
			features = pose.transform([record[2] for record in records]) if records else np.empty((0, 25))
			with output_path.open("w", newline="", encoding="utf-8") as output:
				writer = csv.writer(output)
				writer.writerow(["label", "finger", *feature_columns])
				for (label, finger, _), feature_vector in zip(records, features):
					writer.writerow([label, finger, *feature_vector.tolist()])

	# Save scaler and PCA values with the data
	preprocess_checkpoint = pose.get_preprocessor_state()
	np.save(
		pose_data_dir / "preprocessor_params.npy",
		preprocess_checkpoint,
		allow_pickle=True,
	)

if __name__ == "__main__":
	preprocess_phase_2()