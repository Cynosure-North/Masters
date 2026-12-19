import numpy as np
from pathlib import Path
import ast
import datetime
from types import SimpleNamespace
import matplotlib.pyplot as plt
from matplotlib.widgets import Slider
from matplotlib.colors import to_rgba_array


plt.rcParams['axes3d.mouserotationstyle'] = 'azel'

POINT_NAMES = [
	"L_wrist",
	"L_vec",
	"L_thumb",
	"L_index",
	"L_middle",
	"L_ring",
	"L_little",
	"R_wrist",
	"R_vec",
	"R_thumb",
	"R_index",
	"R_middle",
	"R_ring",
	"R_little",
]


def vis_raw():
	first_file = Path(r"H:\Research_Data\Morgana North(MHIT)\phase1\session_32d94b77\legs\a fox is a very smart animal")

	# data stores per-frame deltas of shape (n_frames, n_points, 3)
	record = eval(first_file.read_text(), {"__builtins__": {}, "array": np.array})
	# I collected the frame timestamp, but I'm not using it at the moment so only grab the frames
	data = np.asarray([frame for _, frame in record]).reshape(-1, 14, 3)

	# # Integrate deltas across frames to get 3D coordinates
	# coords = np.cumsum(data, axis=0)
	coords = data

	num_steps = coords.shape[0]
	t_values = np.linspace(0, 10, num_steps)

	# Indices 2 and 9 are vectors originating at reconstructed indices 1 and 8
	# origin_indices = [0, 7]
	# vector_indices = [1, 8]
	point_mask = np.ones(14, dtype=bool)
	point_mask[[0,1,7,8]] = False

	pt_indices = np.flatnonzero(point_mask)
	pt_labels = [POINT_NAMES[i] for i in pt_indices]
	pt_colors = ["blue" if idx < 7 else "red" for idx in pt_indices]
	pt_rgba = to_rgba_array(pt_colors)

	pt_coords = coords[:, point_mask, :]
	x_pts, z_pts, y_pts = -pt_coords[:, :, 0], pt_coords[:, :, 1], pt_coords[:, :, 2]

	# vec_origins = coords[:, origin_indices, :]  # shape: (n_frames, 2, 3)
	# vec_dirs = coords[:, vector_indices, :]        # per-frame delta vectors: (n_frames, 2, 3)

	# 2. Set up the figure and 3D axis
	fig = plt.figure(figsize=(8, 7))
	plt.subplots_adjust(bottom=0.2)
	ax = fig.add_subplot(111, projection="3d")

	# def draw_vectors(step):
	# 	ox = vec_origins[step, :, 0]
	# 	oy = vec_origins[step, :, 2]
	# 	oz = vec_origins[step, :, 1]
	# 	u = vec_dirs[step, :, 0]
	# 	v = vec_dirs[step, :, 2]
	# 	w = vec_dirs[step, :, 1]
	# 	return ax.quiver(
	# 		-ox, oy, oz, -u, v, -w,
	# 		color="black",
	# 		linewidth=2,
	# 		normalize=False,
	# 		length=0.05,
	# 	)

	def draw_labels(step):
		return [
			ax.text(x_pts[step, i], y_pts[step, i], z_pts[step, i], f" {label}", fontsize=8)
			for i, label in enumerate(pt_labels)
			if label != "_"
		]

	# 3. Plot initial time step (t = 0)
	initial_step = 0
	scatter = ax.scatter(
		x_pts[initial_step],
		y_pts[initial_step],
		z_pts[initial_step],
		facecolors=pt_rgba,
		s=50,
	)
	# quiver = draw_vectors(initial_step)
	text_labels = draw_labels(initial_step)


	# Fix axis limits with equal scale across X, Y, and Z
	x_mid = 0.5 * (x_pts.min() + x_pts.max())
	y_mid = 0.5 * (y_pts.min() + y_pts.max())
	z_mid = 0.5 * (z_pts.min() + z_pts.max())

	max_range = 0.5 * max(
		x_pts.max() - x_pts.min(),
		y_pts.max() - y_pts.min(),
		z_pts.max() - z_pts.min(),
	)
	# Guard against degenerate/all-zero data where max_range == 0
	if max_range == 0:
		max_range = 1.0

	ax.set_xlim(x_mid - max_range, x_mid + max_range)
	ax.set_ylim(y_mid - max_range, y_mid + max_range)
	ax.set_zlim(z_mid - max_range, z_mid + max_range)
	ax.set_aspect("equal")
	ax.set_xlabel("X")
	ax.set_ylabel("Y")
	ax.set_zlabel("Z")
	title = ax.set_title(f"Time Step: {initial_step} (t = {t_values[initial_step]:.2f})")

	# 4. Create the slider axis and widget
	ax_slider = plt.axes([0.2, 0.05, 0.6, 0.03])
	time_slider = Slider(
		ax=ax_slider,
		label="Time Step ",
		valmin=0,
		valmax=num_steps - 1,
		valinit=initial_step,
		valstep=1,
	)

	# 5. Define the update function
	def update(val):
		# nonlocal quiver, text_labels
		nonlocal text_labels
		step = int(time_slider.val)

		scatter._offsets3d = (x_pts[step], y_pts[step], z_pts[step])
		scatter.set_facecolors(pt_rgba)

		# quiver.remove()
		# quiver = draw_vectors(step)

		for txt in text_labels:
			txt.remove()
		text_labels = draw_labels(step)

		title.set_text(f"Time Step: {step} (t = {t_values[step]:.2f})")
		fig.canvas.draw_idle()

	time_slider.on_changed(update)

	plt.get_current_fig_manager().full_screen_toggle()
	plt.show()


HANDS = ("left_hand", "right_hand")
FINGERS = ("thumb", "index", "middle", "ring", "little")
HAND_COLOURS = {"left_hand": "blue", "right_hand": "red"}
WRIST_RADIUS = 0.1  # metres
 
# Rigid bodies in each hand skeleton: 0 = root (wrist), then three bones per finger.
# Only the root is in world coordinates; every other body is relative to its parent.
FINGER_CHAINS = {
	"thumb": (1, 2, 3),
	"index": (4, 5, 6),
	"middle": (7, 8, 9),
	"ring": (10, 11, 12),
	"little": (13, 14, 15),
}
 
distal_lengths = {		# NOTE: Needs to measured and calibrated for each user
	"r_thumb": 0.035, "r_index": 0.025, "r_middle": 0.025, "r_ring": 0.025, "r_little": 0.020,
	"l_thumb": 0.035, "l_index": 0.025, "l_middle": 0.025, "l_ring": 0.025, "l_little": 0.020,
}
 
 
# ----------------------------------------------------------------------------- loading
def _build_capture_node(node):
	if isinstance(node, ast.Constant):
		return node.value
	if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
		value = _build_capture_node(node.operand)
		return -value if isinstance(node.op, ast.USub) else value
	if isinstance(node, ast.Tuple):
		return tuple(_build_capture_node(element) for element in node.elts)
	if isinstance(node, ast.List):
		return [_build_capture_node(element) for element in node.elts]
	if isinstance(node, ast.Call):
		args = [_build_capture_node(argument) for argument in node.args]
		kwargs = {
			keyword.arg: _build_capture_node(keyword.value)
			for keyword in node.keywords
		}
		if isinstance(node.func, ast.Attribute) and node.func.attr == "datetime":
			return datetime.datetime(*args)
		if isinstance(node.func, ast.Name):
			return SimpleNamespace(**kwargs)
	raise ValueError(f"Unsupported expression: {ast.dump(node)[:80]}")


def _iter_capture_items(path):
	"""Yield top-level items from a list/tuple repr without parsing the whole file."""
	opening = None
	closing = None
	nested_closers = []
	closing_for = {"[": "]", "(": ")", "{": "}"}
	quote = None
	escaped = False
	item_parts = []
	item_started = False
	sequence_closed = False

	def parse_item(source):
		node = ast.parse(source, mode="eval").body
		return _build_capture_node(node)

	with Path(path).open("r", encoding="utf-8") as capture:
		while True:
			chunk = capture.read(1024 * 1024)
			if not chunk:
				break

			index = 0
			segment_start = 0
			while index < len(chunk):
				character = chunk[index]
				if sequence_closed:
					if not character.isspace():
						raise ValueError("Unexpected content after capture sequence")
					index += 1
					continue

				if opening is None:
					if character.isspace():
						index += 1
						continue
					if character not in "[(":
						raise ValueError("Capture must start with a list or tuple")
					opening = character
					closing = "]" if opening == "[" else ")"
					index += 1
					segment_start = index
					continue

				if quote is not None:
					if escaped:
						escaped = False
					elif character == "\\":
						escaped = True
					elif character == quote:
						quote = None
					index += 1
					continue

				if not item_started:
					if character.isspace() or character == ",":
						index += 1
						continue
					if not nested_closers and character == closing:
						sequence_closed = True
						index += 1
						continue
					item_started = True
					segment_start = index

				if character in "'\"":
					quote = character
				elif character in "[({":
					nested_closers.append(closing_for[character])
				elif character in "])}":
					if nested_closers:
						if character != nested_closers[-1]:
							raise ValueError("Mismatched delimiters in capture")
						nested_closers.pop()
					elif character == closing:
						source = "".join(item_parts + [chunk[segment_start:index]]).strip()
						item_parts.clear()
						item_started = False
						sequence_closed = True
						index += 1
						if source:
							yield parse_item(source)
						continue
					else:
						raise ValueError("Mismatched delimiters in capture")
				elif character == "," and not nested_closers:
					source = "".join(item_parts + [chunk[segment_start:index]]).strip()
					item_parts.clear()
					item_started = False
					index += 1
					if source:
						yield parse_item(source)
					continue
				index += 1

			if item_started:
				item_parts.append(chunk[segment_start:])

	if not sequence_closed or nested_closers or quote is not None:
		raise ValueError("Unterminated capture sequence")
	if item_parts:
		source = "".join(item_parts).strip()
		if source:
			yield parse_item(source)


def iter_capture(path):
	"""Return a capture description and an iterator of (timestamp, frame) records."""
	items = _iter_capture_items(path)
	missing = object()
	first = next(items, missing)
	if first is missing:
		return None, iter(())

	description = None
	if not isinstance(first, tuple) and not hasattr(first, "prefix"):
		description = first
		first = next(items, missing)

	def records():
		pending = first
		if pending is not missing:
			yield pending if isinstance(pending, tuple) else (pending.suffix.timestamp, pending)
		for item in items:
			yield item if isinstance(item, tuple) else (item.suffix.timestamp, item)

	return description, records()


def load_capture(path):
	"""Parse a NatNet repr() dump without requiring NatNet classes.

	Returns (description, records). `description` is the DataDescriptions if the dump starts
	with one, else None. `records` is a list of (timestamp, DataFrame); the timestamp is taken
	from frame.suffix.timestamp when the dump holds bare frames.
	"""
	description, records = iter_capture(path)
	return description, list(records)
 
 
# ----------------------------------------------------------------------------- geometry
def quat_to_matrix(q):
	"""(x, y, z, w) quaternion -> 3x3 rotation matrix."""
	x, y, z, w = np.asarray(q, dtype=float) / np.linalg.norm(q)
	return np.array([
		[1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - z * w), 2.0 * (x * z + y * w)],
		[2.0 * (x * y + z * w), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - x * w)],
		[2.0 * (x * z - y * w), 2.0 * (y * z + x * w), 1.0 - 2.0 * (x * x + y * y)],
	])
 
 
def fingertips_from_skeleton(skeleton, hand_name, lengths=distal_lengths):
	"""Estimate the five fingertips of one hand (world coordinates), or None if the hand is untracked.
 
	Walks each finger's bone chain out from the root (child position is an offset in the parent's
	frame), then extends the distal bone past its joint by the calibrated distal length, along the
	direction the bone points.
	"""
	rbs = skeleton.rigid_bodies
	if len(rbs) <= 15 or not rbs[0].tracking_valid:
		return None
 
	root_pos = np.asarray(rbs[0].pos, dtype=float)
	root_rot = quat_to_matrix(rbs[0].rot)
	tips = []
	for finger in FINGERS:
		pos, rot, parent_pos = root_pos, root_rot, root_pos
		for i in FINGER_CHAINS[finger]:
			parent_pos = pos
			pos = pos + rot @ np.asarray(rbs[i].pos, dtype=float)
			rot = rot @ quat_to_matrix(rbs[i].rot)
		direction = pos - parent_pos
		direction /= np.linalg.norm(direction)
		tips.append(pos + direction * lengths[f"{hand_name[0]}_{finger}"])
	return np.asarray(tips)
 
 
def nearest_wrist_marker(root_position, marker_positions, max_distance=WRIST_RADIUS):
	"""Return (wrist marker, normalized wrist-to-root vector). Vector is zero when no marker is in range."""
	if not len(marker_positions):
		return root_position, np.zeros(3)
	markers = np.asarray(marker_positions, dtype=float)
	distances = np.linalg.norm(markers - root_position, axis=1)
	nearest = int(np.argmin(distances))
	if distances[nearest] > max_distance:
		return root_position, np.zeros(3)
	marker = markers[nearest]
	delta = root_position - marker
	norm = np.linalg.norm(delta)
	return (marker, delta / norm) if norm else (marker, np.zeros(3))
 
 
def find_hand_skeletons(frame, description):
	"""Map hand name -> Skeleton for this frame."""
	if description is not None:
		out = {}
		for hand in HANDS:
			sd = next(s for s in description.skeletons if s.name == hand)
			out[hand] = next((s for s in frame.skeletons if s.id_num == sd.id_num), None)
		return out
 
	# No description: skeletons carry no left/right label, so pair each with the nearest hand
	# marker set, closest pairs first (the marker sets are only used to decide left vs right).
	sets = {ms.model_name: np.mean(ms.marker_pos_list, axis=0)
			for ms in frame.marker_sets if ms.model_name in HANDS and len(ms.marker_pos_list)}
	if len(sets) < len(HANDS):
		return dict(zip(HANDS, frame.skeletons))  # last resort: skeleton order
	pairs = sorted(
		(np.linalg.norm(np.asarray(s.rigid_bodies[0].pos) - c), si, hand)
		for si, s in enumerate(frame.skeletons) for hand, c in sets.items()
	)
	out, used = {}, set()
	for _, si, hand in pairs:
		if si not in used and hand not in out:
			used.add(si)
			out[hand] = frame.skeletons[si]
	return out
 
 
# ----------------------------------------------------------------------------- viewer
def vis_dataframes(path=r"H:\Research_Data\Morgana North(MHIT)\phase2\session_6c44b6ce\legs\elephants are afraid of mice.txt", wrist_radius=WRIST_RADIUS, lengths=distal_lengths):
	description, record = load_capture(path)
	frames = [frame for _, frame in record]
	num_steps = len(frames)
 
	# Per-frame arrays; NaN = not available (untracked hand, or no wrist marker within range -> no whisker)
	tips = np.full((num_steps, 10, 3), np.nan)		# 0-4 left thumb..little, 5-9 right
	bases = np.full((num_steps, 2, 3), np.nan)		# root rigid body of each hand
	wrists = np.full((num_steps, 2, 3), np.nan)
	for s, frame in enumerate(frames):
		skeletons = find_hand_skeletons(frame, description)
		for h, hand in enumerate(HANDS):
			skeleton = skeletons.get(hand)
			hand_tips = None if skeleton is None else fingertips_from_skeleton(skeleton, hand, lengths)
			if hand_tips is None:
				continue
			tips[s, h * 5:(h + 1) * 5] = hand_tips
			root = np.asarray(skeleton.rigid_bodies[0].pos, dtype=float)
			bases[s, h] = root
			wrist, vector = nearest_wrist_marker(root, frame.unlabeled_marker_pos, wrist_radius)
			if vector.any():
				wrists[s, h] = wrist
 
	stamps = [ts for ts, _ in record]
	if all(isinstance(ts, datetime.datetime) for ts in stamps):
		t_values = np.array([(ts - stamps[0]).total_seconds() for ts in stamps])
	else:
		t_values = np.asarray(stamps, dtype=float) - float(stamps[0])
 
	def xyz(p):  # same axis mapping as vis_raw
		return -p[..., 0], p[..., 2], p[..., 1]
 
	tip_x, tip_y, tip_z = xyz(tips)
	base_x, base_y, base_z = xyz(bases)
	wrist_x, wrist_y, wrist_z = xyz(wrists)
	tip_labels = [f"{hand[0].upper()}_{finger}" for hand in HANDS for finger in FINGERS]
	tip_colours = [HAND_COLOURS[hand] for hand in HANDS for _ in FINGERS]
 
	fig = plt.figure(figsize=(8, 7))
	plt.subplots_adjust(bottom=0.2)
	ax = fig.add_subplot(111, projection="3d")
 
	def draw_labels(step):
		return [
			ax.text(tip_x[step, i], tip_y[step, i], tip_z[step, i], f" {label}", fontsize=8)
			for i, label in enumerate(tip_labels)
			if not np.isnan(tip_x[step, i])
		]
 
	step0 = 0
	tip_scatter = ax.scatter(tip_x[step0], tip_y[step0], tip_z[step0], c=tip_colours, s=50, label="fingertips")
	base_scatter = ax.scatter(
		base_x[step0], base_y[step0], base_z[step0],
		c=[HAND_COLOURS[h] for h in HANDS], marker="s", s=60, edgecolors="black", label="hand base",
	)
	whiskers = []
	for h, hand in enumerate(HANDS):
		(line,) = ax.plot(
			np.array([wrist_x[step0, h], base_x[step0, h]]),
			np.array([wrist_y[step0, h], base_y[step0, h]]),
			np.array([wrist_z[step0, h], base_z[step0, h]]),
			color=HAND_COLOURS[hand], linewidth=3, label="whisker (wrist to base)" if h == 0 else None,
		)
		whiskers.append(line)
	text_labels = draw_labels(step0)
	ax.legend(loc="upper left", fontsize=8)
 
	# Fix axis limits with equal scale across X, Y, and Z
	all_x = np.concatenate([tip_x.ravel(), base_x.ravel(), wrist_x.ravel()])
	all_y = np.concatenate([tip_y.ravel(), base_y.ravel(), wrist_y.ravel()])
	all_z = np.concatenate([tip_z.ravel(), base_z.ravel(), wrist_z.ravel()])
	if np.isnan(all_x).all():
		raise ValueError("No tracked hands in this capture")
	mids = [0.5 * (np.nanmin(a) + np.nanmax(a)) for a in (all_x, all_y, all_z)]
	max_range = 0.5 * max(np.nanmax(a) - np.nanmin(a) for a in (all_x, all_y, all_z))
	if not max_range > 0:
		max_range = 1.0
 
	ax.set_xlim(mids[0] - max_range, mids[0] + max_range)
	ax.set_ylim(mids[1] - max_range, mids[1] + max_range)
	ax.set_zlim(mids[2] - max_range, mids[2] + max_range)
	ax.set_aspect("equal")
	ax.set_xlabel("X")
	ax.set_ylabel("Y")
	ax.set_zlabel("Z")
	title = ax.set_title(f"Time Step: {step0} (t = {t_values[step0]:.2f})")
 
	ax_slider = plt.axes([0.2, 0.05, 0.6, 0.03])
	time_slider = Slider(
		ax=ax_slider, label="Time Step ", valmin=0, valmax=max(num_steps - 1, 1),
		valinit=step0, valstep=1,
	)
 
	def update(val):
		nonlocal text_labels
		step = int(time_slider.val)
		tip_scatter._offsets3d = (tip_x[step], tip_y[step], tip_z[step])
		base_scatter._offsets3d = (base_x[step], base_y[step], base_z[step])
		for h, line in enumerate(whiskers):
			# a NaN endpoint (no wrist marker in range / hand untracked) means nothing is drawn
			line.set_data_3d(
				np.array([wrist_x[step, h], base_x[step, h]]),
				np.array([wrist_y[step, h], base_y[step, h]]),
				np.array([wrist_z[step, h], base_z[step, h]]),
			)
		for txt in text_labels:
			txt.remove()
		text_labels = draw_labels(step)
		title.set_text(f"Time Step: {step} (t = {t_values[step]:.2f})")
		fig.canvas.draw_idle()
 
	time_slider.on_changed(update)
 
	if "agg" not in plt.get_backend().lower():
		plt.get_current_fig_manager().full_screen_toggle()
	plt.show()
	return fig, time_slider  # keep the slider referenced


if __name__ == "__main__":
	vis_dataframes()