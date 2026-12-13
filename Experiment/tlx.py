import itertools
import random
import tkinter as tk
from collections.abc import Callable
from tkinter import ttk
from screeninfo import get_monitors


NASA_TLX_ITEMS = (
	("Mental Demand", "How mentally demanding was the task?", "Low", "High"),
	("Physical Demand", "How physically demanding was the task?", "Low", "High"),
	("Temporal Demand", "How hurried or rushed was the pace of the task?", "Low", "High"),
	("Performance", "How successful were you in accomplishing what you were asked to do?", "Perfect", "Failure"),
	("Effort", "How hard did you have to work to accomplish your level of performance?", "Low", "High"),
	("Frustration", "How insecure, discouraged, irritated, stressed, and annoyed were you?", "Low", "High"),
)


def show_nasa_tlx(window: tk.Misc | None = None) -> dict[str, int]:
	"""Display a NASA-TLX questionnaire and return the six selected ratings.

	When *window* is supplied, its existing children and bindings are preserved,
	then restored after the participant submits or closes the questionnaire.
	"""
	own_window = window is None
	if window is None:
		monitors = get_monitors()
		# first non-primary monitor, falling back to the primary if there's only one
		target = next((m for m in monitors if not m.is_primary), monitors[0])

		window = tk.Tk()
		window.geometry(f"{target.width}x{target.height}+{target.x}+{target.y}")
		window.update_idletasks()          # let the move take effect before going fullscreen
		window.overrideredirect(True)
		window.focus_force()      

	if not isinstance(window, (tk.Tk, tk.Toplevel)):
		raise TypeError("window must be a Tk or Toplevel instance")

	window.update_idletasks()

	# Save direct children and their geometry so the original display can be rebuilt.
	children_state: list[tuple[tk.Widget, str, dict]] = []
	for child in window.winfo_children():
		manager = child.winfo_manager()
		if manager == "grid":
			geometry = child.grid_info()
		elif manager == "pack":
			geometry = child.pack_info()
		elif manager == "place":
			geometry = child.place_info()
		else:
			geometry = {}
		children_state.append((child, manager, geometry))
		if manager:
			getattr(child, f"{manager}_forget")()

	window.configure(background="#f4f6f8")
	style = ttk.Style(window)
	style.configure("TLX.Page.TFrame", background="#f4f6f8")
	style.configure("TLX.Card.TFrame", background="#ffffff")
	style.configure("TLX.Title.TLabel", background="#f4f6f8", foreground="#172b4d",
				   font=("Segoe UI", 40, "bold"))
	style.configure("TLX.Name.TLabel", background="#ffffff", foreground="#172b4d",
				   font=("Segoe UI", 32, "bold"))
	style.configure("TLX.Question.TLabel", background="#ffffff", foreground="#44546a",
				   font=("Segoe UI", 30))
	style.configure("TLX.Endpoint.TLabel", background="#ffffff", foreground="#44546a",
				   font=("Segoe UI", 26))
	style.configure("TLX.Value.TLabel", background="#ffffff", foreground="#172b4d",
				   font=("Segoe UI", 26, "bold"))
	style.configure("TLX.Card.TButton", font=("Segoe UI", 32, "bold"), padding=(18, 9))

	page = ttk.Frame(window, style="TLX.Page.TFrame", padding=(24, 18, 24, 18))
	page.pack(fill="both", expand=True)

	scrollbar = ttk.Scrollbar(page, orient="vertical")
	canvas = tk.Canvas(page, background="#f4f6f8", highlightthickness=0,
					   yscrollcommand=scrollbar.set)
	canvas.pack(side="left", fill="both", expand=True)
	scrollbar.configure(command=canvas.yview)

	card = ttk.Frame(canvas, style="TLX.Card.TFrame", padding=(18, 12))
	canvas_window = canvas.create_window((0, 0), window=card, anchor="nw")

	tlx_rows: list[ttk.Frame] = []

	def sync_scroll_region(_event: tk.Event | None = None) -> None:
		canvas_width = canvas.winfo_width()
		canvas_height = canvas.winfo_height()
		card_height = card.winfo_reqheight()
		overflows = card_height > canvas_height

		if overflows:
			canvas.itemconfigure(canvas_window, width=canvas_width, height=0)
			canvas.configure(scrollregion=(0, 0, canvas_width, card_height))
			if not scrollbar.winfo_ismapped():
				scrollbar.pack(side="right", fill="y")
		else:
			canvas.itemconfigure(canvas_window, width=canvas_width, height=canvas_height)
			canvas.configure(scrollregion=(0, 0, canvas_width, canvas_height))
			if scrollbar.winfo_ismapped():
				scrollbar.pack_forget()
			canvas.yview_moveto(0)

	card.bind("<Configure>", sync_scroll_region, add=True)
	canvas.bind("<Configure>", sync_scroll_region, add=True)

	def form_overflows() -> bool:
		return card.winfo_reqheight() > canvas.winfo_height()

	def on_mousewheel(event: tk.Event) -> str:
		if form_overflows():
			canvas.yview_scroll(-1 if event.delta > 0 else 1, "units")
		return "break"

	def on_scroll_up(_event: tk.Event) -> str:
		if form_overflows():
			canvas.yview_scroll(-1, "units")
		return "break"

	def on_scroll_down(_event: tk.Event) -> str:
		if form_overflows():
			canvas.yview_scroll(1, "units")
		return "break"

	window.bind("<MouseWheel>", on_mousewheel, add=True)
	window.bind("<Button-4>", on_scroll_up, add=True)
	window.bind("<Button-5>", on_scroll_down, add=True)

	variables: dict[str, tk.IntVar] = {}
	selected: set[str] = set()
	value_labels: dict[str, ttk.Label] = {}

	def mark_selected(name: str, variable: tk.IntVar) -> None:
		selected.add(name)
		value_labels[name].configure(text=str(variable.get()))
		update_submit_state()

	for name, question, low_label, high_label in NASA_TLX_ITEMS:
		row = ttk.Frame(card, style="TLX.Card.TFrame")
		tlx_rows.append(row)
		row.pack(fill="x", expand=True, pady=(10, 10))

		top = ttk.Frame(row, style="TLX.Card.TFrame")
		top.pack(fill="x")
		ttk.Label(top, text=name, style="TLX.Name.TLabel").pack(side="left")
		value_label = ttk.Label(top, text="No response", style="TLX.Value.TLabel")
		value_label.pack(side="right")
		value_labels[name] = value_label

		ttk.Label(row, text=question, style="TLX.Question.TLabel",
			  wraplength=900, justify="left").pack(anchor="w", pady=(2, 1))

		variable = tk.IntVar(value=-1)
		variables[name] = variable
		scale = tk.Scale(
			row,
			from_=0,
			to=100,
			resolution=5,
			orient="horizontal",
			variable=variable,
			showvalue=False,
			tickinterval=10,
			background="#ffffff",
			troughcolor="#dfe7ef",
			highlightthickness=0,
			activebackground="#7a9cc6",
		)
		scale.pack(fill="x", expand=True, pady=(10, 0))
		scale.bind("<Button-1>", lambda event, scale=scale: jump_scale_to_mouse(scale, event), add=True)
		scale.bind("<B1-Motion>", lambda event, s=scale: jump_scale_to_mouse(s, event), add=True)

		def selection_changed(event, name=name, variable=variable) -> None:
			mark_selected(name, variable)

		scale.configure(command=lambda _value, name=name, variable=variable:
				mark_selected(name, variable))
		scale.bind("<ButtonRelease-1>", selection_changed, add=True)
		scale.bind("<KeyRelease>", selection_changed, add=True)

		endpoints = ttk.Frame(row, style="TLX.Card.TFrame")
		endpoints.pack(fill="x")
		ttk.Label(endpoints, text=low_label, style="TLX.Endpoint.TLabel").pack(side="left", pady=(10, 0))
		ttk.Label(endpoints, text=high_label, style="TLX.Endpoint.TLabel").pack(side="right", pady=(10, 0))


	status = ttk.Label(card, text="", foreground="#b42318", background="#ffffff",
				   font=("Segoe UI", 10))
	status.pack(pady=(8, 0))

	submit = ttk.Button(card, text="Submit", style="TLX.Card.TButton", state="disabled")
	submit.pack(side="bottom", pady=(12, 0))

	result: dict[str, int] = {}

	def update_submit_state(*_args: object) -> None:
		complete = len(selected) == len(NASA_TLX_ITEMS)
		submit.configure(state="normal" if complete else "disabled")
		if complete:
			status.configure(text="")

	def submit_ratings() -> None:
		missing = [name for name, *_rest in NASA_TLX_ITEMS if name not in selected]
		if missing:
			status.configure(text="Please select a value for every scale: " + ", ".join(missing))
			return
		result.update({name: variables[name].get() for name in variables})
		if own_window:
			window.destroy()
		else:
			page.destroy()

	submit.configure(command=submit_ratings)

	if own_window:
		window.mainloop()
		return result

	window.wait_window(page)

	# Restore the prior display and all known window bindings.
	for child, manager, geometry in children_state:
		if manager == "grid":
			child.grid(**geometry)
		elif manager == "pack":
			child.pack(**geometry)
		elif manager == "place":

			child.place(**geometry)

	return result


def show_nasa_tlx_pairwise(window: tk.Misc | None = None) -> dict[str, int]:
	"""Run all 15 NASA-TLX pairwise comparisons and return choice counts."""
	own_window = window is None
	if own_window:
		monitors = get_monitors()
		# first non-primary monitor, falling back to the primary if there's only one
		target = next((m for m in monitors if not m.is_primary), monitors[0])

		window = tk.Tk()
		window.geometry(f"{target.width}x{target.height}+{target.x}+{target.y}")
		window.update_idletasks()          # let the move take effect before going fullscreen
		window.overrideredirect(True)
		window.focus_force()      

	if not isinstance(window, (tk.Tk, tk.Toplevel)):
		raise TypeError("window must be a Tk or Toplevel instance")

	window.update_idletasks()

	children_state: list[tuple[tk.Widget, str, dict]] = []
	for child in window.winfo_children():
		manager = child.winfo_manager()
		if manager == "grid":
			geometry = child.grid_info()
		elif manager == "pack":
			geometry = child.pack_info()
		elif manager == "place":
			geometry = child.place_info()
		else:
			geometry = {}
		children_state.append((child, manager, geometry))
		if manager:
			getattr(child, f"{manager}_forget")()

	window.configure(background="#f4f6f8")
	style = ttk.Style(window)
	style.configure("TLX.Page.TFrame", background="#f4f6f8")
	style.configure("TLX.Card.TFrame", background="#ffffff")
	style.configure("TLX.Title.TLabel", background="#172b4d", foreground="#ffffff",
				   font=("Segoe UI", 38, "bold"))
	style.configure("TLX.Question.TLabel", background="#ffffff", foreground="#172b4d",
				   font=("Segoe UI", 40))
	style.configure("TLX.Option.TButton", font=("Segoe UI", 50, "bold"), padding=(18, 16))

	page = ttk.Frame(window, style="TLX.Page.TFrame", padding=(24, 24))
	page.pack(fill="both", expand=True)

	card = ttk.Frame(page, style="TLX.Card.TFrame", padding=(24, 18))
	card.pack(fill="both", expand=True)

	prompt = ttk.Label(card, text="Which factor contributed more to your workload?",
				  style="TLX.Question.TLabel", justify="center")
	prompt.pack(pady=(8, 20))

	pairs = list(itertools.combinations([name for name, *_rest in NASA_TLX_ITEMS], 2))
	random.shuffle(pairs)
	for pair_index in range(len(pairs)):
		if random.choice((True, False)):
			pairs[pair_index] = (pairs[pair_index][1], pairs[pair_index][0])

	weights = {name: 0 for name, *_rest in NASA_TLX_ITEMS}
	result: dict[str, int] = {}
	index = 0

	button_frame = ttk.Frame(card, style="TLX.Card.TFrame")
	button_frame.pack(fill="x", expand=True)
	button_frame.grid_columnconfigure(0, weight=1, uniform="pairwise-options")
	button_frame.grid_columnconfigure(1, weight=1, uniform="pairwise-options")
	button_left = ttk.Button(button_frame, style="TLX.Option.TButton", width=24)
	button_right = ttk.Button(button_frame, style="TLX.Option.TButton", width=24)
	button_left.grid(row=0, column=0, sticky="nsew", padx=(0, 10))
	button_right.grid(row=0, column=1, sticky="nsew", padx=(10, 0))

	def finish() -> None:
		result.update(weights)
		if own_window:
			window.destroy()
		else:
			page.destroy()

	def choose(name: str) -> None:
		nonlocal index
		weights[name] += 1
		index += 1
		if index >= len(pairs):
			finish()
		else:
			show_pair(index)

	def show_pair(pair_index: int) -> None:
		left_name, right_name = pairs[pair_index]
		button_left.configure(text=left_name, command=lambda: choose(left_name))
		button_right.configure(text=right_name, command=lambda: choose(right_name))

	show_pair(index)

	if own_window:
		window.mainloop()
	else:
		window.wait_window(page)

	for child, manager, geometry in children_state:
		if manager == "grid":
			child.grid(**geometry)
		elif manager == "pack":
			child.pack(**geometry)
		elif manager == "place":
			child.place(**geometry)

	return result

def jump_scale_to_mouse(scale: tk.Scale, event: tk.Event) -> str:
	"""Set a horizontal scale to the value directly under the mouse."""
	from_value = float(str(scale.cget("from")))
	to_value = float(str(scale.cget("to")))
	resolution = float(str(scale.cget("resolution")))

	# Tkinter reports sliderlength as a Tcl_Obj on newer Python builds.
	# Convert it through str() and fall back to a conservative default.
	try:
		slider_length = float(str(scale.cget("sliderlength")))
	except (TypeError, ValueError):
		slider_length = 30.0

	width = scale.winfo_width()
	usable_width = max(1.0, width - slider_length)
	x = max(0.0, min(float(event.x) - slider_length / 2, usable_width))
	ratio = x / usable_width
	value = from_value + ratio * (to_value - from_value)

	if resolution > 0:
		value = round(value / resolution) * resolution
	minimum = min(from_value, to_value)
	maximum = max(from_value, to_value)
	value = max(minimum, min(value, maximum))
	scale.set(value)

	# Stop Tk's default Scale binding from continuing the click/drag operation.
	return "break"

# TODO: Aesthetics

if __name__ == "__main__":
	print(show_nasa_tlx_pairwise())