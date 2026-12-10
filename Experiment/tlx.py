import itertools
import random
import tkinter as tk
from collections.abc import Callable
from tkinter import ttk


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
	if own_window:
		window = tk.Tk()
		window.title("NASA-TLX")
		window.geometry("1000x800")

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
				   font=("Segoe UI", 20, "bold"))
	style.configure("TLX.Name.TLabel", background="#ffffff", foreground="#172b4d",
				   font=("Segoe UI", 12, "bold"))
	style.configure("TLX.Question.TLabel", background="#ffffff", foreground="#44546a",
				   font=("Segoe UI", 10))
	style.configure("TLX.Endpoint.TLabel", background="#ffffff", foreground="#44546a",
				   font=("Segoe UI", 9))
	style.configure("TLX.Value.TLabel", background="#ffffff", foreground="#172b4d",
				   font=("Segoe UI", 10, "bold"))
	style.configure("TLX.Card.TButton", font=("Segoe UI", 11, "bold"), padding=(18, 9))

	page = ttk.Frame(window, style="TLX.Page.TFrame", padding=(24, 18, 24, 18))
	page.pack(fill="both", expand=True)

	title = ttk.Label(page, text="NASA Task Load Index", style="TLX.Title.TLabel")
	title.pack(pady=(0, 12))

	card = ttk.Frame(page, style="TLX.Card.TFrame", padding=(18, 12))
	card.pack(fill="both", expand=True)

	variables: dict[str, tk.IntVar] = {}
	selected: set[str] = set()
	value_labels: dict[str, ttk.Label] = {}

	def mark_selected(name: str, variable: tk.IntVar) -> None:
		selected.add(name)
		value_labels[name].configure(text=str(variable.get()))
		update_submit_state()

	for name, question, low_label, high_label in NASA_TLX_ITEMS:
		row = ttk.Frame(card, style="TLX.Card.TFrame")
		row.pack(fill="x", expand=True, pady=3)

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
			from_=-1,
			to=100,
			resolution=1,
			orient="horizontal",
			variable=variable,
			showvalue=False,
			tickinterval=20,
			length=600,
			background="#ffffff",
			troughcolor="#dfe7ef",
			highlightthickness=0,
			activebackground="#7a9cc6",
		)
		scale.pack(fill="x", expand=True)

		def selection_changed(event, name=name, variable=variable) -> None:
			mark_selected(name, variable)

		scale.configure(command=lambda _value, name=name, variable=variable:
				mark_selected(name, variable))
		scale.bind("<ButtonRelease-1>", selection_changed, add=True)
		scale.bind("<KeyRelease>", selection_changed, add=True)

		endpoints = ttk.Frame(row, style="TLX.Card.TFrame")
		endpoints.pack(fill="x")
		ttk.Label(endpoints, text=low_label, style="TLX.Endpoint.TLabel").pack(side="left")
		ttk.Label(endpoints, text=high_label, style="TLX.Endpoint.TLabel").pack(side="right")

	status = ttk.Label(card, text="", foreground="#b42318", background="#ffffff",
				   font=("Segoe UI", 10))
	status.pack(pady=(8, 0))

	submit = ttk.Button(page, text="Submit", style="TLX.Card.TButton", state="disabled")
	submit.pack(pady=(12, 0))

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

	def on_closing():
		missing = [name for name, *_rest in NASA_TLX_ITEMS if name not in selected]
		if missing:
			status.configure(text="Please select a value for every scale: " + ", ".join(missing))
		else:
			page.destroy()

	window.protocol("WM_DELETE_WINDOW", submit_ratings if own_window else on_closing)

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
		window = tk.Tk()
		window.title("NASA-TLX Pairwise Comparisons")
		window.geometry("1000x500")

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

	if unbind is not None:
		unbind()

	window.configure(background="#f4f6f8")
	style = ttk.Style(window)
	style.configure("TLX.Page.TFrame", background="#f4f6f8")
	style.configure("TLX.Card.TFrame", background="#ffffff")
	style.configure("TLX.Title.TLabel", background="#172b4d", foreground="#ffffff",
				   font=("Segoe UI", 18, "bold"))
	style.configure("TLX.Question.TLabel", background="#ffffff", foreground="#172b4d",
				   font=("Segoe UI", 13))
	style.configure("TLX.Option.TButton", font=("Segoe UI", 13, "bold"), padding=(18, 16))

	page = ttk.Frame(window, style="TLX.Page.TFrame", padding=(24, 24))
	page.pack(fill="both", expand=True)

	title = ttk.Label(page, text="Pairwise Comparison", style="TLX.Title.TLabel",
				  anchor="center", padding=(12, 10))
	title.pack(fill="x", pady=(0, 18))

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
	button_frame.grid_columnconfigure(0, weight=1)
	button_frame.grid_columnconfigure(1, weight=1)
	button_left = ttk.Button(button_frame, style="TLX.Option.TButton")
	button_right = ttk.Button(button_frame, style="TLX.Option.TButton")
	button_left.grid(row=0, column=0, sticky="nsew", padx=(0, 10))
	button_right.grid(row=0, column=1, sticky="nsew", padx=(10, 0))

	progress = ttk.Label(card, text="", style="TLX.Question.TLabel", anchor="center")
	progress.pack(pady=(20, 0))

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
		progress.configure(text=f"Comparison {pair_index + 1} of {len(pairs)}")

	show_pair(index)

	def prevent_close() -> None:
		progress.configure(text=f"Please complete all comparisons ({index} of {len(pairs)} completed)")

	window.protocol("WM_DELETE_WINDOW", window.destroy if own_window and index == len(pairs) else prevent_close)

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

# TODO: Aesthetics