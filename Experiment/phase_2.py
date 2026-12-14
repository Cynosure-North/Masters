import datetime as dt
import random
import keyboard
import tkinter as tk
from pathlib import Path
import json
from screeninfo import get_monitors
from tlx import show_nasa_tlx, show_nasa_tlx_pairwise

class Phase2:
	"""Coordinates current folder and quote state for each recording block."""
	def __init__(self, pipe, root_dir: Path, quote_bank: list[str], duration_minutes: float = 8):
		self.pipe = pipe
		self.root_dir = root_dir
		self.quote_bank = quote_bank
		random.shuffle(self.quote_bank)
		self.duration_seconds = duration_minutes * 60

		self.keyboard_log = []

	def _finish_quote(self, stage, quote, final_text, time_taken):
		def unique_path(pth):
			if not pth.exists():
				return pth
			else:
				for i, _ in enumerate(iter(int, 1)):
					new_pth = pth.with_stem(f"{pth.stem}_{i}")
					if not new_pth.exists():
						return new_pth

		result = {
			"quote": quote,
			"time_taken": time_taken,
			"final_text": final_text,
			"keyboard_log": self.keyboard_log }
	
		file_path = unique_path(self.root_dir / stage / f"{quote}.json")
		file_path.parent.mkdir(exist_ok=True)

		with open(file_path, 'w') as file:
			file.write(json.dumps(result))
		if self.pipe:
			self.pipe.send(str(file_path.with_suffix(".txt")))

		print(f"saved {file_path}")

		self.keyboard_log = []


	def run(self) -> None:

		def next_step():
			nonlocal stage_index, stage, step, stages, stage_end_time, in_step, target_text

			stage_index += 1
			if stage_index >= len(stages):
				end_of_experiment()
				return
			else:
				stage, step = stages[stage_index]
				print(f"Folder: {stage}, Step: {step}")
				
				in_step = False
				stage_end_time = None

				if step == "typing":
					target_text.config(text=f"Change to {stage}\n"
											"Type the following quotes\n"
											"press the left pedal button when you're ready",
								 highlightbackground="red", highlightthickness=20)

				elif step == "tlx":
					target_text.config(text="Please complete the questionnaire\n"
										"press the left pedal button when you're ready\n"
										f"({(stage_index+2)//2}/{len(stages)//2})",
									 highlightbackground="red", highlightthickness=20)


		def next_quote() -> None:
			nonlocal current_quote, start_time, stage_end_time, tk_typed_text, stage

			now = dt.datetime.now()
			time_taken = (now - start_time).total_seconds()

			if current_quote is not None:
				self._finish_quote(stage, current_quote, tk_typed_text.get(), time_taken)
			tk_typed_text.set("")

			if now >= stage_end_time:
				next_step()
			else:
				current_quote = random.choice(self.quote_bank).lower()

				start_time = now
				target_text.config(text=current_quote, highlightthickness=0)

		def end_of_experiment():
			tlx_values = show_nasa_tlx_pairwise(window)
			(self.root_dir / "tlx_pairwise.json").write_text(json.dumps(tlx_values, indent=2))
			print(f"saved TLX results to {'tlx_pairwise.json'}")

			print(f"\nExperiment completed. Files saved under: {self.root_dir}")

			target_text.config(text="Experiment completed\n\nThank you for participating",
								highlightbackground="red", highlightthickness=20)

			window.after(15_000, window.destroy)



		def on_left_pedal_button(_event: tk.Event) -> None:
			nonlocal stage_end_time, in_step

			if not in_step:

				if self.pipe:
					self.pipe.send("start")

				in_step = True
				stage_end_time = dt.datetime.now() + dt.timedelta(seconds=self.duration_seconds)

				if step == "typing":
					next_quote()
				else:
					unbind()
					if tlx_values := show_nasa_tlx(window):
						stage_dir = self.root_dir / stage
						stage_dir.mkdir(parents=True, exist_ok=True)
						(stage_dir / "tlx.json").write_text(json.dumps(tlx_values, indent=2))
						print(f"saved TLX results to {stage_dir / 'tlx.json'}")
					bind()
					next_step()

		def on_right_pedal_button(_event: tk.Event) -> None:
			pass

		middle_pedal_count = 0
		def on_middle_pedal_button(_event: tk.Event) -> None:
			nonlocal middle_pedal_count, current_quote

			# the middle pedal triggers twice per press
			middle_pedal_count += 1
			if middle_pedal_count % 2 == 1:
				return


			if current_quote is not None and len(tk_typed_text.get()) > 2:
				next_quote()
			elif not in_step:
				tk_typed_text.set("")


		pressed_keys: set[int] = set()        # use keycode (layout-independent repeat identity)
		release_jobs: dict[int, str] = {}
		RELEASE_DELAY_MS = 35                 # key-repeat guard window

		def finalize_release(code: int) -> None:
			pressed_keys.discard(code)
			release_jobs.pop(code, None)

		def on_key_press(event: tk.Event) -> None:
			nonlocal tk_typed_text, in_step

			code = event.keycode

			# If a release is pending, this press is part of auto-repeat -> cancel release, ignore press.
			job = release_jobs.pop(code, None)
			if job is not None:
				window.after_cancel(job)
				return

			if code in pressed_keys:
				return

			pressed_keys.add(code)

			if event.char.isalpha() or event.char == " ":
				self.keyboard_log.append((str(dt.datetime.now().time()), event.char.lower()))

				tk_typed_text.set(tk_typed_text.get() + event.char.lower())

		def on_key_release(event: tk.Event) -> None:
			code = event.keycode

			# Delay actual release. Auto-repeat press arrives quickly and cancels this.
			old = release_jobs.get(code)
			if old is not None:
				window.after_cancel(old)

			release_jobs[code] = window.after(RELEASE_DELAY_MS, lambda c=code: finalize_release(c))

		def bind():
			nonlocal window

			window.bind("1", on_left_pedal_button)
			window.bind("2", on_middle_pedal_button)
			window.bind("3", on_right_pedal_button)
			window.bind("<F12>", lambda _event: window.destroy())

			window.bind("<F14>", on_right_pedal_button)
			window.bind("<F15>", on_left_pedal_button)
			window.bind("<F13>", on_middle_pedal_button)
			window.bind("<KeyPress>", on_key_press)
			window.bind("<KeyRelease>", on_key_release)

		def unbind():
			nonlocal window

			window.unbind("1")
			window.unbind("2")
			window.unbind("3")
			window.unbind("<F12>")

			window.unbind("<F13>")
			window.unbind("<F15>")
			window.unbind("<F14>")
			window.unbind("<KeyPress>")
			window.unbind("<KeyRelease>")



		folder_names = ["regular", "flat", "legs"]
		random.shuffle(folder_names)
		with open(self.root_dir / "surface_order", 'w') as f:
			f.write(str(folder_names))
		stages = [(folder, step) for folder in folder_names for step in ("typing", "tlx")]

		stage_index = -1
		stage = None
		step = None
		in_step = False

		current_quote = None
		start_time = dt.datetime.now()
		stage_end_time = dt.datetime.now() + dt.timedelta(seconds=self.duration_seconds)

		monitors = get_monitors()
		# first non-primary monitor, falling back to the primary if there's only one
		target = next((m for m in monitors if not m.is_primary), monitors[0])

		window = tk.Tk()
		window.geometry(f"{target.width}x{target.height}+{target.x}+{target.y}")
		window.update_idletasks()          # let the move take effect before going fullscreen
		window.overrideredirect(True)
		window.focus_force()               # so the pedal/keyboard bindings receive events

		bind()

		tk_typed_text = tk.StringVar()

		window.grid_rowconfigure(0, weight=1, uniform="halves")
		window.grid_rowconfigure(1, weight=1, uniform="halves")
		window.grid_columnconfigure(0, weight=1)

		target_text = tk.Label(window, text="Press the left pedal button when you're ready to start",
							   font=("Helvetica", 128, "bold"), justify="center",
							   highlightbackground="red", highlightthickness=20)
		typed_text = tk.Label(window, textvariable=tk_typed_text, font=("Helvetica", 128, "bold"),
							  justify="center")
		target_text.grid(row=0, column=0, sticky="nsew")
		typed_text.grid(row=1, column=0, sticky="nsew")

		def update_wraplength(label: tk.Label, _event: tk.Event) -> None:
			highlight = int(str(label.cget("highlightthickness") or 0))
			border = int(str(label.cget("borderwidth") or 0))
			available_width = max(1, label.winfo_width() - 2 * (highlight + border))
			label.configure(wraplength=available_width)

		target_text.bind("<Configure>", lambda event: update_wraplength(target_text, event), add=True)
		typed_text.bind("<Configure>", lambda event: update_wraplength(typed_text, event), add=True)

		next_step()
		
		for key in ["ctrl", "alt", "shift", "windows", "caps lock"]:
			keyboard.block_key(key)


		window.mainloop()

if __name__ == "__main__":
	output_dir = Path(__file__).parent / "data" / "test"
	output_dir.mkdir(exist_ok=True, parents=True)
	Phase2(None, output_dir, 
			["To live is the rarest thing in the world. Most people exist, that is all",
			"Live in the sunshine, swim the sea, drink the wild air",
			"Success usually comes to those who are too busy to be looking for it",
			"You know you're in love when you can't fall asleep because reality is finally better than your dreams"],
			0.2).run()
	
	
# TODO: Add requirements and phrase bank to git (they're not appearing on my laptop)