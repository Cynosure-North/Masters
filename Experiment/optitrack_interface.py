import sys
import time
from threading import Lock
from pathlib import Path
from natnet import DataFrame, NatNetClient
import datetime as dt
from find_frozen import check_hand_frames
import visualisation

class OptiTrackRecorder:
	def __init__(self, recv_pipe):
		self.pipe = recv_pipe

		self.frames = []
		self.received_frames = 0
		self.rejected_frames = 0
		self.data_description = None
		self.calibrated_origin = None
		self._state_lock = None
		self.test = False
		self.test_path = None

		self.streaming_client = NatNetClient(server_ip_address="127.0.0.1", local_ip_address="127.0.0.1", use_multicast=False)
		self.streaming_client.on_data_frame_received_event.handlers.append(self.receive_new_frame)
		self.streaming_client.on_data_description_received_event.handlers.append(self.receive_data_description)

	def start_server(self):
		# This object is passed to multiprocessing.Process on Windows. Create
		# thread-only state after the child process has been spawned.
		self._state_lock = Lock()

		with self.streaming_client:
			# Start the receiver before requesting model definitions. The response is
			# asynchronous and must not depend on a one-shot synchronous read.
			self.streaming_client.run_async()
			self.streaming_client.request_modeldef()

			print("OptiTrack server started.")
			while True:
				# receive commands from the experiment runner process
				if self.pipe is None:
					time.sleep(0.1)
					if self.test:
						if self.received_frames > 1000:
							with self._state_lock:
								frames = list(self.frames)
								received_frames = self.received_frames
								rejected_frames = self.rejected_frames
							print(
								f"Saving {len(frames)} frames to {self.test_path} "
								f"(received={received_frames}, rejected={rejected_frames})")
							print(check_hand_frames(frames).summary)
							with open(Path(self.test_path), 'w') as file:
								file.write(str(frames))
							
							visualisation.vis_dataframes(self.test_path)
							sys.exit()
					continue

				if not self.pipe.poll(0.1):
					continue

				try:
					message = self.pipe.recv()
					print("Received:", message)
				except EOFError:
					print("Pipe closed")
					break

				if message == "start":	# Start recording
					with self._state_lock:
						self.frames = []
						self.received_frames = 0
						self.rejected_frames = 0
				elif message == "stop":	# End session
					break
				elif message == "reset":	# recalibrate for a new surface
					self.calibrated_origin = None
				elif message != "":		# End recording
					with self._state_lock:
						frames = list(self.frames)
						received_frames = self.received_frames
						rejected_frames = self.rejected_frames
					print(
						f"Saving {len(frames)} frames to {message} "
						f"(received={received_frames}, rejected={rejected_frames})")
					try:
						print(check_hand_frames(frames).summary)
					except: pass
					with open(Path(message), 'w') as file:
						file.write(str(frames))
						
						self.frames = []
						self.received_frames = 0
						self.rejected_frames = 0

		sys.exit()

	def receive_data_description(self, data_desc):
		with self._state_lock:
			self.data_description = data_desc

	def receive_new_frame(self, data_frame: DataFrame):
		with self._state_lock:
			self.received_frames += 1
			if self.data_description is None:
				self.rejected_frames += 1
				return
			self.frames.append((dt.datetime.now(), data_frame))

			# frame = frame_point_array(data_frame, self.data_description, self.calibrated_origin)
			# if frame is not None:
			# 	self.frames.append(frame)

			# 	# Keeps retrying until it sticks
			# 	if self.calibrated_origin is None:
			# 		self.calibrated_origin = calculate_origin(self.frames)
			# 		if self.calibrated_origin is not None:
			# 			self.frames = [(x[0], x[1] - self.calibrated_origin) for x in self.frames]

			# 	if self.test:
			# 		print(parse_test(frame))
			# else:
			# 	self.rejected_frames += 1
				

if __name__ == "__main__":
	recorder = OptiTrackRecorder(None)

	recorder.test = 1

	output_dir = Path(__file__).parent / "data" / "test"
	output_dir.mkdir(exist_ok=True, parents=True)
	recorder.test_path = output_dir / "test.txt"

	time.sleep(5)
	recorder.start_server()
	

# NOTE: The marker positions of rigid bodies are only transmitted correctly if "Y-up" is selected in the streaming pane. If "Z-up" is selected, the frame of the rigid bodies is rotated but the marker positions are not, resulting in wrong positions of the markers relative to the rigid body.