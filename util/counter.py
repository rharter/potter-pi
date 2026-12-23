from datetime import datetime
import time

class FrameCounter:
	"""
	Class that tracks the number of occurrences of an event
	and returns the frequency per second.
	"""

	def __init__(self):
		self._depth = 90
		self._counts = []
		self.prev_time = None

	def count(self) -> float:
		curr_time = time.perf_counter()

		fps = 1 / (curr_time - self.prev_time) if self.prev_time is not None else 0.0
		self.prev_time = curr_time

		return fps