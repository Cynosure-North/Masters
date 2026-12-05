import sys
import time
from machine import Pin

SAFE = Pin(28, Pin.IN, Pin.PULL_UP)   # wire GP16 to GND to skip the keyboard script
time.sleep_ms(200)                    # let the pull-up settle

if SAFE.value():                      # high = normal run
	time.sleep(3)                     # short window to connect before USB re-enumerates
	try:
		print("starting keyboard")
		import app
	except Exception as e:
		with open("err.txt", "w") as f:
			sys.print_exception(e, f)
else:
	print("SAFE mode: startup skipped")