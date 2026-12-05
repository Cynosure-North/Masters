import time
import machine
import micropython
import usb.device
from usb.device.keyboard import KeyboardInterface, KeyCode

# ---------------- Configuration ----------------
# (GPIO pin number, letter). Only pads listed here are scanned.
KEYMAP = [
	(0,  'B'),
	(1,  'Y'),
	(2,  'H'),
	(3,  'N'),
	(4,  'U'),
	(5,  'J'),
	(6,  'M'),
	(7,  'I'),
	(8,  'K'),
	(9,  'SPACE'),
	(13, 'O'),
	(11, 'P'),
	(12, 'L'),
]

### Right hand
# KEYMAP = [
# 	(0,  'B'),
# 	(1,  'Y')
# 	(2,  'H'),
# 	(3,  'N')
# 	(4,  'U'),
# 	(5,  'J'),
# 	(6,  'M'),
# 	(7,  'I'),
# 	(8,  'K'),
# 	(9,  'SPACE')
# 	(10, 'O'),
# 	(11, 'L'),
# 	(12, 'P'),
# ]

### Left hand
# KEYMAP = [
# 	(0,  'Y'),
# 	(1,  'B'),
# 	(2,  'G'),
# 	(3,  'T'),
# 	(4,  'V'),
# 	(5,  'F'),
# 	(6,  'R'),
# 	(7,  'C'),
# 	(8,  'D'),
# 	(9,  'E'),
# 	(10, 'X'),
# 	(11, 'S'),
# 	(12, 'W'),
# 	(13, 'Z'),
# 	(14, 'A'),
# 	(15, 'Q'),
# 	(16, 'SPACE'),
# ]


SAMPLES = 4           # measurements per reading
WINDOW = 8            # readings in the rolling average
TIMEOUT = 1500        # max loop count per measurement (retune for your pads)
TOUCH_DELTA = 25      # per-sample rise over baseline = touched
RELEASE_DELTA = 5     # minimum rise that still counts as held
RELEASE_SCANS = 2     # consecutive low scans needed to release
MAX_KEYS = 6          # USB keyboards report at most 6 keys at once
# -----------------------------------------------

N = len(KEYMAP)
PINS = [p for p, _ in KEYMAP]
KEYCODES = [getattr(KeyCode, letter) for _, letter in KEYMAP]

pins = [machine.Pin(p, machine.Pin.IN, pull=None) for p in PINS]

# USB keyboard (keeps the serial REPL available)
kbd = KeyboardInterface()
usb.device.get().init(kbd, builtin_driver=True)
time.sleep(3)

@micropython.viper
def measure(mask: int, timeout: int) -> int:
	gpio_in = ptr32(0xD0000004)    # SIO GPIO_IN
	out_set = ptr32(0xD0000014)    # SIO GPIO_OUT_SET
	oe_set = ptr32(0xD0000024)     # SIO GPIO_OE_SET
	oe_clr = ptr32(0xD0000028)     # SIO GPIO_OE_CLR
	out_clr = ptr32(0xD0000018)    # SIO GPIO_OUT_CLR

	out_set[0] = mask
	oe_set[0] = mask
	for i in range(30):
		pass
	oe_clr[0] = mask
	out_clr[0] = mask

	n = 0
	while (gpio_in[0] & mask) and n < timeout:
		n += 1
	return n

# def read(j):
# 	mask = 1 << PINS[j]
# 	total = 0
# 	for _ in range(SAMPLES):
# 		irq = machine.disable_irq()
# 		total += measure(mask, TIMEOUT)
# 		machine.enable_irq(irq)
# 	return total
def read(j):
    mask = 1 << PINS[j]
    best = TIMEOUT
    for _ in range(SAMPLES):
        n = measure(mask, TIMEOUT)
        if n < best:
            best = n
    return best * SAMPLES      # keep the same scale as before

# Rolling average state
buffers = [[0] * WINDOW for _ in range(N)]
sums = [0] * N
latest = [0] * N
pos = 0

def scan():
	global pos
	for j in range(N):
		v = read(j)
		latest[j] = v
		sums[j] += v - buffers[j][pos]
		buffers[j][pos] = v
	pos = (pos + 1) % WINDOW

# Calibrate with nothing touching the pads
time.sleep(1)
for _ in range(WINDOW):
	scan()
base = [s // (WINDOW * SAMPLES) for s in sums]
print("Baseline per sample:", base)
for j in range(N):
	if base[j] >= TIMEOUT:
		print("Warning: GP%d hit the timeout - missing resistor or wire?" % PINS[j])

touched = [False] * N
peak = [0] * N
low_scans = [0] * N
last_down = None

machine.Pin("LED", machine.Pin.OUT).high()
print("starting main loop")

while True:
	scan()
	for j in range(N):
		fast = latest[j] // SAMPLES - base[j]
		slow = sums[j] // (WINDOW * SAMPLES) - base[j]
		if not touched[j]:
			if slow > TOUCH_DELTA or fast > 2 * TOUCH_DELTA:
				touched[j] = True
				peak[j] = max(slow, fast)
				low_scans[j] = 0
		else:
			if slow > peak[j]:
				peak[j] = slow
			if fast < max(RELEASE_DELTA, peak[j] // 2):
				low_scans[j] += 1
				if low_scans[j] >= RELEASE_SCANS:
					touched[j] = False
			else:
				low_scans[j] = 0

	down = [KEYCODES[j] for j in range(N) if touched[j]][:MAX_KEYS]
	if down != last_down:
		try:
			kbd.send_keys(down)
			last_down = down
		except Exception as e:
			print("USB send failed:", e)   # e.g. host not connected yet
	time.sleep_ms(5)