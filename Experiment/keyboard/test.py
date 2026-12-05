import time
import machine
import micropython

NUM_PADS = 16
SAMPLES = 4           # measurements per reading (the rolling average smooths the rest)
WINDOW = 8            # readings in the rolling average
TIMEOUT = 2000        # max loop count per measurement
TOUCH_DELTA = 25      # per-sample rise over baseline = touched
RELEASE_DELTA = 5     # per-sample rise must fall below this = released

pins = [machine.Pin(i, machine.Pin.IN, pull=None) for i in range(NUM_PADS)]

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

def read(i):
	"""Sum of SAMPLES measurements for pad i."""
	mask = 1 << i
	total = 0
	for _ in range(SAMPLES):
		irq = machine.disable_irq()
		total += measure(mask, TIMEOUT)
		machine.enable_irq(irq)
	return total

# Rolling average state: one circular buffer and running sum per pad
buffers = [[0] * WINDOW for _ in range(NUM_PADS)]
sums = [0] * NUM_PADS
pos = 0

def scan():
	"""Take one reading from every pad and update its rolling sum."""
	global pos
	for i in range(NUM_PADS):
		v = read(i)
		sums[i] += v - buffers[i][pos]
		buffers[i][pos] = v
	pos = (pos + 1) % WINDOW

# Calibrate with nothing touching the pads: fill every window, then
# store each pad's rolling sum as its baseline
time.sleep(1)
for _ in range(WINDOW):
	scan()
baseline = sums[:]    # sums over WINDOW readings of SAMPLES measurements each
print("Baseline per sample:", [b // (WINDOW * SAMPLES) for b in baseline])

# Thresholds in rolling-sum units
touch_thr = TOUCH_DELTA * SAMPLES * WINDOW
release_thr = RELEASE_DELTA * SAMPLES * WINDOW

touched = [False] * NUM_PADS
last = None

while True:
	scan()
	for i in range(NUM_PADS):
		delta = sums[i] - baseline[i]
		if not touched[i] and delta > touch_thr:
			touched[i] = True
		elif touched[i] and delta < release_thr:
			touched[i] = False
	state = "".join("1" if t else "0" for t in touched)
	if state != last:
		print(state)
		last = state
	time.sleep_ms(5)