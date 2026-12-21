"""Apple Silicon temperatures without sudo, through IOKit's HID sensors, as macmon reads them."""

import ctypes
import ctypes.util
import statistics

iokit = ctypes.cdll.LoadLibrary(ctypes.util.find_library("IOKit"))
cf = ctypes.cdll.LoadLibrary(ctypes.util.find_library("CoreFoundation"))
V, I32, I64 = ctypes.c_void_p, ctypes.c_int32, ctypes.c_int64

cf.CFStringCreateWithCString.restype = V
cf.CFStringCreateWithCString.argtypes = [V, ctypes.c_char_p, ctypes.c_uint32]
cf.CFNumberCreate.restype = V
cf.CFNumberCreate.argtypes = [V, I32, V]
cf.CFDictionaryCreate.restype = V
cf.CFDictionaryCreate.argtypes = [V, ctypes.POINTER(V), ctypes.POINTER(V), I64, V, V]
cf.CFArrayGetCount.restype = I64
cf.CFArrayGetCount.argtypes = [V]
cf.CFArrayGetValueAtIndex.restype = V
cf.CFArrayGetValueAtIndex.argtypes = [V, I64]
cf.CFStringGetCString.argtypes = [V, ctypes.c_char_p, I64, ctypes.c_uint32]
iokit.IOHIDEventSystemClientCreate.restype = V
iokit.IOHIDEventSystemClientCreate.argtypes = [V]
iokit.IOHIDEventSystemClientSetMatching.argtypes = [V, V]
iokit.IOHIDEventSystemClientCopyServices.restype = V
iokit.IOHIDEventSystemClientCopyServices.argtypes = [V]
iokit.IOHIDServiceClientCopyProperty.restype = V
iokit.IOHIDServiceClientCopyProperty.argtypes = [V, V]
iokit.IOHIDServiceClientCopyEvent.restype = V
iokit.IOHIDServiceClientCopyEvent.argtypes = [V, I64, I32, I64]
iokit.IOHIDEventGetFloatValue.restype = ctypes.c_double
iokit.IOHIDEventGetFloatValue.argtypes = [V, I32]

UTF8, SINT32 = 0x08000100, 3
TEMPERATURE = 15  # kIOHIDEventTypeTemperature


def cfstr(s: str) -> V:
    return cf.CFStringCreateWithCString(None, s.encode(), UTF8)


def cfnum(n: int) -> V:
    v = ctypes.c_int32(n)
    return cf.CFNumberCreate(None, SINT32, ctypes.byref(v))


keys = (V * 2)(cfstr("PrimaryUsagePage"), cfstr("PrimaryUsage"))
vals = (V * 2)(cfnum(0xFF00), cfnum(5))  # Apple vendor page, temperature sensor
match = cf.CFDictionaryCreate(None, keys, vals, 2, None, None)
client = iokit.IOHIDEventSystemClientCreate(None)
iokit.IOHIDEventSystemClientSetMatching(client, match)
services = iokit.IOHIDEventSystemClientCopyServices(client)
readings: dict[str, list[float]] = {}
for i in range(cf.CFArrayGetCount(services)):
    svc = cf.CFArrayGetValueAtIndex(services, i)
    name = iokit.IOHIDServiceClientCopyProperty(svc, cfstr("Product"))
    event = iokit.IOHIDServiceClientCopyEvent(svc, TEMPERATURE, 0, 0)
    if not name or not event:
        continue
    buf = ctypes.create_string_buffer(128)
    cf.CFStringGetCString(name, buf, 128, UTF8)
    t = iokit.IOHIDEventGetFloatValue(event, TEMPERATURE << 16)
    if 0 < t < 150:
        readings.setdefault(buf.value.decode(), []).append(t)

groups = {"CPU (PMU tdie)": "tdie", "GPU/SoC (PMU tdev)": "tdev", "battery": "gas gauge"}
for label, needle in groups.items():
    v = [t for n, ts in readings.items() if needle in n.lower() for t in ts]
    if v:
        print(f"{label}: max {max(v):.1f} C, mean {statistics.mean(v):.1f} C, sensors {len(v)}")
print("all sensors max:", f"{max(t for ts in readings.values() for t in ts):.1f} C")
