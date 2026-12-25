"""What bench/arena.py reads from Windows and from the NVIDIA driver: the CPU time and the threads that really
worked, private memory and mapped files, video memory, energy, and a cold file cache."""
import ctypes as c
import ctypes.wintypes as w
import os
import subprocess
import threading
import time

import psutil

MB = 2**20


class Counters(c.Structure):  # PROCESS_MEMORY_COUNTERS_EX2, Windows 11 and Windows 10 22H2
    _fields_ = [("cb", w.DWORD), ("faults", w.DWORD), *[(n, c.c_size_t) for n in (
        "peak_working_set", "working_set", "q1", "q2", "q3", "q4", "pagefile", "peak_pagefile", "private",
        "private_working_set")], ("shared_commit", c.c_uint64)]


class Memory:
    """Private memory and mapped files of a process, in MB. Mapped: pages in RAM that belong to files or are shared,
    so weights that an engine maps from its model file are counted, and counted apart."""

    def __init__(self, pid):
        self.kernel = c.WinDLL("kernel32", use_last_error=True)
        self.kernel.OpenProcess.restype = w.HANDLE
        self.kernel.K32GetProcessMemoryInfo.argtypes = [w.HANDLE, c.c_void_p, w.DWORD]
        self.handle = self.kernel.OpenProcess(0x1000 | 0x0010, False, pid)

    def now(self):
        m = Counters()
        m.cb = c.sizeof(m)
        if not self.kernel.K32GetProcessMemoryInfo(self.handle, c.byref(m), m.cb):
            raise c.WinError(c.get_last_error())
        return {"private": m.private / MB, "mapped": (m.working_set - m.private_working_set) / MB}


class Gpu:
    """The driver's totals. Windows' counter of one process adds memory that is not resident, so it cannot give the
    amount; alone on the computer, the total less what was there before is the engine's."""

    class Info(c.Structure):
        _fields_ = [("total", c.c_ulonglong), ("free", c.c_ulonglong), ("used", c.c_ulonglong)]

    def __init__(self):
        self.nvml, self.device = c.WinDLL("nvml.dll"), c.c_void_p()
        if self.nvml.nvmlInit_v2() or self.nvml.nvmlDeviceGetHandleByIndex_v2(0, c.byref(self.device)):
            raise RuntimeError("no NVIDIA driver")

    def used(self):
        info = self.Info()
        self.nvml.nvmlDeviceGetMemoryInfo(self.device, c.byref(info))
        return info.used / MB

    def clocks(self):
        """MHz of the card and of its memory now. The driver lowers them for an engine that uses the card lightly."""
        found = []
        for kind in (1, 2):
            value = c.c_uint()
            self.nvml.nvmlDeviceGetClockInfo(self.device, kind, c.byref(value))
            found.append(value.value)
        return found

    def joules(self):
        """Energy since the driver was loaded."""
        value = c.c_ulonglong()
        if self.nvml.nvmlDeviceGetTotalEnergyConsumption(self.device, c.byref(value)):
            raise RuntimeError("the driver gives no energy")
        return value.value / 1000

    def idle_watts(self, seconds=3.0):
        begun, start = self.joules(), time.perf_counter()
        time.sleep(seconds)
        return (self.joules() - begun) / (time.perf_counter() - start)


class OwnGpu:
    """Windows' counters of one process: `shared` is RAM that the GPU reads, which no video memory number has, and
    `own` proves that this process used the GPU at all, also when other programs do."""

    class Item(c.Structure):
        _fields_ = [("name", c.c_wchar_p), ("status", c.c_ulong), ("value", c.c_longlong)]

    def __init__(self):
        self.pdh, self.query, self.counters = c.WinDLL("pdh"), c.c_void_p(), {}
        self.pdh.PdhOpenQueryW(None, 0, c.byref(self.query))
        for name, counter in (("own", "Dedicated Usage"), ("shared", "Shared Usage")):
            self.counters[name] = c.c_void_p()
            self.pdh.PdhAddEnglishCounterW(self.query, rf"\GPU Process Memory(*)\{counter}", 0, c.byref(self.counters[name]))

    def of(self, pid):
        self.pdh.PdhCollectQueryData(self.query)
        return {name: self._sum(counter, f"pid_{pid}_") for name, counter in self.counters.items()}

    def _sum(self, counter, start):
        size, count = c.c_ulong(0), c.c_ulong(0)
        self.pdh.PdhGetFormattedCounterArrayW(counter, 0x400, c.byref(size), c.byref(count), None)
        buffer = c.create_string_buffer(max(1, size.value))
        if self.pdh.PdhGetFormattedCounterArrayW(counter, 0x400, c.byref(size), c.byref(count), buffer):
            return 0.0
        items = c.cast(buffer, c.POINTER(self.Item))
        return sum(items[i].value for i in range(count.value) if items[i].name.startswith(start)) / MB


# The two halves of this CPU have different clocks, and Windows puts a process on one of them by chance: an engine with one
# busy thread was 20 % faster in every other process. A run on the GPU gets the half that is faster, but
# WHOLE_CPU, engines or single cells that were faster with all cores, get all: each one has the better of the two. Both were
# measured on 2026-12-25; an int8 file of ONNX Runtime does much of its work on the CPU.
FAST_HALF = {"AMD Ryzen 9 7950X3D 16-Core Processor": range(16, 32)}
WHOLE_CPU = ("nemo", "whisperx", "sherpa-onnx/whisper-turbo", "sherpa-onnx/parakeet-v3", "sherpa-onnx/cohere-nano", "sherpa-onnx/moonshine-base",
             "onnx-asr/parakeet-unified", "transformers/cohere-2b", "transformers/cohere-nano", "transformers/moonshine-base", "wavo/cohere-2b", "wavo/cohere-nano",
             "wavo/moonshine-base", "wavo/whisper-turbo")


def place(engine, model, device):
    """Puts this process, and those that it starts, on the cores for this engine. Returns which those are."""
    import winreg
    if device == "cpu" or engine in WHOLE_CPU or f"{engine}/{model}" in WHOLE_CPU:
        return "all"
    with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0") as key:
        cores = FAST_HALF.get(winreg.QueryValueEx(key, "ProcessorNameString")[0].strip())
    if not cores:
        return "all"
    psutil.Process().cpu_affinity(list(cores))
    return f"{cores[0]} to {cores[-1]}"


class GpuTime:
    """GPU seconds of every process, from Windows' running-time counter. It sees CUDA, Vulkan, and DirectX 12, and other
    programs' work; the driver's "utilization" does not (21 % for a program that had the GPU 92 % of the time)."""

    class Item(c.Structure):
        _fields_ = [("name", c.c_wchar_p), ("status", c.c_ulong), ("time", c.c_longlong), ("value", c.c_longlong), ("second", c.c_longlong), ("multi", c.c_ulong)]

    def __init__(self):
        self.pdh, self.query, self.counter = c.WinDLL("pdh"), c.c_void_p(), c.c_void_p()
        self.pdh.PdhOpenQueryW(None, 0, c.byref(self.query))
        if self.pdh.PdhAddEnglishCounterW(self.query, r"\GPU Engine(*)\Running Time", 0, c.byref(self.counter)):
            raise RuntimeError("Windows gives no GPU time")

    def now(self):
        """{(process, engine of the GPU): seconds}, without the `System` process, which moves memory for the others."""
        size, count = c.c_ulong(0), c.c_ulong(0)
        self.pdh.PdhCollectQueryData(self.query)
        self.pdh.PdhGetRawCounterArrayW(self.counter, c.byref(size), c.byref(count), None)
        buffer = c.create_string_buffer(max(1, size.value))
        if self.pdh.PdhGetRawCounterArrayW(self.counter, c.byref(size), c.byref(count), buffer):
            raise RuntimeError("Windows gives no GPU time")
        items = c.cast(buffer, c.POINTER(self.Item))
        found = {items[i].name: items[i].value / 1e7 for i in range(count.value)}
        return {(int(name.split("_")[1]), name): s for name, s in found.items() if not name.startswith("pid_4_")}

    @staticmethod
    def between(before, after, own=()):
        """GPU seconds between two calls of `now` in all processes but `own`."""
        return sum(s - before.get(key, 0.0) for key, s in after.items() if key[0] not in own)


class Work:
    """The work between `start` and `stop`: wall time, CPU seconds (user and kernel, all threads, and the engine's own
    process when it has one), and how many threads really worked: those with a fifth or more of the time of the busiest one."""

    def __init__(self, pid):
        self.parts, self.gpu, self.kernel = [psutil.Process(p) for p in {os.getpid(), pid}], GpuTime(), psutil.Process(4)

    def _cpu(self):
        return sum(sum(p.cpu_times()[:2]) for p in self.parts)

    def _computer(self):
        """(CPU seconds of all programs, of the interrupts). Windows' own process and the interrupts work for the others: an
        engine with many small calls of the GPU causes 3 cores of interrupts, which are not another program."""
        now = psutil.cpu_times()  # `system` holds the interrupts too
        interrupts = now.interrupt + now.dpc
        return now.user + now.system - interrupts - sum(self.kernel.cpu_times()[:2]), interrupts

    def _threads(self):
        return {(p.pid, t.id): t.user_time + t.system_time for p in self.parts for t in p.threads()}

    def start(self):
        self.before, self.gpu_before = self._threads(), self.gpu.now()  # slow, so outside of the clocks
        self.busy, self.cpu, self.begun = self._computer(), self._cpu(), time.perf_counter()

    def stop(self):
        wall, cpu, (programs, interrupts) = time.perf_counter() - self.begun, self._cpu() - self.cpu, self._computer()
        others_gpu = self.gpu.between(self.gpu_before, self.gpu.now(), {p.pid for p in self.parts})
        spent = [t - self.before.get(key, 0.0) for key, t in self._threads().items()]
        # An engine that makes new threads for each call has none of them left here: it had at least as many as busy cores.
        worked = max(sum(t >= 0.2 * max(spent) > 0 for t in spent), round(cpu / wall))
        return {"wall": wall, "cpu": cpu, "threads": worked,
                "interrupts": (interrupts - self.busy[1]) / wall,  # cores
                "others": max(0.0, 100 * (programs - self.busy[0] - cpu) / (wall * os.cpu_count())),  # % of the computer, of other programs
                "others_gpu": 100 * others_gpu / wall}  # % of the time of the GPU, of other programs


class Sampler(threading.Thread):
    """Reads the memory of a process ten times a second: the peaks, and the last value."""

    def __init__(self, pid, gpu):
        super().__init__(daemon=True)
        self.pid, self.memory, self.gpu, self.counters = pid, Memory(pid), gpu, OwnGpu() if gpu else None
        self.peak, self.last, self.clocks, self.over = {}, {}, [], threading.Event()

    def run(self):
        while not self.over.wait(0.1):
            try:
                now = self.memory.now()
            except OSError:
                return
            if self.gpu:
                now |= {"video": self.gpu.used()} | self.counters.of(self.pid)
                self.clocks.append(self.gpu.clocks())
            self.last = now
            self.peak = {k: max(v, self.peak.get(k, 0.0)) for k, v in now.items()}


def driver_resets(since):
    """The times at which the NVIDIA driver reported a reset or an error since `since` (epoch seconds): events 13, 14,
    and 153 of nvlddmkm. A GPU run with one is not a run of the engine: another program may have caused it."""
    find = ("Get-WinEvent -FilterHashtable @{LogName='System'; ProviderName='nvlddmkm'; Id=13,14,153; "
            f"StartTime=[DateTimeOffset]::FromUnixTimeSeconds({int(since)}).LocalDateTime}} -ErrorAction SilentlyContinue | "
            "ForEach-Object { '{0:HH:mm:ss} event {1}' -f $_.TimeCreated, $_.Id }")
    out = subprocess.run(["powershell", "-NoProfile", "-Command", find], capture_output=True, text=True, timeout=60)
    return sorted(set(out.stdout.split("\n")) - {""})


def forget(path):
    """Takes a file out of Windows' file cache: the file system drops the cached pages of a file that a program
    opens without buffering, when no other program has it open. No administrator, and no other file is touched."""
    kernel = c.WinDLL("kernel32", use_last_error=True)
    kernel.CreateFileW.restype = w.HANDLE
    kernel.CreateFileW.argtypes = [w.LPCWSTR, w.DWORD, w.DWORD, c.c_void_p, w.DWORD, w.DWORD, w.HANDLE]
    handle = kernel.CreateFileW(str(path), 0x80000000, 7, None, 3, 0x20000000, None)  # GENERIC_READ, FILE_FLAG_NO_BUFFERING
    if handle in (None, w.HANDLE(-1).value):
        raise c.WinError(c.get_last_error())
    kernel.CloseHandle(w.HANDLE(handle))


def files_of(path):
    """Every file of a model: the file, or all in its folder (Trit's weight cache too)."""
    return [p for p in path.rglob("*") if p.is_file()] if path.is_dir() else [path]
