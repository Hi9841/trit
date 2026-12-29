"""Record the Windows benchmark host without usernames, serial numbers or hostnames."""
import json
import subprocess


def machine():
    ask = r"""
    $ErrorActionPreference = 'Stop'
    $c = Get-CimInstance Win32_Processor
    $o = Get-CimInstance Win32_OperatingSystem
    $ram = Get-CimInstance Win32_PhysicalMemory
    @{
        cpu = $c.Name.Trim()
        cpu_mhz = $c.CurrentClockSpeed
        cores = $c.NumberOfCores
        logical = $c.NumberOfLogicalProcessors
        ram_gib = ($ram | Measure-Object Capacity -Sum).Sum / 1GB
        ram_speed = ($ram.ConfiguredClockSpeed | Sort-Object -Unique) -join ', '
        storage = ((Get-CimInstance Win32_DiskDrive).Model) -join ', '
        os = $o.Caption
        windows = $o.Version
        architecture = $env:PROCESSOR_ARCHITECTURE
        boot = $o.LastBootUpTime.ToString('s')
        power_plan = (powercfg /getactivescheme) -replace '.*\((.*)\).*','$1'
    } | ConvertTo-Json -Compress
    """
    host = subprocess.check_output(["powershell", "-NoProfile", "-Command", ask], text=True)
    return json.loads(host) | card()


def card():
    asked = ["name", "driver_version", "clocks.sm", "clocks.mem", "temperature.gpu", "power.draw", "memory.total"]
    found = subprocess.run(["nvidia-smi", f"--query-gpu={','.join(asked)}", "--format=csv,noheader,nounits"], capture_output=True, text=True, check=True).stdout
    if len(found.splitlines()) != 1:
        raise RuntimeError("Select a single benchmark GPU before recording its specifications")
    return dict(zip(("gpu", "driver", "gpu_mhz", "gpu_memory_mhz", "gpu_celsius", "gpu_watts", "vram_mib"), found.strip().split(", ")))


if __name__ == "__main__":
    import sys
    from pathlib import Path

    snapshot = json.dumps(machine(), indent=2)
    if len(sys.argv) == 2:
        Path(sys.argv[1]).write_text(snapshot, encoding="utf8")
    else:
        print(snapshot)
