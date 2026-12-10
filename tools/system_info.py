import os
import platform

import psutil   
import cpuinfo


def general_info():
    info = cpuinfo.get_cpu_info()
    return {
        "OS": platform.system(),
        "Architecture": platform.machine(),
        "Processor": info.get("brand_raw", "Unknown CPU"),
        "CPU Cores": os.cpu_count(),
    }


def ram_info():
    ram = psutil.virtual_memory()

    return {
        "Total": round(ram.total / (1024**3), 2),
        "Available": round(ram.available / (1024**3), 2),
        "Used": round(ram.used / (1024**3), 2),
        "Usage": ram.percent,
    }


def disk_info():
    disks = {}

    for partition in psutil.disk_partitions():
        try:
            usage = psutil.disk_usage(partition.mountpoint)

            disks[partition.device] = {
                "Mountpoint": partition.mountpoint,
                "Filesystem": partition.fstype,
                "Total_GB": round(usage.total / (1024**3), 2),
                "Free_GB": round(usage.free / (1024**3), 2),
                "Usage": usage.percent,
            }
        except PermissionError:
            return None

    return disks

def system_info(prompt: str):
    response: str = ""
    
    gn_info: dict = general_info()
    rm_info: dict = ram_info()
    disks = disk_info()

    # General Info
    response += f"You are running {gn_info['OS']} with an {gn_info['Architecture']} {gn_info['Processor']}. "

    # Ram Info
    response += f"You have {rm_info['Total']}GB(s) of RAM. \n"

    # Disk Info
    response += "The following items lists your disks and the amount of storage \n"
    for disk, dsk_info in disks.items():
        response += (
            f"{disk}: "
            f"{dsk_info['Total_GB']}GB of storage, "
            f"{dsk_info['Free_GB']}GB free.\n"
        )

    return response

if __name__ == "__main__":

    print(system_info(""))