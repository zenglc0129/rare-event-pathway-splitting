from pathlib import Path
from datetime import datetime, timezone
import csv
import hashlib
import json
import os

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
SIZES = [16, 64, 256]
for key in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS',
            'NUMEXPR_NUM_THREADS', 'NUMBA_NUM_THREADS', 'BLIS_NUM_THREADS',
            'VECLIB_MAXIMUM_THREADS'):
    os.environ[key] = '1'
os.environ['CUDA_VISIBLE_DEVICES'] = ''
os.environ['MPLCONFIGDIR'] = str(HERE / '.mpl-cache')

import psutil
SELF = psutil.Process()
SELF.cpu_affinity([SELF.cpu_affinity()[0]])
MEMORY_LIMIT = 1024**3
if os.name == 'nt':
    import ctypes
    from ctypes import wintypes as w
    # A private Windows job provides a hard per-process committed-memory limit.
    # The experiment starts no child processes.
    class Basic(ctypes.Structure):
        _fields_ = [('per_process_user', ctypes.c_longlong), ('per_job_user', ctypes.c_longlong),
                    ('flags', w.DWORD), ('min_working', ctypes.c_size_t), ('max_working', ctypes.c_size_t),
                    ('processes', w.DWORD), ('affinity', ctypes.c_size_t),
                    ('priority', w.DWORD), ('scheduling', w.DWORD)]
    class Extended(ctypes.Structure):
        _fields_ = [('basic', Basic), ('io', ctypes.c_ulonglong * 6),
                    ('process_memory', ctypes.c_size_t), ('job_memory', ctypes.c_size_t),
                    ('peak_process', ctypes.c_size_t), ('peak_job', ctypes.c_size_t)]
    api = ctypes.WinDLL('kernel32', use_last_error=True)
    api.CreateJobObjectW.argtypes = [w.LPVOID, w.LPCWSTR]
    api.CreateJobObjectW.restype = w.HANDLE
    api.SetInformationJobObject.argtypes = [w.HANDLE, ctypes.c_int, w.LPVOID, w.DWORD]
    api.AssignProcessToJobObject.argtypes = [w.HANDLE, w.HANDLE]
    job = api.CreateJobObjectW(None, None)
    limits = Extended()
    limits.basic.flags = 0x100  # JOB_OBJECT_LIMIT_PROCESS_MEMORY
    limits.process_memory = 900 * 1024**2
    if not job or not api.SetInformationJobObject(job, 9, ctypes.byref(limits), ctypes.sizeof(limits)):
        raise ctypes.WinError(ctypes.get_last_error())
    if not api.AssignProcessToJobObject(job, w.HANDLE(-1)):
        raise ctypes.WinError(ctypes.get_last_error())

def stamp():
    return datetime.now(timezone.utc).isoformat()

def peak():
    info = SELF.memory_info()
    value = getattr(info, 'peak_wset', info.rss)
    if value >= MEMORY_LIMIT:
        raise RuntimeError('RSS limit exceeded')
    return value

def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()

def read_csv(path):
    with path.open(encoding='utf-8-sig', newline='') as stream:
        return list(csv.DictReader(stream))

def write_csv(path, rows):
    with path.open('x', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

def write_json(path, value):
    with path.open('x', encoding='utf-8') as stream:
        json.dump(value, stream, indent=2, allow_nan=False)

def verify_seal():
    receipt = json.loads((HERE/'seal.json').read_text())
    for group, base in [('local_sha256', HERE), ('core_sha256', ROOT)]:
        for name, value in receipt[group].items():
            if digest(base/name) != value:
                raise RuntimeError(f'file changed: {base/name}')
    return json.loads((HERE/'design.json').read_text())
