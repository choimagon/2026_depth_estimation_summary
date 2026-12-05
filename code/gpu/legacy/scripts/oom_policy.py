"""Record confirmed GPU memory failures for the original batch-one evaluation."""
import re
import sqlite3

CUDA_MEMORY_ERROR = re.compile(
    r'cuda\s+out of memory|cuda error:\s*out of memory|cuda_error_out_of_memory|cudaerrormemoryallocation',
    re.IGNORECASE,
)
TF_GPU_ALLOCATOR = re.compile(r'GPU[_:]\d+_bfc|allocator[^\n]*GPU[^\n]*BFC', re.IGNORECASE)
OOM_PLACEHOLDER = '-'


def is_cuda_oom(error):
    message = str(error)
    if CUDA_MEMORY_ERROR.search(message):
        return True
    if type(error).__name__ == 'OutOfMemoryError' and ('cuda' in message.lower() or 'gpu' in message.lower()):
        return True
    return type(error).__name__ == 'ResourceExhaustedError' and bool(
        re.search(r'out of memory|\bOOM\b', message, re.IGNORECASE) and TF_GPU_ALLOCATOR.search(message)
    )


def record_oom(database, model, dataset, run, stage, message):
    with sqlite3.connect(database, timeout=30) as db:
        db.execute('''CREATE TABLE IF NOT EXISTS gpu_oom
                      (model TEXT, dataset TEXT, run TEXT, stage TEXT, message TEXT,
                       PRIMARY KEY (model, dataset))''')
        db.execute('INSERT OR IGNORE INTO gpu_oom VALUES (?, ?, ?, ?, ?)',
                   (model, dataset, run, stage, str(message)))


def read_ooms(database):
    if not database.is_file():
        return {}
    with sqlite3.connect(f'file:{database}?mode=ro', uri=True, timeout=30) as db:
        if not db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='gpu_oom'").fetchone():
            return {}
        records = db.execute('SELECT model, dataset, run, stage, message FROM gpu_oom')
        return {(model, dataset): dict(run=run, stage=stage, message=message)
                for model, dataset, run, stage, message in records}


def oom_for(records, model, dataset):
    exact = records.get((model, dataset))
    if exact is not None:
        return {**exact, 'scope': 'dataset'}
    loading = records.get((model, ''))
    if loading is not None:
        return {**loading, 'scope': 'load'}
    return None
