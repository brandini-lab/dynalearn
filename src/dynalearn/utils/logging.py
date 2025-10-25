from pathlib import Path
from rich.console import Console
from rich.table import Table
import time

console = Console()

def log_kv(title: str, **kv):
    table = Table(title=title, show_header=True, header_style="bold magenta")
    table.add_column("Key")
    table.add_column("Value")
    for k, v in kv.items():
        table.add_row(str(k), str(v))
    console.print(table)

def timestamped_dir(root: str) -> str:
    t = time.strftime("%Y%m%d-%H%M%S")
    p = Path(root) / t
    p.mkdir(parents=True, exist_ok=True)
    return str(p)
