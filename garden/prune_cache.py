"""Keep in cache/ only the LLM responses that the protocol actually reads.
Run the protocol with GARDEN_CACHE_LOG=<file> (scripts/run_all.sh does this), then
    python prune_cache.py <file> [<file> ...]           # dry run: counts only
    python prune_cache.py <file> [<file> ...] --apply   # moves unused entries to cache_unused/ (nothing is deleted)"""
import sys
from pathlib import Path

CACHE = Path(__file__).resolve().parent.parent / "cache"
UNUSED = CACHE.parent / "cache_unused"

args = [a for a in sys.argv[1:] if a != "--apply"]
if not args:
    sys.exit(__doc__)
used = set()
for f in args:
    used |= {l.strip() for l in open(f) if l.strip()}
files = sorted(CACHE.glob("*.json"))
unused = [p for p in files if p.stem not in used]
missing = used - {p.stem for p in files}
print(f"cache entries: {len(files)}, read by the protocol: {len(used)}, unused: {len(unused)}, "
      f"logged but not in cache: {len(missing)}")
if "--apply" in sys.argv:
    UNUSED.mkdir(exist_ok=True)
    for p in unused:
        p.rename(UNUSED / p.name)
    print(f"moved {len(unused)} entries to {UNUSED}")
