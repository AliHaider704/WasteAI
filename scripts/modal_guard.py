# File: scripts/modal_guard.py
"""Offline Modal GPU spend ledger, privacy check (D-008), and ephemeral Volume purge guard."""
from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_LEDGER = ROOT.parent / "waste_context" / "eval_reports" / "modal_spend_ledger.json"
DEFAULT_ENV_EXAMPLE = ROOT / "server" / ".env.example"
HARD_BUDGET_USD = 24.0


def resolve_modal_bin() -> list[str]:
    """Return command prefix to invoke modal CLI safely without hardcoded user paths."""
    found = shutil.which("modal")
    if found:
        return [found]
    sibling = Path(sys.executable).parent / ("modal.exe" if os.name == "nt" else "modal")
    if sibling.is_file():
        return [str(sibling)]
    return [sys.executable, "-m", "modal"]


def check_fallback_disabled(env_example_path: Path = DEFAULT_ENV_EXAMPLE) -> bool:
    """Assert MODAL_FALLBACK_ENABLED=false in env template and process env (D-008 privacy)."""
    if os.getenv("MODAL_FALLBACK_ENABLED", "false").strip().lower() not in ("", "false", "0", "no"):
        raise RuntimeError("MODAL_FALLBACK_ENABLED must stay false in environment")
    if env_example_path.is_file():
        for raw in env_example_path.read_text(encoding="utf-8").splitlines():
            line = raw.strip()
            if line.startswith("MODAL_FALLBACK_ENABLED="):
                val = line.split("=", 1)[1].strip().lower()
                if val != "false":
                    raise RuntimeError(f"Expected MODAL_FALLBACK_ENABLED=false, got {val!r}")
                return True
    raise FileNotFoundError(f"MODAL_FALLBACK_ENABLED missing in {env_example_path}")


def _finite_nonneg(val: float, label: str) -> float:
    fval = float(val)
    if not math.isfinite(fval) or fval < 0.0:
        raise ValueError(f"{label} must be finite and >= 0, got {val!r}")
    return fval


def load_ledger(path: Path = DEFAULT_LEDGER) -> dict:
    """Load spend ledger JSON or return clean zero-initialized structure."""
    if not path.is_file():
        return {"cap_usd": HARD_BUDGET_USD, "total_usd": 0.0, "jobs": []}
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or "jobs" not in data:
        raise ValueError(f"Invalid ledger structure at {path}")
    data.setdefault("cap_usd", HARD_BUDGET_USD)
    data["total_usd"] = round(
        sum(_finite_nonneg(j.get("usd", 0.0), "job.usd") for j in data["jobs"]), 4,
    )
    return data


def _save_ledger(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_bytes((json.dumps(data, indent=2) + "\n").encode("utf-8"))
    os.replace(tmp, path)


def check_budget(
    path: Path = DEFAULT_LEDGER, planned_usd: float = 0.0, cap: float = HARD_BUDGET_USD,
) -> dict:
    """Fail closed if accumulated spend + planned job would exceed cap."""
    p_usd = _finite_nonneg(planned_usd, "planned_usd")
    c_usd = _finite_nonneg(cap, "cap")
    data = load_ledger(path)
    total = float(data["total_usd"])
    if total + p_usd > c_usd + 1e-9:
        raise ValueError(
            f"Modal cap exceeded: spent={total:.2f} + planned={p_usd:.2f} > cap={c_usd:.2f}"
        )
    if not path.is_file():
        _save_ledger(path, data)
    return {"spent_usd": total, "planned_usd": p_usd, "remaining_usd": round(c_usd - total, 4)}


def record_spend(
    path: Path, job_name: str, usd: float, notes: str = "", cap: float = HARD_BUDGET_USD,
) -> dict:
    """Record a Modal job spend atomically after verifying cap."""
    j_usd = _finite_nonneg(usd, "usd")
    c_usd = _finite_nonneg(cap, "cap")
    if not job_name.strip():
        raise ValueError("job_name must be non-empty")
    data = load_ledger(path)
    new_total = round(float(data["total_usd"]) + j_usd, 4)
    if new_total > c_usd + 1e-9:
        raise ValueError(f"Modal cap exceeded: {new_total:.2f} > {c_usd:.2f}")
    data["jobs"].append({
        "ts": datetime.now(UTC).isoformat(),
        "job": job_name.strip(),
        "usd": round(j_usd, 4),
        "notes": notes.strip(),
    })
    data["total_usd"] = new_total
    _save_ledger(path, data)
    return data


def list_volumes(modal_bin: list[str] | None = None) -> list[str]:
    """List active Modal Volume names cleanly."""
    cmd = (modal_bin or resolve_modal_bin()) + ["volume", "list", "--json"]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        raise RuntimeError(proc.stderr.strip() or proc.stdout.strip() or "modal volume list failed")
    raw = proc.stdout.strip()
    if not raw or raw == "[]":
        return []
    parsed = json.loads(raw)
    names: list[str] = []
    for item in parsed:
        if isinstance(item, dict) and (item.get("Name") or item.get("name")):
            names.append(str(item.get("Name") or item.get("name")))
        elif isinstance(item, str):
            names.append(item)
    return names


def purge_volumes(
    modal_bin: list[str] | None = None, prefix: str = "wasteai-", confirm: bool = False,
) -> list[str]:
    """Delete matching ephemeral Modal volumes when confirm=True; fail closed on blank prefix."""
    clean_prefix = prefix.strip()
    if not clean_prefix:
        raise ValueError("Refusing volume purge with empty/whitespace prefix")
    vols = [v for v in list_volumes(modal_bin) if v.startswith(clean_prefix)]
    if not vols or not confirm:
        return vols
    base = modal_bin or resolve_modal_bin()
    deleted: list[str] = []
    for name in vols:
        proc = subprocess.run(
            base + ["volume", "delete", name, "-y"], capture_output=True, text=True, check=False,
        )
        if proc.returncode != 0:
            raise RuntimeError(f"Failed deleting volume {name}: {proc.stderr or proc.stdout}")
        deleted.append(name)
    return deleted


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--ledger", type=Path, default=DEFAULT_LEDGER)
    ap.add_argument("--env-example", type=Path, default=DEFAULT_ENV_EXAMPLE)
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--planned-usd", type=float, default=0.0)
    ap.add_argument("--record-job", default="")
    ap.add_argument("--usd", type=float, default=0.0)
    ap.add_argument("--notes", default="")
    ap.add_argument("--list-volumes", action="store_true")
    ap.add_argument("--purge-volumes", action="store_true")
    ap.add_argument("--prefix", default="wasteai-")
    ap.add_argument("--confirm", action="store_true")
    args = ap.parse_args(argv)

    if args.check:
        check_fallback_disabled(args.env_example)
        res = check_budget(args.ledger, args.planned_usd)
        print(f"OK modal_guard: spent=${res['spent_usd']:.2f}, remaining=${res['remaining_usd']:.2f}")
    if args.record_job:
        data = record_spend(args.ledger, args.record_job, args.usd, args.notes)
        print(f"RECORDED {args.record_job}=${args.usd:.2f} | total=${data['total_usd']:.2f}")
    if args.list_volumes:
        vols = list_volumes()
        print(f"VOLUMES ({len(vols)}):", vols)
    if args.purge_volumes:
        if not args.confirm:
            vols = purge_volumes(prefix=args.prefix, confirm=False)
            print(f"DRY_RUN matching volumes ({len(vols)}):", vols)
        else:
            deleted = purge_volumes(prefix=args.prefix, confirm=True)
            print(f"PURGED volumes ({len(deleted)}):", deleted)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
