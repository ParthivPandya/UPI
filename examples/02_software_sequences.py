"""Example 2: Software Event Sequences & Python AST Discovery."""

from veripattern import Modality, PatternEngine


def main() -> None:
    engine = PatternEngine()

    logs = [
        ["login", "auth_fail", "rate_limit", "lock_account"],
        ["login", "ok", "read", "logout"],
        ["login", "auth_fail", "rate_limit", "lock_account"],
        ["login", "auth_fail", "rate_limit", "lock_account"],
        ["login", "ok", "write", "logout"],
    ]
    ds_logs = engine.ingest(logs, modality=Modality.SEQUENTIAL, domain="auth_security")
    for c in engine.discover(ds_logs, min_support=0.4):
        engine.register(c)
        print(f"[SEQ] {c.pattern.pattern_id}: {c.pattern.name}")

    code = "def scan(items):\n  for a in items:\n    for b in items:\n      pass\n  try:\n    return 1\n  except Exception:\n    return 0\n"
    ds_code = engine.ingest(code, modality=Modality.CODE, domain="python_backend")
    for c in engine.discover(ds_code):
        engine.register(c)
        print(f"[AST] {c.pattern.pattern_id}: {c.pattern.name}")


if __name__ == "__main__":
    main()
