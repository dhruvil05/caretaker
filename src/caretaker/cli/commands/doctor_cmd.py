"""
cli/commands/doctor_cmd.py
0.5 — `caretaker doctor [--setup]`: check the installation and print fixes;
with --setup also print config snippets for AI apps (or use `caretaker connect`).
"""

import json

import click

from caretaker.cli.formatters import BOLD, GREEN, GREY, RED, RESET, YELLOW


@click.command("doctor")
@click.option("--setup", is_flag=True, help="Also show the config to add Caretaker to your AI apps")
def doctor_cmd(setup):
    """Check that Caretaker is set up correctly, with plain-language fixes."""
    from caretaker.connect import apps, snippet, status
    from caretaker.doctor import run_checks

    icons = {"ok": f"{GREEN}✓{RESET}", "warn": f"{YELLOW}!{RESET}", "error": f"{RED}✗{RESET}"}
    print(f"\n{BOLD}Caretaker doctor{RESET}\n")
    checks = run_checks()
    for c in checks:
        print(f"  {icons[c['status']]}  {BOLD}{c['title']}{RESET}  {GREY}{c['detail']}{RESET}")
        if c["fix"]:
            print(f"       → {c['fix']}")

    found = [s for s in (status(a) for a in apps()) if s["state"] != "not_installed"]
    if found:
        print(f"\n{BOLD}AI apps found{RESET}")
        for s in found:
            state = {"connected": f"{GREEN}connected{RESET}", "not_connected": f"{YELLOW}not connected{RESET}",
                     "unreadable": f"{RED}{s['note']}{RESET}"}[s["state"]]
            print(f"  {s['name']:<34} {state}\n  {GREY}{s['path']}{RESET}")

    if setup:
        print(f"\n{BOLD}Add Caretaker to an AI app{RESET}  {GREY}(or simply: caretaker connect <app>){RESET}")
        for a in apps():
            sn = snippet(a)
            print(f"\n  {BOLD}{a.name}{RESET}  {GREY}({a.where}){RESET}")
            body = sn.get("command") or json.dumps(sn["json"], indent=2)
            print("\n".join("    " + line for line in body.splitlines()))
    elif any(c["id"] == "clients" and c["status"] != "ok" for c in checks):
        print(f"\n  Run {BOLD}caretaker connect{RESET} to connect your AI apps.")

    problems = sum(c["status"] == "error" for c in checks)
    warnings = sum(c["status"] == "warn" for c in checks)
    print(f"\n  {problems} problem(s), {warnings} suggestion(s).\n")
