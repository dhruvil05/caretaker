"""
cli/commands/connect_cmd.py
0.7 — `caretaker connect [APP]` / `caretaker disconnect APP`: add Caretaker to
the AI apps on this computer (or remove it) without editing config files.
"""

import sys

import click

from caretaker.cli.formatters import BOLD, GREEN, GREY, RED, RESET, YELLOW

_STATE = {"connected": f"{GREEN}connected{RESET}", "not_connected": f"{YELLOW}not connected{RESET}",
          "unreadable": f"{RED}can't change{RESET}", "not_installed": f"{GREY}not found{RESET}"}


def _list() -> None:
    from caretaker.connect import IN_CONTAINER_NOTE, detect
    from caretaker.paths import in_container
    if in_container():
        print(IN_CONTAINER_NOTE)
        return
    print(f"\n{BOLD}AI apps on this computer{RESET}\n")
    for a in detect():
        print(f"  {a['id']:<16} {a['name']:<16} {_STATE[a['state']]}")
        if a["note"]:
            print(f"  {'':<16} {GREY}{a['note']}{RESET}")
    print(f"\n  Connect one with {BOLD}caretaker connect <app>{RESET}, e.g. caretaker connect cursor.\n")


def _change(action, app_id: str) -> None:
    from caretaker.connect import ConnectError
    try:
        result = action(app_id)
    except KeyError:
        from caretaker.connect import apps
        print(f"{RED}Unknown app '{app_id}'.{RESET} Choose one of: {', '.join(a.id for a in apps())}")
        sys.exit(2)
    except ConnectError as e:
        print(f"{RED}{e}{RESET}")
        sys.exit(1)
    print(f"{GREEN if result['changed'] else GREY}{result['message']}{RESET}")
    if result["backup"]:
        print(f"{GREY}Previous config saved as {result['backup']}{RESET}")


@click.command("connect")
@click.argument("app", required=False)
def connect_cmd(app):
    """Connect Caretaker to an AI app (no app: list the apps found)."""
    if not app:
        _list()
        return
    from caretaker.connect import connect
    _change(connect, app)


@click.command("disconnect")
@click.argument("app")
def disconnect_cmd(app):
    """Remove Caretaker from an AI app (its other settings stay as they are)."""
    from caretaker.connect import disconnect
    _change(disconnect, app)
