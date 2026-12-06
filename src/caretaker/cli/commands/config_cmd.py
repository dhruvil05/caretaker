"""
cli/commands/config_cmd.py
Phase 3 — caretaker config command.

View or edit config.json from the terminal.

Usage:
    caretaker config                        (show all config)
    caretaker config get maintenance_time   (get one value)
    caretaker config set maintenance_time 03:00
    caretaker config set user_handle Dhruvil
"""

from caretaker.paths import config_path, read_config_file, write_config_file
import click
from caretaker.cli.formatters import (
    print_success, print_error, print_info, print_warning,
    BOLD, GREY, RESET, CYAN, GREEN
)



def _load_config() -> dict:
    return read_config_file()


def _save_config(config: dict):
    write_config_file(config)


def _format_value(key: str, val) -> str:
    """Format a config value with type colouring."""
    if isinstance(val, bool):
        return (GREEN + "true" + RESET) if val else (GREY + "false" + RESET)
    if isinstance(val, (int, float)):
        return CYAN + str(val) + RESET
    if isinstance(val, str):
        if not val:
            return GREY + "(empty)" + RESET
        # Mask sensitive keys
        if any(s in key.lower() for s in ("key", "url", "password", "secret")):
            return GREY + "***hidden***" + RESET
        return GREEN + val + RESET
    if isinstance(val, dict):
        return GREY + "{…}" + RESET
    return str(val)


@click.group("config")
def config_cmd():
    """View or edit Caretaker configuration."""
    pass


@config_cmd.command("show")
def config_show():
    """Show all config values."""
    try:
        config = _load_config()
    except Exception as e:
        print_error(f"Could not load config: {e}")
        return

    print(f"\n{BOLD}{'═' * 50}{RESET}")
    print(f"  {BOLD}CARETAKER CONFIG{RESET}  {GREY}{config_path()}{RESET}")
    print(f"{BOLD}{'═' * 50}{RESET}")

    for key, val in config.items():
        if key.startswith("_comment"):
            continue
        if isinstance(val, dict):
            print(f"  {GREY}{key}{RESET}")
            for k2, v2 in val.items():
                print(f"    {GREY}{k2:<30}{RESET}  {_format_value(k2, v2)}")
        else:
            print(f"  {GREY}{key:<32}{RESET}  {_format_value(key, val)}")

    print(f"{BOLD}{'═' * 50}{RESET}\n")


@config_cmd.command("get")
@click.argument("key")
def config_get(key):
    """Get a single config value."""
    try:
        config = _load_config()
    except Exception as e:
        print_error(f"Could not load config: {e}")
        return

    if key not in config:
        print_error(f"Key '{key}' not found in config.")
        return

    val = config[key]
    print(f"{GREY}{key}{RESET}  =  {_format_value(key, val)}")


@config_cmd.command("set")
@click.argument("key")
@click.argument("value")
def config_set(key, value):
    """Set a config value. Automatically casts to correct type."""
    try:
        config = _load_config()
    except Exception as e:
        print_error(f"Could not load config: {e}")
        return

    if key not in config:
        print_warning(f"Key '{key}' not in config — will be added.")

    # Type casting: match the existing type; for a new key, true/false-like
    # words become a real boolean (a string "false" would read as "on").
    existing = config.get(key)
    word = value.strip().lower()
    try:
        if isinstance(existing, bool) or (existing is None and word in ("true", "false", "yes", "no", "on", "off")):
            typed_value = word in ("true", "1", "yes", "on")
        elif isinstance(existing, int):
            typed_value = int(value)
        elif isinstance(existing, float):
            typed_value = float(value)
        else:
            typed_value = value   # keep as string
    except ValueError:
        typed_value = value   # fallback to string

    old_val = config.get(key, "(not set)")
    config[key] = typed_value

    try:
        _save_config(config)
    except Exception as e:
        print_error(f"Could not save config: {e}")
        return

    print_success("Config updated.")
    print_info(f"  {key}:  {_format_value(key, old_val)}  →  {_format_value(key, typed_value)}")
    print_info("Restart the MCP server for changes to take effect.")


# Make bare `caretaker config` show config (not just help)
@click.pass_context
def config_cmd_default(ctx):
    if ctx.invoked_subcommand is None:
        ctx.invoke(config_show)