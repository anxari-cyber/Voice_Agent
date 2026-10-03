from __future__ import annotations

import argparse
import asyncio

from voice.audio_devices import AudioDeviceError, format_devices, list_devices


def run(args: argparse.Namespace, listen: bool = False) -> None:
    """Console mode: load everything once, warm it up, then talk until Ctrl+C. `listen`: the
    listen test, Nexa only shows (and saves) what speech recognition heard, it never answers."""
    from app.engine import STEPS, EngineError, build_engine

    names = dict(STEPS)
    print("Starting Nexa (everything runs locally)...")

    def progress(step: str, status: str, detail: str) -> None:
        if status == "active":
            suffix = f" ({detail})" if detail else ""
            print(f"  Loading {names[step].lower()}{suffix}...", flush=True)

    def log(text: str) -> None:
        print()
        print(text)

    def ignored(text: str, why: str) -> None:
        print(f"  [ignored: {text!r} - {why}]", flush=True)

    try:
        engine = build_engine(progress=progress, log=log, on_ignored=ignored)
    except EngineError as error:
        raise SystemExit(str(error)) from None
    print()
    if listen:
        engine.orchestrator.listen_only = True
        engine.frontend.listen_log.enabled = True
        engine.orchestrator.ui.heard = lambda text, unsure: print(
            f"  heard: {text}" + (f"   [unsure: {', '.join(unsure)}]" if unsure else ""), flush=True)
        print(f"Listen test: Nexa won't answer. Audio + text go to {engine.frontend.listen_log.folder}")
    print(f"Ready in {engine.startup_s:.0f} s. Speak whenever you like.")
    print("Plugging in / unplugging a headset is fine: the agent switches automatically.")
    print("Press Ctrl+C to quit.")
    try:
        asyncio.run(engine.orchestrator.run())
    except KeyboardInterrupt:
        pass
    finally:
        engine.close()
        player = engine.player
        print()
        print(f"Bye. {len(engine.orchestrator.turns)} turns. Audio underflows: {player.underflows}, "
              f"gaps: {player.starved_blocks}. Latency log: {engine.settings.latency_log}")


def main() -> None:
    parser = argparse.ArgumentParser(prog="voiceai", description="Nexa - local voice AI agent")
    parser.add_argument(
        "--list-devices", action="store_true", help="Show available microphones and speakers"
    )
    commands = parser.add_subparsers(dest="command")
    commands.add_parser("run", help="Start Nexa in the console and talk to it")
    commands.add_parser("listen", help="Listen test: only show and save what speech recognition heard")
    commands.add_parser("app", help="Start the Nexa desktop app")
    args = parser.parse_args()

    if args.list_devices:
        from voice.windows_audio import default_device_names

        print(format_devices(list_devices(), default_device_names()))
    elif args.command in ("run", "listen"):
        try:
            run(args, listen=args.command == "listen")
        except AudioDeviceError as error:
            raise SystemExit(f"\n{error}") from None
    elif args.command == "app":
        from app.desktop import main as desktop_main

        desktop_main()
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
