"""Registry and test-library commands and argument resolution."""

import argparse
from dataclasses import asdict
import json
import os
from pathlib import Path

from modellab import library
from modellab.errors import UserError
from modellab.sampling import SAMPLERS, Sampling, engine_options, sampler_values


def library_argument(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--library", type=Path, default=argparse.SUPPRESS,
                        help="External library directory. Defaults to MODELLAB_LIBRARY or ~/.local/share/modellab.")


def model_arguments(parser: argparse.ArgumentParser) -> None:
    library_argument(parser)
    parser.add_argument("--model-id", help="Registered model ID.")
    parser.add_argument("--preset", help="Named preset of the registered model.")


def sampler_arguments(parser: argparse.ArgumentParser) -> None:
    for name in SAMPLERS[:-1]:
        parser.add_argument("--" + name.replace("_", "-"), type=int if name == "top_k" else float)
    parser.add_argument("--engine-option", action="append", default=[], metavar="KEY=VALUE",
                        help="Set an extra generation option. Repeat for more options.")


def _extra(items: list[str]) -> dict:
    entries = {}
    for item in items:
        key, separator, raw = item.partition("=")
        if not separator or key in entries:
            raise UserError("expected unique engine option key=value pairs")
        try:
            value = json.loads(raw)
        except (ValueError, RecursionError):
            value = raw
        entries[key] = value
    return engine_options(entries)


def _select_entry(args: argparse.Namespace) -> library.ModelEntry | None:
    if args.model_id is not None:
        return library.Library(getattr(args, "library", None)).get(args.model_id)
    if args.preset is not None:
        raise UserError("a preset requires a model ID")
    return None


def resolve_run(args: argparse.Namespace) -> None:
    entry = _select_entry(args)
    selected = entry.sampling(args.preset) if entry is not None else Sampling()
    if args.engine is None:
        args.engine = entry.engine if entry is not None else "openai"
    args.engine_label = None
    if entry is not None:
        if args.binary is None:
            args.engine_label = entry.engine if args.engine == "openai" else args.engine
            args.engine = "openai"
        if args.model is None:
            args.model = entry.gguf[0] if args.engine != "openai" and entry.gguf else entry.served_model_id
        if args.engine == "openai":
            if args.base_url is None:
                args.base_url = entry.base_url
            if args.api_key is None:
                args.api_key = (os.environ.get(entry.api_key_env, "")
                                if entry.api_key_env and args.base_url == entry.base_url else "")
        elif args.server_context is None and args.suite != "speed":
            args.server_context = entry.context_limit
    if not args.model:
        raise UserError("provide --model or --model-id")
    if args.suite == "speed" and args.model_context_limit is None:
        if entry is None:
            raise UserError("speed requires a model context limit")
        args.model_context_limit = entry.context_limit
    settings = {**selected.settings, **{name: value for name in SAMPLERS[:-1]
                                       if (value := getattr(args, name)) is not None}}
    default_output = {"speed": 128, "coding": 1024, "writing": 512, "rp": 1024}.get(args.suite, 256)
    preset_output = settings.pop("max_tokens", default_output)
    if args.output_tokens is None:
        args.output_tokens = preset_output
    extra = {**selected.extra, **_extra(args.engine_option)}
    args.sampling = Sampling(sampler_values(settings), extra) if settings or extra else None
    if getattr(args, "judge_model_id", None):
        judge = library.Library(getattr(args, "library", None)).get(args.judge_model_id)
        if args.judge_base_url is None:
            args.judge_base_url = judge.base_url
        if args.judge_model is None:
            args.judge_model = judge.served_model_id
        if args.judge_api_key is None and judge.api_key_env and args.judge_base_url == judge.base_url:
            args.judge_api_key = os.environ.get(judge.api_key_env, "")


def resolve_fit(args: argparse.Namespace) -> None:
    entry = _select_entry(args)
    extra = entry.sampling(args.preset).extra if entry is not None else {}
    if entry is not None:
        if args.gguf is None:
            args.gguf = entry.gguf
            if args.storage_shard is None:
                args.storage_shard = entry.storage_shards
        if args.context is None:
            args.context = extra.get("context", entry.context_limit)
    if args.storage_shard is None:
        args.storage_shard = []
    if not args.gguf or type(args.context) is not int or not 0 <= args.context <= 2**63 - 1:
        raise UserError("fit requires GGUF inputs and a valid context")
    for name, default in (("kv_type", "f16"), ("kv_value_type", None), ("concurrency", 1), ("mtp", "off")):
        if getattr(args, name) is None:
            setattr(args, name, extra.get(name, default))
    if (args.kv_type not in ("f16", "q8_0", "q4_0") or args.kv_value_type not in (None, "f16", "q8_0", "q4_0")
            or type(args.concurrency) is not int or not 1 <= args.concurrency <= 2**63 - 1
            or args.mtp not in ("off", "on")):
        raise UserError("invalid fit preset settings")


_MODEL_KEYS = {"display_name", "base_url", "served_model_id", "engine", "context_limit",
               "gguf", "storage_shards", "tags", "notes", "api_key_env"}
_MODEL_STRUCTURED = {"gguf", "storage_shards", "tags"}


def registry_arguments(parser: argparse.ArgumentParser) -> None:
    library_argument(parser)
    routes = parser.add_subparsers(dest="action", required=True)
    for action in ("add", "list", "show", "edit", "remove", "preset"):
        command = routes.add_parser(action)
        library_argument(command)
        if action in ("add", "show", "edit", "remove"):
            _registry_id(command)
        if action == "add":
            for name in ("display_name", "base_url", "served_model_id", "notes", "api_key_env"):
                command.add_argument("--" + name.replace("_", "-"))
            command.add_argument("--engine", choices=library.ENGINES)
            command.add_argument("--context-limit", type=int)
            command.add_argument("--gguf", action="append")
            command.add_argument("--storage-shard", dest="storage_shards", type=int, action="append")
            command.add_argument("--tag", dest="tags", action="append")
            command.add_argument("--set", dest="edits", action="append", default=[], metavar="KEY=VALUE")
        if action == "edit":
            command.add_argument("--set", dest="edits", action="append", required=True, metavar="KEY=VALUE")
        if action == "preset":
            presets = command.add_subparsers(dest="preset_action", required=True)
            for verb in ("set", "show", "remove"):
                route = presets.add_parser(verb)
                library_argument(route)
                _registry_id(route)
                route.add_argument("--name", "--preset", required=True)
                if verb == "set":
                    sampler_arguments(route)
                    route.add_argument("--max-tokens", type=int)
                    route.add_argument("--set", dest="edits", action="append", default=[], metavar="KEY=VALUE")


def _registry_id(parser: argparse.ArgumentParser) -> None:
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("id", nargs="?")
    group.add_argument("--model-id", "--id")


def _json(value: object) -> None:
    print(json.dumps(value, sort_keys=True, indent=2, allow_nan=False))


def registry_command(args: argparse.Namespace) -> int:
    store = library.Library(getattr(args, "library", None))
    if args.action == "list":
        _json([{"id": row.id, "display_name": row.display_name, "engine": row.engine} for row in store.list()])
        return 0
    model = args.model_id or args.id
    if args.action in ("add", "edit"):
        changes = library.updates(args.edits, _MODEL_KEYS, numeric={"context_limit"}, structured=_MODEL_STRUCTURED)
        if changes.get("api_key_env") == "":
            changes["api_key_env"] = None
        if args.action == "add":
            explicit = {name: getattr(args, name) for name in _MODEL_KEYS if getattr(args, name) is not None}
            _json(asdict(store.add({"id": model, "engine": "openai", **changes, **explicit})))
        else:
            _json(asdict(store.edit(model, changes)))
    elif args.action == "show":
        _json(asdict(store.get(model)))
    elif args.action == "remove":
        store.remove(model)
    elif args.preset_action == "show":
        row = store.get(model)
        row.sampling(args.name)
        _json(row.presets[args.name])
    elif args.preset_action == "set":
        edits = library.updates(args.edits, {*SAMPLERS, "engine_options"}, numeric=set(SAMPLERS),
                                structured={"engine_options"})
        edits.update({name: getattr(args, name) for name in SAMPLERS if getattr(args, name) is not None})
        extra = {**engine_options(edits.pop("engine_options", {})), **_extra(args.engine_option)}
        store.change_preset(model, args.name, {**edits, "engine_options": extra})
    else:
        store.change_preset(model, args.name, None)
    return 0
