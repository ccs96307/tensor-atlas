"""Build the architecture index from a pinned Transformers release without importing it."""

import argparse
import ast
import json
from pathlib import Path
import re
from urllib.request import Request, urlopen


REPOSITORY = "huggingface/transformers"
DEFAULT_TAG = "v5.25.1"
AUTO_DIR = "src/transformers/models/auto/"
MODEL_DIR = "src/transformers/models/"


def fetch(url):
    request = Request(url, headers={"User-Agent": "Tensor-Atlas"})
    with urlopen(request, timeout=30) as response:
        return response.read().decode("utf-8")


def ordered_mapping(value):
    return isinstance(value, ast.Call) and isinstance(value.func, ast.Name) and value.func.id == "OrderedDict"


def mappings(source, names):
    result = {name: {} for name in names}
    for statement in ast.parse(source).body:
        if isinstance(statement, ast.Assign) and len(statement.targets) == 1:
            target = statement.targets[0]
            if not isinstance(target, ast.Name) or target.id not in result:
                continue
            value = statement.value
            if ordered_mapping(value):
                if value.args:
                    for entry in value.args[0].elts:
                        if isinstance(entry, ast.Starred):
                            expression = ast.unparse(entry.value)
                            match = re.fullmatch(r"list\(([A-Z0-9_]+)\.items\(\)\)", expression)
                            if not match or not result.get(match[1]):
                                raise ValueError(f"Unresolved mapping expansion {expression}")
                            result[target.id].update(result[match[1]])
                        else:
                            key, mapped = ast.literal_eval(entry)
                            result[target.id][key] = mapped
                for keyword in value.keywords:
                    if keyword.arg is None and isinstance(keyword.value, ast.Dict):
                        result[target.id].update(ast.literal_eval(keyword.value))
            elif isinstance(value, ast.Dict):
                result[target.id].update(ast.literal_eval(value))
        if isinstance(statement, ast.Expr) and isinstance(statement.value, ast.Call):
            call = statement.value
            if (isinstance(call.func, ast.Attribute) and call.func.attr == "update" and
                    isinstance(call.func.value, ast.Name) and call.func.value.id in result and len(call.args) == 1):
                result[call.func.value.id].update(ast.literal_eval(call.args[0]))
    return result


def task_label(name):
    value = name.removeprefix("MODEL_FOR_").removesuffix("_MAPPING_NAMES")
    return value.lower().replace("_", " ")


def build_index(tag, commit, auto, configuration, modeling, tree):
    names = ["CONFIG_MAPPING_NAMES", "SPECIAL_MODEL_TYPE_TO_MODULE_NAME"]
    defaults = mappings(auto, names)
    additions = mappings(configuration, names)
    configs, aliases = [{**defaults[name], **additions[name]} for name in names]
    declared = re.findall(r"^(MODEL(?:_FOR_[A-Z0-9_]+)?_MAPPING_NAMES) = OrderedDict\(", modeling, re.M)
    registered = mappings(modeling, declared)
    base = registered.pop("MODEL_MAPPING_NAMES")
    if not configs or not base or tree.get("truncated"):
        raise ValueError("Incomplete upstream mapping data.")

    paths = {entry["path"] for entry in tree["tree"]}
    rows = []
    for model_id, config in sorted(configs.items(), key=lambda pair: pair[0].lower()):
        module = aliases.get(model_id, model_id.replace("-", "_")).replace(".", "/")
        folder = MODEL_DIR + module
        model_file = folder + "/modeling_" + module.split("/")[-1] + ".py"
        candidates = [model_file, folder + "/configuration_" + module.split("/")[-1] + ".py",
                      folder + "/__init__.py", AUTO_DIR + "configuration_auto.py"]
        source = next(path for path in candidates if path in paths)
        tasks = [task_label(name) for name, entries in registered.items() if model_id in entries]
        model = base.get(model_id)
        classes = [model] if isinstance(model, str) else list(model or [])
        rows.append({"id": model_id, "config": config, "classes": classes, "tasks": tasks, "source": source})
    unresolved = (set(base) | set().union(*(set(x) for x in registered.values()))) - set(configs)
    if unresolved:
        raise ValueError(f"Missing configurations for {sorted(unresolved)}")
    return {"version": tag, "commit": commit, "entries": rows}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tag", default=DEFAULT_TAG)
    parser.add_argument("--output", type=Path, default=Path("dist/hf-architecture-index.json"))
    args = parser.parse_args()
    if not re.fullmatch(r"v\d+\.\d+\.\d+", args.tag):
        parser.error("Use a stable Transformers release tag such as v5.25.1.")
    github = f"https://api.github.com/repos/{REPOSITORY}"
    commit = json.loads(fetch(f"{github}/commits/{args.tag}"))["sha"]
    raw = f"https://raw.githubusercontent.com/{REPOSITORY}/{commit}/{AUTO_DIR}"
    tree = json.loads(fetch(f"{github}/git/trees/{commit}?recursive=1"))
    index = build_index(args.tag, commit, *(fetch(raw + name + ".py") for name in ("auto_mappings", "configuration_auto", "modeling_auto")), tree)
    args.output.write_text(json.dumps(index, separators=(",", ":"), ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"{index['version']}: indexed {len(index['entries'])} configuration IDs.")


if __name__ == "__main__":
    main()
