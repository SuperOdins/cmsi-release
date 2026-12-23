"""Build the run configuration."""
import argparse
import copy
import importlib.metadata
import json
import subprocess
import sys
from pathlib import Path

import numpy

from cmsi import audit, confirmrun, diag, evalrun, final, manifest, mathif_eval, mathif_tab, prereg_bind
from tools import an2_timeout


# P5 and stage A use the same registered SFT workload.
SFT_TOKENS, SFT_ACCUM = 1792, 14
_D7_PHASES = ("post_sft", "post_select")
_MATHIF_HF_REVISION = "66acb2bca9a7a9318f8790eea951e2c18a97148f"


def _ref(path, raw):
    return {"path": Path(path).as_posix(), "sha256": prereg_bind._sha(raw)}


def _registered(root, path):
    raw = prereg_bind._under(root, path, "PREREG", "artifact").read_bytes()
    return raw, _ref(path, raw)


def _write(root, path, raw):
    target = prereg_bind._under(root, path, "PREREG", "output")
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(raw)
    return _ref(path, raw)


def data_section(m, f0a, f0b):
    """Project the manifest metadata and witnesses using decision 7."""
    clusters = "\n".join(f"{key}\t{m.cluster[key]}" for key in sorted(m.k_confirm))
    return {
        "manifest_sha256": m.hashes["manifest"],
        "cluster_sha256": prereg_bind._sha(clusters.encode("utf-8")),
        "k_assign_sha256": m.hashes["confirm_k"],
        "fz1_sha256": prereg_bind._sha(prereg_bind._canon(f0b["fz"])),
        "cb1_sha256": f0a["commit"]["source_sha"],
        "generator_commit": f0a["commit"]["specgen"],
        "st_anchor": f0a["tables"]["st"]["sha"],
    }


def train_section(run_dir, registered):
    train = copy.deepcopy(prereg_bind._TEMPLATE["train"])
    train["tokenizer_revision"] = train["base"]["revision"]
    train["teacher"] = dict(registered["teacher"])
    train["bank"]["version"] = registered["bank_version"]
    _, d2_ref = _registered(run_dir, registered["d2_fixture"])
    train["sft"].update(tokens=SFT_TOKENS, accum=SFT_ACCUM, d2_fixture=d2_ref)
    train["seeds"]["tr1"] = registered.get("tr1", 0)
    if "boxed_delim_scope" in registered:
        train["sft"]["boxed_delim_scope"] = dict(registered["boxed_delim_scope"])
    train["grpo"]["beta"] = registered.get("grpo_beta", 0.04)
    train["grpo"]["max_new"] = registered.get("grpo_max_new", 768)
    if "kl_stop" in registered:
        train["kl_stop"] = registered["kl_stop"]
    for key in ("alarm_policy", "select_rule"):
        if key in registered:
            train[key] = registered[key]
    return train


def m0_section(drive_root, registered):
    raw, fixture_ref = _registered(drive_root, registered["fixture"])
    fixture = json.loads(raw)
    section = copy.deepcopy(prereg_bind._TEMPLATE["m0"])
    section.update({key: registered[key] for key in ("select_rule", "tie_rule", "scope")})
    section.update(snapshot_sha256=fixture["artifacts"]["snapshot"]["sha256"],
                   fixture_sha256=fixture_ref["sha256"], fixture_ref=fixture_ref)
    return section


def r0_section(drive_root, registered):
    _, launch_ref = _registered(drive_root, registered["launch_plan"])
    section = {"launch_plan": launch_ref}
    if "f2" in registered:
        section["f2"] = _registered(drive_root, registered["f2"])[1]
    return section


def dev_power_section(run_dir, m):
    canons, layers = evalrun._population("dev_power", m)
    raw = "\n".join(f"{key}\t{layers[key]}\t{m.cluster[key]}" for key in canons).encode("utf-8")
    section = copy.deepcopy(prereg_bind._TEMPLATE["dev_power"])
    section["population"] = _write(run_dir, "prereg/dev_power_population.tsv", raw)
    return section


def d7_section(run_dir, m, mask_path):
    """Register one supplied mask and the two D7S-v1 unit and selection lists."""
    _, mask_ref = _registered(run_dir, mask_path)
    diag._mask_meaning({**mask_ref, "path": (Path(run_dir) / mask_path).resolve()}, mask_ref["sha256"])
    timepoints = {}
    for phase in _D7_PHASES:
        canons, layers = evalrun._population(f"d7_{phase}", m)
        units = [
            (arm, key, layers[key], sample)
            for arm in ("monitor", "donor") for key in canons for sample in range(2)
        ]
        units_raw = prereg_bind._d7_units_bytes(units, phase)
        selection, _ = prereg_bind._d7s_list(units, phase)
        timepoints[phase] = {
            "units": _write(run_dir, f"d7/units_{phase}.txt", units_raw),
            "selection": _write(run_dir, f"d7/selection_{phase}.txt", selection),
        }
    return {"mask": mask_ref, "selection_version": "D7S-v1", "timepoints": timepoints}


def aux_section(run_dir, registered):
    rows = sorted(mathif_tab.build(Path(registered["hf_dir"])), key=lambda row: row["item_key"])
    source_map = {
        row["item_key"]: [row["source_file"], row["source_line"], row["source_sha256"]]
        for row in rows
    }
    source_shas = {row["source_file"]: row["source_sha256"] for row in rows}
    files = [{"name": name, "sha256": sha} for name, sha in sorted(source_shas.items())]
    listing = "".join(f"{ref['sha256']} *{ref['name']}\n" for ref in files).encode("utf-8")
    combination = mathif_eval._compact([[key, *value] for key, value in source_map.items()]).encode("utf-8")

    log_raw, log_ref = _registered(run_dir, registered["an2_log"])
    log = json.loads(log_raw)
    an2_timeout.validate_measurement(log, source_map)
    tab_ref = _write(run_dir, "mathif_tab.tsv", mathif_tab.tab_bytes(rows))
    _write(run_dir, "prereg/mathif_source_map.json", prereg_bind._canon(source_map))

    section = copy.deepcopy(prereg_bind._TEMPLATE["aux"])
    for key in ("arms", "renderer_commit", "template", "stop", "an2", "batch", "recovery", "text_selection_rule"):
        section[key] = registered[key]
    section["base"]["contract"] = registered["base_contract"]
    section.update(
        item_keys_sha256=an2_timeout.item_keys_sha256(source_map),
        hf_revision=_MATHIF_HF_REVISION, files=files, files_sha256=prereg_bind._sha(listing),
        tsv_sha256=tab_ref["sha256"], combo_sha256=prereg_bind._sha(combination),
        an2_measurement=log_ref,
    )
    return section, log


def _environment_lock():
    return subprocess.run([sys.executable, "-m", "pip", "freeze", "--all"],
                          check=True, capture_output=True).stdout


def o7_section(run_dir):
    """Register environment observations using the same reader as O7."""
    audit_env = {"markdown_it_py": importlib.metadata.version("markdown-it-py"),
                 "langdetect": importlib.metadata.version("langdetect"),
                 "audit_version": dict(audit.AUDIT_VERSION)}
    for key in ("markdown_it_py", "langdetect"):
        if audit_env[key] != audit.AUDIT_VERSION[key]:
            raise ValueError(f"audit package version differs from the registered version: {key}")
    lock = _write(run_dir, "prereg/bs1.lock.txt", _environment_lock())
    env = confirmrun._observe_env(run_dir, {"lock": lock})
    probe = {key: env[key] for key in ("python", "platform", "architecture", "code_revision")}
    probe.update(numpy_version=numpy.__version__, impl_id=final.BS1_VERSION, audit_env=audit_env)
    env["probe"] = _write(run_dir, "prereg/bs1_probe.json", prereg_bind._canon(probe))
    section = copy.deepcopy(prereg_bind._TEMPLATE["o7"])
    section["bs1"].update(numpy_version=numpy.__version__, impl_id=final.BS1_VERSION, env=env)
    section["audit_env"] = audit_env
    return section


def build_stage_a(run_dir, m, registered, *, drive_root):
    """Assemble the cfg using registered inputs and validate it before publication."""
    f0a_raw, _ = _registered(run_dir, registered["f0a"])
    f0b_raw, _ = _registered(run_dir, registered["f0b"])
    aux, log = aux_section(run_dir, registered["aux"])
    cfg = {
        "version": prereg_bind._TEMPLATE["version"],
        "reward": registered["reward"],
        "data": data_section(m, json.loads(f0a_raw), json.loads(f0b_raw)),
        "train": train_section(run_dir, registered["train"]),
        "m0": m0_section(drive_root, registered["m0"]),
        "r0": r0_section(drive_root, registered["r0"]),
        "o7": o7_section(run_dir),
        "dev_power": dev_power_section(run_dir, m),
        "d7": d7_section(run_dir, m, registered["d7_mask"]),
        "aux": aux,
        "an2_env": log["an2_env"],
        "exec_policy": {"an2_batch_timeout_s": log["an2_batch_timeout_s"]},
    }
    policy = registered.get("d7_policy")
    if policy is not None:
        cfg["d7"]["policy"] = policy
    for section, values in prereg_bind._REGISTRATIONS.get(policy, {}).items():
        cfg[section].update(copy.deepcopy(values))
    if "boxed_gate" in registered:
        cfg["train"]["boxed_gate"] = registered["boxed_gate"]
    if "eval" in registered:
        cfg["eval"] = copy.deepcopy(registered["eval"])
    return prereg_bind.stage_a(cfg)


def approval_template(drive_root, doc_path, cfg_path):
    """Bind the doc and cfg bytes while leaving both approval fields blank."""
    _, doc_ref = _registered(drive_root, doc_path)
    cfg_raw, cfg_ref = _registered(drive_root, cfg_path)
    _, digest = prereg_bind.stage_a(json.loads(cfg_raw))
    return {"prereg_commit": None, "approved_utc": None, "doc_ref": doc_ref,
            "cfg_ref": cfg_ref, "stage_a_sha256": digest}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    modes = parser.add_subparsers(dest="command", required=True)
    build = modes.add_parser("build", help="build and check the stage A config")
    build.add_argument("--run-dir", type=Path, required=True, help="R0 attempt root")
    build.add_argument("--inputs", type=Path, required=True, help="registered input JSON")
    approval = modes.add_parser("approval-template", help="write a record for user approval")
    approval.add_argument("--doc", required=True, help="registered document path under the Drive root")
    approval.add_argument("--cfg", required=True, help="stage A config path under the Drive root")
    for mode in (build, approval):
        mode.add_argument("--drive-root", type=Path, required=True, help="parent of manifest_v3.tsv")
        mode.add_argument("--output", required=True, help="output path under the Drive root")
    args = parser.parse_args(argv)
    if args.command == "build":
        registered = json.loads(args.inputs.read_bytes())
        result, _ = build_stage_a(
            args.run_dir, manifest.load(args.drive_root), registered, drive_root=args.drive_root
        )
    else:
        result = approval_template(args.drive_root, args.doc, args.cfg)
    _write(args.drive_root, args.output, prereg_bind._canon(result))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
