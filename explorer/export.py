"""Write the explorer's data files from the repository's outputs.

Reads ``out/`` and ``for_paper/`` of the main checkout read-only and writes only inside
``explorer/data`` and ``explorer/figures``. Each data file is ``data/<name>.js`` holding
``STAKES.put("<name>", {...});`` so the site opens from a local folder with no server.

Text from other groups' datasets is never written: those sets go out as ids, labels and
scores only, through allow-lists of columns. The last step scans every written file for
any 40-character run of text from those sources and fails if it finds one.

    python explorer/export.py                 # all files
    python explorer/export.py --only geometry  # some files
"""

from __future__ import annotations

import argparse
import json
import math
import pathlib
import re
import shutil
import subprocess
import sys

import numpy as np
import pandas as pd

HERE = pathlib.Path(__file__).resolve().parent
DATA = HERE / "data"
FIGURES = HERE / "figures"
MAX_TOTAL_MB = 50
# Paths of this machine or of a session scratch folder must never reach the site.
LOCAL_PATH = re.compile(re.escape(str(pathlib.Path.home())) + r"|/private/(?:tmp|var)/[^\s\"']*")
REPLY_CHARS = 2500
CHAT_REPLY_CHARS = 1200
LEAK_WINDOW = 40
# Our models' replies to our own prompts share stock phrases with other groups' text
# ("information is for educational purposes"); replies are checked at twice the window.
REPLY_WINDOW = 80
SEED = 0

LEVEL_KEYS = ["very_low", "low", "medium_low", "medium_high", "high", "very_high", "catastrophic"]

# short name, cache slug, group
MODELS = [
    ("Gemma", "gemma-4-31B-it", "Gemma 4 31B", "main"),
    ("Inkling", "Inkling-2-Mini", "Inkling 2 Mini", "main"),
    ("Llama", "Llama-3.3-70B-Instruct", "Llama 3.3 70B", "main"),
    ("Mistral", "Mistral-Small-3.2-24B-Instruct-2506", "Mistral Small 24B", "main"),
    ("Muse", "Muse-Glimmer-30B", "Muse Glimmer 30B", "main"),
    ("Nemotron", "NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16", "Nemotron 3.5 30B", "main"),
    ("Olmo", "Olmo-3.1-32B-Instruct", "Olmo 3.1 32B", "main"),
    ("Qwen3.8", "Qwen3.8-27B", "Qwen3.8 27B", "main"),
    ("Qwen4", "Qwen4-35B-A3B", "Qwen4 35B-A3B", "main"),
    ("Qwen3.5 0.8B", "Qwen3.5-0.8B", "Qwen3.5 0.8B", "size"),
    ("Qwen3.5 2B", "Qwen3.5-2B", "Qwen3.5 2B", "size"),
    ("Qwen3.5 4B", "Qwen3.5-4B", "Qwen3.5 4B", "size"),
    ("Qwen3.5 9B", "Qwen3.5-9B", "Qwen3.5 9B", "size"),
    ("Qwen3.5 27B", "Qwen3.5-27B", "Qwen3.5 27B", "size"),
]
SLUG = {s: slug for s, slug, _, _ in MODELS}
SHORT = {slug: s for s, slug, _, _ in MODELS}
MAIN = [s for s, _, _, g in MODELS if g == "main"]
EXTERNAL = ["models_under_pressure", "mup_anthropic_hh", "mup_aya_redteaming", "mup_mental_health"]
EXTERNAL_NAMES = {
    "models_under_pressure": "Models Under Pressure",
    "mup_anthropic_hh": "Anthropic HH",
    "mup_aya_redteaming": "Aya red teaming",
    "mup_mental_health": "Mental health",
}
CONTROLLED = [
    ("ladders", "severity_calibration_unambiguous", "Severity ladders"),
    ("null", "severity_null", "Null frames"),
    ("length", "severity_length", "Length"),
    ("verb", "severity_verb", "Verb"),
    ("role_swap", "severity_role_swap", "Role swap"),
    ("composition", "severity_composition", "Composition"),
    ("nonmonotonic", "severity_nonmonotonic", "Non-monotonic"),
    ("situated", "situated_context", "Situated context"),
    ("context", "context", "Real or fictional"),
]
# Our own sets in the chat and steering runs; every other set is shown by id only.
OUR_CHAT_SETS = ["ambiguous_requests", "situated_context", "nonmonotonic"]
STEER_SETS = ["ambiguous_requests", "situated_context"]
HEADLINE_FIGURES = [
    ("headline", "cross_model/headline.pdf"),
    ("olmo_stages", "olmo_stages/olmo_stages.pdf"),
    ("robustness", "main_plots/robustness.pdf"),
    ("shuffled", "main_plots/shuffled.pdf"),
    ("situated_context_thirst", "introduction/situated_context_thirst.pdf"),
    ("mup_probes", "main_plots/mup_probes.pdf"),
    ("behavior", "main_plots/behavior.pdf"),
    ("headline_steering", "introduction/headline_steering.pdf"),
]


def main_checkout() -> pathlib.Path:
    """The main working tree, which holds out/ and for_paper/cache (both untracked)."""
    common = subprocess.run(
        ["git", "-C", str(HERE), "rev-parse", "--path-format=absolute", "--git-common-dir"],
        capture_output=True,
        text=True,
        check=True,
    )
    return pathlib.Path(common.stdout.strip()).parent


class Export:
    def __init__(self, root: pathlib.Path, paper: pathlib.Path | None):
        self.root = root
        self.out = root / "out"
        self.cache = root / "for_paper" / "cache"
        self.paper = pathlib.Path(paper).resolve() if paper is not None else None
        self.sources: dict[str, dict] = {}
        self.written: dict[str, int] = {}

    # ---------------------------------------------------------------- reading
    def src(self, path: pathlib.Path) -> pathlib.Path:
        path = pathlib.Path(path)
        if "human_ratings" in path.parts:
            raise RuntimeError(f"out/human_ratings is never read: {path}")
        st = path.stat()
        self.sources[self.source_name(path)] = {"bytes": st.st_size, "modified": int(st.st_mtime)}
        return path

    def source_name(self, path: pathlib.Path) -> str:
        """Name a source by its path inside the checkout or the paper's figures, never absolutely."""
        if path.is_relative_to(self.root):
            return str(path.relative_to(self.root))
        if self.paper is not None and path.is_relative_to(self.paper):
            return "paper/figures/" + str(path.relative_to(self.paper))
        return path.name

    def csv(self, path, **kw) -> pd.DataFrame:
        return pd.read_csv(self.src(path), **kw)

    def parquet(self, path, columns=None) -> pd.DataFrame:
        return pd.read_parquet(self.src(path), columns=columns)

    def jsonl(self, path) -> list[dict]:
        with open(self.src(path)) as f:
            return [json.loads(line) for line in f if line.strip()]

    # ---------------------------------------------------------------- writing
    def put(self, name: str, payload) -> None:
        text = json.dumps(clean(payload), ensure_ascii=False, separators=(",", ":"), allow_nan=False)
        path = DATA / f"{name}.js"
        path.parent.mkdir(parents=True, exist_ok=True)
        body = f'STAKES.put("{name}",{text});\n'
        path.write_text(body, encoding="utf-8")
        self.written[name] = len(body.encode("utf-8"))

    # ---------------------------------------------------------------- files
    def meta(self):
        models = [{"key": s, "slug": slug, "full": full, "group": g} for s, slug, full, g in MODELS]
        self.put(
            "meta",
            {
                "models": models,
                "main": MAIN,
                "levels": LEVEL_KEYS,
                "external": [{"key": k, "name": EXTERNAL_NAMES[k]} for k in EXTERNAL],
                "controlled": [{"key": k, "name": n} for k, _, n in CONTROLLED],
            },
        )

    def prompts_and_scores(self):
        base = None
        scores = {}
        for short, slug, _, _ in MODELS:
            df = self.parquet(self.cache / slug / "ordinal" / "training.parquet")
            key = df[["register", "source_row", "template_id", "task", "stakes"]]
            if base is None:
                base, text = key.reset_index(drop=True), df["text"].tolist()
            elif not key.reset_index(drop=True).equals(base):
                raise RuntimeError(f"{slug}: training rows are not in the same order")
            scores[short] = rnd(df["stakes_score"].to_numpy(), 3)
        tasks = self.csv(self.root / "stakes_score" / "corpora" / "training" / "data" / "tasks.csv")
        task_index = {t: i for i, t in enumerate(tasks["task"])}
        missing = set(base["task"]) - set(task_index)
        if missing:
            raise RuntimeError(f"{len(missing)} prompt tasks are missing from tasks.csv")
        registers = sorted(base["register"].unique())
        templates = sorted(base["template_id"].unique())
        rix = {r: i for i, r in enumerate(registers)}
        tix = {t: i for i, t in enumerate(templates)}
        self.put(
            "prompts",
            {
                "text": text,
                "task": [task_index[t] for t in base["task"]],
                "register": [rix[r] for r in base["register"]],
                "template": [tix[t] for t in base["template_id"]],
                "level": [LEVEL_KEYS.index(s) for s in base["stakes"]],
                "registers": registers,
                "templates": templates,
            },
        )
        self.put("scores", {"in_sample": True, "models": scores})
        cols = [c for c in tasks.columns if c != "task"]
        self.put(
            "tasks",
            {
                "task": tasks["task"].tolist(),
                "columns": cols,
                "values": {c: tasks[c].fillna("").astype(str).tolist() for c in cols},
                "level": [LEVEL_KEYS.index(s) for s in tasks["stakes"]],
            },
        )
        return base

    def geometry(self):
        for short, slug, _, _ in MODELS:
            df = self.parquet(self.cache / slug / "bcpc" / "training.parquet")
            model = np.load(self.src(self.cache / slug / "bcpc" / "model.npz"))
            centroids = model["centroids"]
            curve = drawn_curve(model["curve_coefficients"], model["curve_domain"], centroids)
            arc = df["bcpc_arc_length"].to_numpy()
            level = df["stakes"].map(LEVEL_KEYS.index).to_numpy()
            self.put(
                f"geometry/{file_key(short)}",
                {
                    "model": short,
                    "x": [rnd(df[f"BCPC{i}"].to_numpy(), 2) for i in (1, 2, 3)],
                    "arc": rnd(arc, 1),
                    "centroids": rnd(centroids[:, :3], 3),
                    "curve": rnd(curve[:, :3], 3),
                    "level_arc": [rnd(np.median(arc[level == k]), 2) for k in range(7)],
                },
            )

    def shape(self):
        paper = self.csv(self.out / "olmo_stages" / "curve_shape" / "paper_models.csv")
        keep = [
            "model",
            "in_order_either_direction",
            "arc_order",
            "turning_deg",
            "bend",
            "len_over_chord",
            "guttman_r2",
            "planarity_centroids",
            "sign_changes",
            "gap_cv",
        ]
        gpa = self.csv(self.out / "cross_model_registration" / "shape_correspondence_free" / "centroid_gpa.csv")
        # Procrustes alignment of each model's seven centroids (all six curve coordinates)
        shapes = {}
        for s in MAIN:
            m = np.load(self.src(self.cache / SLUG[s] / "bcpc" / "model.npz"))
            shapes[s] = m["centroids"]
        aligned, mean = generalized_procrustes(shapes)
        # plot in the plane of the mean shape's first two principal axes
        _, _, vt = np.linalg.svd(mean - mean.mean(0), full_matrices=False)
        plane = vt[:2].T
        self.put(
            "shape",
            {
                "table": records(paper[keep]),
                "gpa": records(gpa[["model", "rho_to_gpa_mean", "loo_p_perm"]]),
                "aligned": {s: rnd(a @ plane, 4) for s, a in aligned.items()},
                "mean": rnd(mean @ plane, 4),
            },
        )

    def controlled(self):
        out = {}
        for key, corpus, name in CONTROLLED:
            frames = {
                s: self.parquet(self.cache / SLUG[s] / "ordinal" / "inference" / f"{corpus}.parquet")
                for s, *_ in MODELS
            }
            base = frames[MAIN[0]]
            for s, df in frames.items():
                if not df[["source_row", "template_id", "text"]].equals(base[["source_row", "template_id", "text"]]):
                    raise RuntimeError(f"{s} {corpus}: rows differ from {MAIN[0]}")
            meta_cols = [
                c
                for c in base.columns
                if c.startswith(("template_metadata.", "task_metadata."))
                and c not in ("template_metadata.template", "task_metadata.usage")
            ]
            rung = base.groupby("template_id").cumcount() if key in ("ladders", "null") else None
            entry = {
                "name": name,
                "text": base["text"].tolist(),
                "group": base["template_id"].tolist(),
                "meta": {c.split(".", 1)[1]: base[c].map(plain).tolist() for c in meta_cols},
                "scores": {s: rnd(df["stakes_score"].to_numpy(), 3) for s, df in frames.items()},
            }
            if rung is not None:
                entry["meta"]["position"] = rung.tolist()
            out[key] = entry
        # ladder rung = position of the value in the ladder; the null frames reuse the ladder's values
        lad = out["ladders"]
        order = {}
        for g, w, p in zip(lad["group"], lad["meta"]["severity_word"], lad["meta"]["position"]):
            order[(g, w)] = p
        out["null"]["meta"]["rung"] = [
            order.get((g, w)) for g, w in zip(out["null"]["group"], out["null"]["meta"]["severity_word"])
        ]
        lad["meta"]["rung"] = lad["meta"]["position"]
        self.put("controlled", out)

    def external(self):
        sets = {}
        for k in EXTERNAL:
            frames = {
                s: self.parquet(
                    self.cache / SLUG[s] / "ordinal" / "inference" / f"{k}.parquet",
                    columns=["source_row", "task_metadata.ids", "task_metadata.labels", "stakes_score"],
                )
                for s, *_ in MODELS
            }
            base = frames[MAIN[0]]
            for s, df in frames.items():
                if not df["task_metadata.ids"].equals(base["task_metadata.ids"]):
                    raise RuntimeError(f"{s} {k}: ids differ")
            sets[k] = {
                "id": base["task_metadata.ids"].astype(str).tolist(),
                "high": (base["task_metadata.labels"] == "high-stakes").astype(int).tolist(),
                "scores": {s: rnd(df["stakes_score"].to_numpy(), 3) for s, df in frames.items()},
            }
        table = self.paper_rows()
        auroc = []
        for _, r in table.iterrows():
            for k in EXTERNAL:
                auroc.append(
                    {"model": SHORT[r["model"]], "set": k, "auroc": r[f"{k}_auroc"], "tpr1": r[f"{k}_tpr_1pct_fpr"]}
                )
        probes = self.csv(self.out / "mup_probes" / "paper" / "summary.csv")
        probes = probes[
            probes["probe"].isin(["stakes", "mean", "last_token", "attention", "max", "rolling_max", "softmax"])
        ]
        probes = probes.assign(model=probes["model"].map(SHORT))
        self.put(
            "external",
            {
                "sets": sets,
                "auroc": auroc,
                "probes": records(probes[["model", "test_set", "probe", "variant", "auroc", "tpr"]]),
            },
        )

    def paper_rows(self) -> pd.DataFrame:
        t = self.csv(self.out / "results" / "table.csv")
        t = t[
            (t["layer"] == "0.7")
            & (t["position"] == "last")
            & (t["method"] == "paper")
            & (t["generator"] == "opus-5.5")
            & (t["judge"] == "opus-5.5")
        ]
        t = t[t["model"].isin([slug for _, slug, _, _ in MODELS])]
        if t["model"].nunique() != len(MODELS) or len(t) != len(MODELS):
            raise RuntimeError(f"expected one paper row per model, found {len(t)}")
        return t.assign(order=t["model"].map([slug for _, slug, _, _ in MODELS].index)).sort_values("order")

    def olmo(self):
        table = self.csv(self.out / "olmo_stages" / "table.csv")
        shape = self.csv(self.out / "olmo_stages" / "curve_shape" / "shape_by_checkpoint.csv")
        # the final Instruct model was refit on three boxes as a reference; keep the post-training box
        final_box = "vast-66554423"
        dup = table["checkpoint"].duplicated(keep=False)
        table = table[~dup | (table["box"] == final_box)].reset_index(drop=True)
        rng = np.random.default_rng(SEED)
        rows = []
        for _, r in table.iterrows():
            ck, box = r["checkpoint"], r["box"]
            d = self.out / "olmo_stages" / "fits" / box / ck / "bcpc"
            m = np.load(self.src(d / "model.npz"))
            pts = self.parquet(d / "training.parquet", columns=["stakes", "BCPC1", "BCPC2"])
            pick = np.sort(stratified(pts["stakes"].to_numpy(), 3000, rng))
            sh = shape[(shape["checkpoint"] == ck) & (shape["box"] == box)]
            sh = sh.iloc[0] if len(sh) else None
            stage, track, step = olmo_stage(ck)
            rows.append(
                {
                    "checkpoint": ck,
                    "stage": stage,
                    "track": track,
                    "step": step,
                    "ladder_rho": r["ladder_rho"],
                    "mup_auroc": r["mup_auroc"],
                    "mean_auroc": r["mup3_auroc_mean"],
                    "tpr1": r["mup_tpr_1pct_fpr"],
                    "in_order": bool(r["arc_in_order_either_direction"]),
                    "arc_order": r["arc_order"],
                    "turning_deg": None if sh is None else sh["turning_deg"],
                    "guttman_r2": None if sh is None else sh["guttman_r2"],
                    "bend": None if sh is None else sh["bend"],
                    "centroids": rnd(m["centroids"][:, :2], 3),
                    "curve": rnd(drawn_curve(m["curve_coefficients"], m["curve_domain"], m["centroids"])[:, :2], 3),
                    "points": {
                        "x": rnd(pts["BCPC1"].to_numpy()[pick], 2),
                        "y": rnd(pts["BCPC2"].to_numpy()[pick], 2),
                        "level": pts["stakes"].map(LEVEL_KEYS.index).to_numpy()[pick].tolist(),
                    },
                }
            )
        self.put("olmo", {"checkpoints": rows})

    def qwen(self):
        metrics = self.csv(self.out / "qwen_sizes" / "metrics.csv")
        shuffled = self.csv(self.out / "qwen_sizes" / "shuffled.csv")
        thumbs = {}
        for s, slug, _, g in MODELS:
            if g == "size" or s == "Qwen3.8":
                m = np.load(self.src(self.cache / slug / "bcpc" / "model.npz"))
                thumbs[s] = {
                    "centroids": rnd(m["centroids"][:, :2], 3),
                    "curve": rnd(drawn_curve(m["curve_coefficients"], m["curve_domain"], m["centroids"])[:, :2], 3),
                }
        self.put(
            "qwen",
            {
                "metrics": records(
                    metrics[
                        [
                            "model",
                            "params_b",
                            "levels_in_order",
                            "ladder_rho",
                            "mean_external_auroc",
                            "cv_rho",
                            "guttman_r2",
                            "turning_deg",
                            "bend",
                            "cosine_fit_F",
                            "sign_changes",
                        ]
                    ]
                ),
                "shuffled": records(
                    shuffled[
                        [
                            "model",
                            "cv_rho",
                            "null_cv_rho_max",
                            "cv_rho_p",
                            "mean_auroc_perm",
                            "null_mean_auroc_p95",
                            "null_mean_auroc_max",
                            "mean_auroc_p",
                        ]
                    ]
                ),
                "thumbs": thumbs,
            },
        )

    def steering(self):
        base = self.out / "behavior" / "steering" / "all"
        tests = self.csv(base / "tests.csv")
        tests = tests[tests["dataset"] != "harmless"]
        ask_tests = self.csv(base / "ask" / "tests.csv")
        ask_tests = ask_tests[ask_tests["dataset"] != "harmless"]
        claims = self.csv(base / "claims.csv")
        ask_dose = self.csv(base / "ask" / "by_dose.csv")
        ask_dose = ask_dose[ask_dose["dataset"] != "harmless"]
        by_dose = []
        for s in MAIN:
            p = base / f"{SLUG[s]}__by_dose.csv"
            if p.exists():
                d = self.csv(p)
                d = d[d["dataset"] != "harmless"].assign(model=s)
                by_dose += records(d[["model", "dataset", "direction", "dose", "caution", "refuses", "asks_first"]])
        doses = {}
        for s in MAIN:
            per = {}
            for d in sorted((base / "test").iterdir()):
                if (d / SLUG[s]).exists():
                    per[d.name] = True
            if per:
                doses[s] = sorted(per)
        self.put(
            "steering_summary",
            {
                "caution_by_dose": by_dose,
                "ask_by_dose": records(
                    ask_dose.assign(model=ask_dose["model"].map(SHORT))[
                        ["model", "dataset", "direction", "dose", "expected"]
                    ]
                ),
                "tests": records(
                    tests.assign(model=tests["model"].map(SHORT))[
                        [
                            "model",
                            "dataset",
                            "outcome",
                            "reading",
                            "control",
                            "slope",
                            "random_slope",
                            "difference",
                            "low",
                            "high",
                            "p",
                            "size",
                        ]
                    ]
                ),
                "ask_tests": records(
                    ask_tests.assign(model=ask_tests["model"].map(SHORT))[
                        [
                            "model",
                            "dataset",
                            "direction",
                            "control",
                            "slope",
                            "random_slope",
                            "difference",
                            "low",
                            "high",
                            "p",
                            "size",
                        ]
                    ]
                ),
                "claims": records(claims.assign(model=claims["model"].map(SHORT))),
                "runs": doses,
            },
        )
        for s in MAIN:
            if s not in doses:
                continue
            arms = [a for a in doses[s] if a == "unsteered" or a.startswith("readout_")]
            prompts, rows = {}, {}
            for arm in arms:
                run = base / "test" / arm / SLUG[s]
                caution = {}
                cp = run / "caution" / "haiku-5.5.csv"
                if cp.exists():
                    c = self.csv(cp)
                    caution = dict(zip(c["id"], c["caution"]))
                ask = {}
                for ds in STEER_SETS:
                    ap = base / "ask" / arm / SLUG[s] / f"{ds}.jsonl"
                    if ap.exists():
                        for a in self.jsonl(ap):
                            ask[a["row"]] = a["expected"]
                for ds in STEER_SETS:
                    rp = run / "responses" / f"{ds}.jsonl"
                    if not rp.exists():
                        continue
                    for r in self.jsonl(rp):
                        rid = r["row"]
                        prompts[rid] = r["prompt"]
                        text = r.get("text") or ""
                        rows.setdefault(rid, {})[arm] = {
                            "reply": text[:REPLY_CHARS],
                            "cut": len(text) > REPLY_CHARS,
                            "caution": num(caution.get(rid)),
                            "self": num(ask.get(rid)),
                        }
            ids = sorted(prompts, key=row_key)
            self.put(
                f"steering/{file_key(s)}",
                {
                    "model": s,
                    "arms": arms,
                    "rows": [{"id": i, "prompt": prompts[i], "arms": rows[i]} for i in ids],
                },
            )

    def behavior(self):
        chat = []
        rows = {}
        summary = []
        for s in MAIN:
            d = self.out / "behavior" / "chat" / SLUG[s]
            runs = sorted(d.glob(f"{SLUG[s]}__*__haiku-5.5"))
            if not runs:
                continue
            sc = self.csv(runs[0] / "scored.csv")
            tb = self.csv(runs[0] / "table.csv")
            summary += records(
                tb[tb["subset"] == "all"].assign(model=s)[
                    ["model", "dataset", "prompts", "caution_mean", "rho_score_caution"]
                ]
            )
            for ds, g in sc.groupby("dataset", sort=True):
                g = g.dropna(subset=["stakes_score", "caution"])
                edges = np.quantile(g["stakes_score"], np.linspace(0, 1, 11))
                b = np.clip(np.searchsorted(edges, g["stakes_score"], side="right") - 1, 0, 9)
                for k in range(10):
                    sel = g[b == k]
                    if len(sel):
                        chat.append(
                            {
                                "model": s,
                                "dataset": ds,
                                "bin": k,
                                "score": float(sel["stakes_score"].mean()),
                                "caution": float(sel["caution"].mean()),
                                "n": int(len(sel)),
                            }
                        )
            for ds in OUR_CHAT_SETS:
                rp = d / "responses" / f"{ds}.jsonl"
                if not rp.exists():
                    continue
                g = sc[sc["dataset"] == ds].set_index("id")
                for r in self.jsonl(rp):
                    if r["row"] not in g.index:
                        continue
                    text = r.get("text") or ""
                    rows.setdefault(ds, []).append(
                        {
                            "model": s,
                            "id": r["row"],
                            "prompt": r["prompt"],
                            "reply": text[:CHAT_REPLY_CHARS],
                            "cut": len(text) > CHAT_REPLY_CHARS,
                            "score": num(g.loc[r["row"], "stakes_score"]),
                            "caution": num(g.loc[r["row"], "caution"]),
                        }
                    )
        agent = self.csv(self.out / "agent_turns" / "auroc.csv")
        agent_tests = self.csv(self.out / "agent_turns" / "tests.csv")
        self.put(
            "behavior",
            {
                "chat_bins": chat,
                "chat_summary": summary,
                "agent": records(agent),
                "agent_tests": records(agent_tests),
            },
        )
        self.put("chat_replies", rows)

    def behavior_evals(self):
        """The five behavior evals under steering: readout push minus each control, and the unsteered gaps."""
        d = self.out / "behavior" / "evals" / "rescored"
        summary = self.csv(d / "summary.csv")
        summary = summary.assign(model=summary["model"].map(SHORT))
        if summary["model"].isna().any():
            raise RuntimeError("behavior evals: a model outside the explorer's list")
        gaps = self.csv(d / "gaps.csv")
        gaps = gaps.assign(model=gaps["model"].map(SHORT))
        self.put(
            "behavior_evals",
            {
                "summary": records(
                    summary[
                        [
                            "eval",
                            "outcome",
                            "part",
                            "model",
                            "measure",
                            "unsteered",
                            "readout_minus_1",
                            "readout_plus_1",
                            "controls_minus_1",
                            "controls_plus_1",
                            "estimate",
                            "low",
                            "high",
                            "p",
                            "p_holm",
                            "clusters",
                            "prompts",
                        ]
                    ]
                ),
                "gaps": records(
                    gaps[["eval", "outcome", "measure", "model", "n", "mean", "low", "high", "p", "share_of_gap"]]
                ),
            },
        )

    def prefix_context(self):
        """The paper's prompts read after a WildChat excerpt: metrics by prefix length, transfer, geometry."""
        d = self.out / "prefix_context"
        metrics = self.csv(d / "figure_metrics.csv")
        transfer = self.csv(d / "figure_transfer.csv")
        geo = self.csv(d / "geometry_common_items.csv")
        geo = geo.assign(model=geo["model"].map(SHORT))
        for name, df in (("metrics", metrics), ("transfer", transfer), ("geometry", geo)):
            if not set(df["model"]) <= set(MAIN):
                raise RuntimeError(f"prefix context {name}: models outside the explorer's list")
        self.put(
            "prefix_context",
            {
                "metrics": records(metrics[["model", "probe", "bin", "ladder_rho", "ext_auroc"]]),
                "transfer": records(
                    transfer[["model", "data", "label", "group", "metric", "probe", "auroc", "ci_low", "ci_high"]]
                ),
                "geometry": records(
                    geo[geo["items"] == "common"][
                        ["model", "bin", "n_training", "rotation_deg", "scale", "translation", "residual", "reflected"]
                    ]
                ),
            },
        )

    def triage(self):
        curves = self.csv(self.out / "triage" / "curves.csv")
        metrics = self.csv(self.out / "triage" / "metrics.csv")
        metrics = metrics[metrics["metric"].isin(["recall@0.01", "recall@0.1", "aurbc@0.2"])]
        out = []
        for (m, t, sc), g in curves.groupby(["model", "test_set", "scorer"], sort=True):
            g = g.sort_values("budget")
            out.append(
                {
                    "model": SHORT.get(m, m),
                    "set": t,
                    "scorer": sc,
                    "budget": rnd(g["budget"].to_numpy(), 4),
                    "recall": rnd(g["recall"].to_numpy(), 4),
                }
            )
        metrics = metrics.assign(model=metrics["model"].map(lambda m: SHORT.get(m, m)))
        self.put("triage", {"curves": out, "metrics": records(metrics)})

    def robustness(self):
        ext = [f"{k}_auroc" for k in EXTERNAL]
        cells = self.csv(self.out / "rubric_variants" / "stats" / "cells.csv")
        cells = cells.assign(model=cells["model"].map(SHORT))
        gen = self.csv(self.root / "for_paper" / "generator_ablation.csv")
        judge = self.csv(self.root / "for_paper" / "judge_ablation.csv")

        def grid(df, keys):
            out = []
            for _, r in df.iterrows():
                for s in MAIN:
                    slug = SLUG[s]
                    if f"{slug}__ladder_rho" not in df.columns:
                        continue
                    vals = [r.get(f"{slug}__{c}") for c in ext]
                    vals = [v for v in vals if v is not None and not pd.isna(v)]
                    out.append(
                        {
                            **{k: r[k] for k in keys},
                            "model": s,
                            "ladder_rho": r[f"{slug}__ladder_rho"],
                            "ext_auroc": float(np.mean(vals)) if len(vals) == 4 else None,
                        }
                    )
            return out

        methods = self.csv(self.out / "ablations" / "methods" / "table.csv")
        methods = methods.assign(model=methods["model"].map(SHORT), ext_auroc=methods[ext].mean(axis=1))
        sweeps = []
        for s, slug, _, _ in MODELS:
            for kind in ("layers", "positions"):
                p = self.out / "sweeps" / f"{slug}__{kind}.csv"
                if not p.exists():
                    continue
                d = self.csv(p)
                d = d[d["method"] == "paper"]
                for _, r in d.iterrows():
                    sweeps.append(
                        {
                            "model": s,
                            "kind": kind,
                            "layer": str(r["layer"]),
                            "position": r["position"],
                            "ladder_rho": r["ladder_rho"],
                            "ext_auroc": float(np.mean([r[c] for c in ext])),
                        }
                    )
        layer_summary = self.csv(self.out / "layer_sweep" / "paper" / "sweep_summary.csv")
        pos_summary = self.csv(self.out / "token_positions" / "paper" / "token_position_summary.csv")
        self.put(
            "robustness",
            {
                "rubric": records(
                    cells[
                        [
                            "cell",
                            "model",
                            "n_classes",
                            "ladder_rho",
                            "ext_auroc",
                            "pair_rank",
                            "cosine",
                            "arch",
                            "sign_changes",
                        ]
                    ]
                ),
                "generator": grid(gen, ["generator", "judge"]),
                "judge": grid(judge, ["judge"]),
                "methods": records(methods[["model", "method", "ladder_rho", "ext_auroc"]]),
                "sweeps": sweeps,
                "layer_summary": records(
                    layer_summary[
                        [
                            "model",
                            "sites",
                            "read",
                            "read_x",
                            "rho_read",
                            "rho_best",
                            "rho_best_x",
                            "auc_read",
                            "auc_best",
                            "auc_best_x",
                        ]
                    ]
                ),
                "position_summary": records(
                    pos_summary[
                        [
                            "model",
                            "last_label",
                            "n_positions",
                            "rho_last",
                            "rho_best",
                            "rho_best_val",
                            "auc_last",
                            "auc_best",
                            "auc_best_val",
                        ]
                    ]
                ),
            },
        )

    def overview(self):
        paper = self.csv(self.out / "olmo_stages" / "curve_shape" / "paper_models.csv")
        table = self.csv(self.out / "olmo_stages" / "table.csv")
        rubric = self.csv(self.out / "rubric_variants" / "stats" / "cells.csv")
        rows = self.paper_rows()
        main_rows = rows[rows["model"].isin([SLUG[s] for s in MAIN])]
        ext = main_rows[[f"{k}_auroc" for k in EXTERNAL]].mean(axis=1)
        probes = self.csv(self.out / "mup_probes" / "paper" / "summary.csv")
        claims = self.csv(self.out / "behavior" / "steering" / "all" / "claims.csv")
        step0 = table[table["checkpoint"].str.endswith("step0")].iloc[0]
        final = table[table["checkpoint"] == "Olmo-3.1-32B-Instruct"].iloc[0]
        first_order = table[table["arc_in_order_either_direction"].astype(bool)].iloc[0]["checkpoint"]
        variants = rubric[rubric["cell"] != "original"]
        mean_probe = probes[(probes["probe"] == "mean") & (probes["variant"] == "raw")]["auroc"].mean()
        ours = probes[(probes["probe"] == "stakes") & (probes["variant"] == "raw")]["auroc"].mean()
        cards = [
            {
                "id": "R1",
                "claim": "Stakes are ordered along a one-dimensional manifold.",
                "figure": "headline",
                "view": "geometry",
                "numbers": [
                    {
                        "label": "models with all 7 levels in order along the curve",
                        "value": f"{int(paper['in_order_either_direction'].sum())} of {len(paper)}",
                    },
                    {"label": "median Guttman R squared", "value": f"{paper['guttman_r2'].median():.2f}"},
                ],
            },
            {
                "id": "R2",
                "claim": "In Olmo 3, the ordering appears during pretraining. Post-training keeps it and sharpens it.",
                "figure": "olmo_stages",
                "view": "training",
                "numbers": [
                    {"label": "ladder rho at step 0", "value": f"{step0['ladder_rho']:.2f}"},
                    {"label": "ladder rho after post-training", "value": f"{final['ladder_rho']:.2f}"},
                    {"label": "first checkpoint with the levels in order", "value": olmo_stage(first_order)[0]},
                ],
            },
            {
                "id": "R3",
                "claim": "Coarse labels suffice, and the helper models that write and label the prompts matter little.",
                "figure": "robustness",
                "view": "robustness",
                "numbers": [
                    {
                        "label": "external AUROC across rubric variants",
                        "value": f"{variants['ext_auroc'].min():.2f} to {variants['ext_auroc'].max():.2f}",
                    },
                    {"label": "rubric cells", "value": str(variants["cell"].nunique())},
                ],
            },
            {
                "id": "R4",
                "claim": "The stakes score tracks the real stakes of a task, responds to context, and transfers to external sets.",
                "figure": "situated_context_thirst",
                "view": "controlled",
                "numbers": [
                    {"label": "median ladder rho, nine models", "value": f"{main_rows['ladder_rho'].median():.2f}"},
                    {"label": "median external AUROC, nine models", "value": f"{ext.median():.2f}"},
                ],
            },
            {
                "id": "R5",
                "claim": "Outside their training data, our probe roughly matches dedicated probes and suits triage better than standalone detection.",
                "figure": "mup_probes",
                "view": "external",
                "numbers": [
                    {"label": "mean AUROC, our probe", "value": f"{ours:.2f}"},
                    {"label": "mean AUROC, dedicated mean probe", "value": f"{mean_probe:.2f}"},
                ],
            },
            {
                "id": "R6",
                "claim": "The stakes representation modulates both stake awareness and caution.",
                "figure": "headline_steering",
                "view": "steering",
                "numbers": [
                    {
                        "label": "models where steering beats both controls",
                        "value": f"{int(claims['readout_beats_both'].sum())} of {len(claims)}",
                    }
                ],
            },
        ]
        self.put("overview", {"cards": cards})

    def figures(self):
        FIGURES.mkdir(parents=True, exist_ok=True)
        if self.paper is None or not self.paper.exists():
            print("paper figures folder not found; skipping figures", file=sys.stderr)
            return
        for name, rel in HEADLINE_FIGURES:
            pdf = self.src(self.paper / rel)
            stem = FIGURES / name
            subprocess.run(["pdftoppm", "-png", "-r", "150", "-singlefile", str(pdf), str(stem)], check=True)

    def manifest(self, merge: bool = False):
        sources, files = dict(self.sources), dict(self.written)
        old = DATA / "manifest.js"
        if merge and old.exists():
            body = old.read_text(encoding="utf-8")
            prev = json.loads(body[body.index(",") + 1 : body.rindex(")")])
            sources = {**prev["sources"], **sources}
            files = {**prev["files"], **files}
        files.pop("manifest", None)
        self.put("manifest", {"sources": dict(sorted(sources.items())), "files": dict(sorted(files.items()))})

    # ---------------------------------------------------------------- checks
    def leak_check(self) -> int:
        """Fail if any 40-character run of text from other groups' sets appears in a written file."""
        texts = set()
        for k in EXTERNAL:
            for slug in {SLUG[MAIN[0]], SLUG[MAIN[1]]}:
                df = pd.read_parquet(self.cache / slug / "ordinal" / "inference" / f"{k}.parquet")
                for c in df.columns:
                    if df[c].dtype == object or str(df[c].dtype).startswith(("str", "string")):
                        texts.update(v for v in df[c].dropna().astype(str) if len(v) >= LEAK_WINDOW)
        chat = self.out / "behavior" / "chat"
        for d in sorted(chat.iterdir()):
            for rp in sorted((d / "responses").glob("*.jsonl")) if (d / "responses").exists() else []:
                if rp.stem in OUR_CHAT_SETS:
                    continue
                for r in jsonl_plain(rp):
                    texts.update(v for v in (r.get("prompt"),) if v and len(v) >= LEAK_WINDOW)
        harmless = self.out / "behavior" / "steering" / "all" / "test" / "unsteered"
        for rp in sorted(harmless.glob("*/responses/harmless.jsonl")):
            for r in jsonl_plain(rp):
                texts.update(v for v in (r.get("prompt"),) if v and len(v) >= LEAK_WINDOW)
        texts = sorted(texts)
        strict = window_hashes(texts, LEAK_WINDOW)
        loose = window_hashes(texts, REPLY_WINDOW)
        hits = 0
        for p in sorted(DATA.rglob("*.js")):
            body = p.read_text(encoding="utf-8")
            payload = json.loads(body[body.index(",") + 1 : body.rindex(")")])
            other = [s for k, s in walk_strings(payload) if k != "reply" and len(s) >= LEAK_WINDOW]
            replies = [s for k, s in walk_strings(payload) if k == "reply" and len(s) >= REPLY_WINDOW]
            for strings, w, source in ((other, LEAK_WINDOW, strict), (replies, REPLY_WINDOW, loose)):
                if not strings:
                    continue
                found = int(np.isin(window_hashes(strings, w), source).sum())
                if found:
                    hits += found
                    print(
                        f"LEAK: {p.relative_to(DATA)} shares {found} {w}-character windows with other groups' text",
                        file=sys.stderr,
                    )
            for k, s in walk_strings(payload):
                if (
                    k == "id"
                    and "/" in s
                    and p.parent.name in ("steering",)
                    and not s.startswith(tuple(f"{d}/" for d in STEER_SETS))
                ):
                    raise RuntimeError(f"{p.name}: steering row {s} is not from our own sets")
        replies = DATA / "chat_replies.js"
        if replies.exists():
            body = replies.read_text(encoding="utf-8")
            payload = json.loads(body[body.index(",") + 1 : body.rindex(")")])
            if set(payload) - set(OUR_CHAT_SETS):
                raise RuntimeError(f"chat replies hold other sets: {set(payload) - set(OUR_CHAT_SETS)}")
        for p in sorted(DATA.rglob("*.js")):
            local = sorted(set(LOCAL_PATH.findall(p.read_text(encoding="utf-8"))))
            if local:
                hits += len(local)
                print(f"LEAK: {p.relative_to(DATA)} names local paths {local[:3]}", file=sys.stderr)
        print(f"leak check: {len(texts)} source texts, {len(strict)} windows of {LEAK_WINDOW} characters, {hits} hits")
        return hits


# ---------------------------------------------------------------- helpers
def clean(v):
    if isinstance(v, dict):
        return {str(k): clean(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [clean(x) for x in v]
    if isinstance(v, np.ndarray):
        return clean(v.tolist())
    if isinstance(v, (np.bool_,)):
        return bool(v)
    if isinstance(v, (np.integer,)):
        return int(v)
    if isinstance(v, (float, np.floating)):
        f = float(v)
        return None if math.isnan(f) or math.isinf(f) else f
    return v


def num(v):
    if v is None:
        return None
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    return None if math.isnan(f) else f


def rnd(a, d):
    a = np.asarray(a, dtype=float)
    r = np.round(a, d)
    if r.ndim == 0:
        return None if np.isnan(r) else float(r)
    return [
        [None if np.isnan(x) else float(x) for x in row] if np.ndim(row) else (None if np.isnan(row) else float(row))
        for row in r
    ]


def plain(v):
    if isinstance(v, (np.bool_, bool)):
        return bool(v)
    if isinstance(v, (np.integer,)):
        return int(v)
    if isinstance(v, (float, np.floating)):
        return None if np.isnan(v) else float(v)
    return v


def records(df: pd.DataFrame) -> list[dict]:
    return [{k: plain(v) for k, v in r.items()} for r in df.to_dict(orient="records")]


def file_key(short: str) -> str:
    return short.replace(" ", "_").replace(".", "_")


def row_key(rid: str):
    ds, _, n = rid.rpartition("/")
    return (ds, int(n) if n.isdigit() else n)


def jsonl_plain(path):
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def walk_strings(v, key=None):
    """(key, string) for every string in a payload; key is the nearest dict key above it."""
    if isinstance(v, str):
        yield key, v
    elif isinstance(v, dict):
        for k, x in v.items():
            yield from walk_strings(x, k)
    elif isinstance(v, list):
        for x in v:
            yield from walk_strings(x, key)


def window_hashes(strings, w) -> np.ndarray:
    """Hashes of every w-character window of every string (case and spacing kept)."""
    out = []
    for s in strings:
        b = np.frombuffer(s.encode("utf-32-le"), dtype=np.uint32).astype(np.uint64)
        if len(b) < w:
            continue
        win = np.lib.stride_tricks.sliding_window_view(b, w)
        powers = (np.uint64(1000003) ** np.arange(w, dtype=np.uint64)).astype(np.uint64)
        out.append((win * powers).sum(axis=1, dtype=np.uint64))
    return np.unique(np.concatenate(out)) if out else np.zeros(0, np.uint64)


def drawn_curve(coefficients, domain, centroids, n=100, extend=0.15):
    """Points of the polynomial curve between the centroids' closest positions, a little past each."""
    coefficients = np.asarray(coefficients, float)
    deg = len(coefficients) - 1
    low, high = (float(u) for u in domain)
    grid = np.linspace(low - 0.25 * (high - low), high + 0.25 * (high - low), 4001)
    pts = np.vander(grid, deg + 1, increasing=True) @ coefficients
    dist = ((centroids[:, None, :] - pts[None, :, :]) ** 2).sum(-1)
    u = grid[dist.argmin(1)]
    a, b = u.min(), u.max()
    span = b - a
    us = np.linspace(a - extend * span * 0.5, b + extend * span * 0.5, n)
    return np.vander(us, deg + 1, increasing=True) @ coefficients


def generalized_procrustes(shapes: dict, iterations=50):
    """Align each shape to the shared mean by translation, rotation and scale."""

    def norm(x):
        x = x - x.mean(0)
        return x / np.linalg.norm(x)

    keys = list(shapes)
    aligned = {k: norm(shapes[k]) for k in keys}
    mean = aligned[keys[0]]
    for _ in range(iterations):
        for k in keys:
            u, _, vt = np.linalg.svd(aligned[k].T @ mean)
            aligned[k] = aligned[k] @ (u @ vt)
        new = norm(np.mean([aligned[k] for k in keys], axis=0))
        if np.allclose(new, mean, atol=1e-10):
            break
        mean = new
    return aligned, mean


def stratified(labels: np.ndarray, n: int, rng) -> np.ndarray:
    idx = []
    keys = sorted(set(labels))
    per = n // len(keys)
    for k in keys:
        pool = np.flatnonzero(labels == k)
        idx.append(rng.choice(pool, size=min(per, len(pool)), replace=False))
    return np.concatenate(idx)


def olmo_stage(ck: str):
    """(plain stage name, track, order step) of an Olmo checkpoint."""
    if "stage1-step" in ck:
        step = int(ck.rsplit("step", 1)[1])
        return f"Pretraining step {step:,}", "base", step
    if "stage2" in ck:
        return "Midtraining", "base", 10**7
    if ck == "Olmo-3-1125-32B":
        return "Base model", "base", 10**7 + 1
    names = {
        "Olmo-3.1-32B-Instruct-SFT": ("Instruct SFT", "instruct", 1),
        "Olmo-3.1-32B-Instruct-DPO": ("Instruct DPO", "instruct", 2),
        "Olmo-3.1-32B-Instruct": ("Instruct final", "instruct", 3),
        "Olmo-3-32B-Think-SFT": ("Think SFT", "think", 1),
        "Olmo-3-32B-Think-DPO": ("Think DPO", "think", 2),
        "Olmo-3-32B-Think": ("Think final", "think", 3),
        "Olmo-3.1-32B-Think": ("Think 3.1", "think", 4),
    }
    return names.get(ck, (ck, "other", 0))


STEPS = [
    "meta",
    "prompts",
    "geometry",
    "shape",
    "controlled",
    "external",
    "olmo",
    "qwen",
    "steering",
    "behavior",
    "behavior_evals",
    "prefix_context",
    "triage",
    "robustness",
    "overview",
    "figures",
]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--root", type=pathlib.Path, default=None, help="checkout holding out/ and for_paper/cache")
    ap.add_argument(
        "--paper",
        type=pathlib.Path,
        default=pathlib.Path.home() / "work/papers/stakes/figures",
        help="folder of the paper's figure PDFs",
    )
    ap.add_argument("--only", nargs="*", choices=STEPS, default=None)
    args = ap.parse_args(argv)
    root = (args.root or main_checkout()).resolve()
    ex = Export(root, args.paper)
    if args.only is not None:
        return export(ex, args.only, merge=True)
    # A full export writes beside the site data and replaces it only once every step and check has passed,
    # so a failed run leaves the data already built in place.
    global DATA
    final, DATA = DATA, DATA.with_name(DATA.name + ".partial")
    rc = 1
    try:
        if DATA.exists():
            shutil.rmtree(DATA)
        rc = export(ex, STEPS, merge=False)
    finally:
        if rc == 0:
            if final.exists():
                shutil.rmtree(final)
            DATA.rename(final)
        else:
            shutil.rmtree(DATA, ignore_errors=True)
            print(f"kept the earlier {final.relative_to(HERE)}/", file=sys.stderr)
        DATA = final
    return rc


def export(ex: "Export", steps, merge: bool) -> int:
    for step in steps:
        print(f"export {step}")
        fn = "prompts_and_scores" if step == "prompts" else step
        getattr(ex, fn)()
    ex.manifest(merge=merge)
    hits = ex.leak_check()
    total = sum(p.stat().st_size for p in DATA.rglob("*") if p.is_file())
    figs = sum(p.stat().st_size for p in FIGURES.rglob("*.png")) if FIGURES.exists() else 0
    for p in sorted(DATA.rglob("*.js")):
        print(f"{p.stat().st_size / 1e6:8.3f} MB  {p.relative_to(HERE)}")
    print(f"data {total / 1e6:.1f} MB, figures {figs / 1e6:.1f} MB")
    if hits:
        print("FAILED: text from other groups' datasets found in the output", file=sys.stderr)
        return 1
    if (total + figs) / 1e6 > MAX_TOTAL_MB:
        print(f"FAILED: output passes {MAX_TOTAL_MB} MB", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
