import json
from utils.common import COMP, DATA, read, pd, np, bars, export
from utils.prompts import scores, prompt_frame


def run():
    rows = {}
    for name, filename, sources in [
        ("EvalCrafter", "evalcrafter", ["evalcrafter"]),
        ("VBench-Long", "vbench_long", ["vbench"]),
        ("VBench 2.0", "vbench2", ["vbench_complex_plot", "vbench_complex_landscape"]),
        ("VMBench", "vmbench", ["vmbench"]),
        ("AniMaker", "animaker", ["animaker"]),
        ("FilMaster", "filmaster", ["filmaster_complex"]),
    ]:
        text = (DATA / "prompt_complexity/prompts" / (filename + ".txt")).read_text().splitlines()
        if filename == "animaker":
            text = [json.loads('"' + line + '"') for line in text]
        values = [
            scores(r)
            for s in sources
            for r in read(f"prompt_complexity/{s}_scores.json")["sample_scores"]
        ]
        if len(values) != len(text):
            raise ValueError(f"Prompt count mismatch for {name}")
        rows[name] = [len(text), np.mean([len(t.split()) for t in text]), *np.mean(values, axis=0)]
    ours = prompt_frame()
    rows["LoCoT2V-Bench"] = [len(ours), ours.Length.mean(), *ours[COMP].mean()]
    frame = pd.DataFrame.from_dict(rows, orient="index", columns=["Count", "Words"] + COMP)
    export("table_01", frame[["Count", "Words", "Overall"]])
    bars("figure_06", frame[COMP].T, "Complexity (0–10)", 14)
