"""Rebuild the neural ensemble, rank and export from intermediate model outputs."""

import json

import numpy as np

from .data import DATA, ROOT, Course, as_matrix, load_logits, write_submission
from .ranking import MODES, Model
from .validation import SEEDS, evaluate, validate


def expected_hashes():
    report = json.loads((ROOT / "reproduction.json").read_text(encoding="utf8"))
    return {key: entry["sha256"] for key, entry in report["predictions"].items()}


def ensemble(champ3, extra5, student):
    """Row-wise standardization is repeated at each level of the original ensemble."""

    def z(a):
        a = np.asarray(a, dtype=np.float64)
        return (a - a.mean(1, keepdims=True)) / (a.std(1, keepdims=True) + 1e-12)

    c = z(champ3)
    champ8 = (3 * c + 5 * z(extra5)) / 8
    pseudo_blend = (c + z(student)) / 2
    return (z(pseudo_blend) + z(champ8)) / 2


def build(course, source):
    first, inverse, counts = course.combinations()
    banks = [
        load_logits(source / f"{name}.npz", course.test, len(course.herbs))[first]
        for name in ("champ3", "extra5", "student")
    ]
    test = course.bag(course.test)
    model = Model(test[first], ensemble(*banks), course.bag(course.train), test)
    return model, inverse, counts


def save_report(output, name, report):
    output.mkdir(parents=True, exist_ok=True)
    (output / name).write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf8"
    )


def predict(course, model, inverse, x, y, output, check):
    predictions = model.predict(np.arange(len(model.q)), x, y)
    report = {}
    expected = expected_hashes()
    for name, top in predictions.items():
        diff = (np.sort(top, axis=1) != np.sort(predictions["literal"], axis=1)).any(1)
        changed = diff[inverse]
        path = output / name / "submission.csv"
        digest = write_submission(path, course.test, top[inverse], len(course.herbs))
        report[name] = {
            "sha256": digest,
            "matches_reference": digest == expected[name],
            "changed": int(changed.sum()),
            "single": int((changed & (model.size[inverse, 0] == 1)).sum()),
            "combos": int(diff.sum()),
        }
        print(f"{name}: {digest}  match={digest == expected[name]}  {path}")
    save_report(output, "predictions.json", report)
    if check and not all(row["matches_reference"] for row in report.values()):
        raise SystemExit(
            "Reference mismatch. See predictions.json and check the data and environment."
        )


def validate_all(course, model, counts, x, y, groups, source, output):
    results = {}
    fit, val = course.holdout()
    scores = load_logits(source / "holdout.npz", val, len(course.herbs))
    held = Model(course.bag(val), scores, course.bag(fit), course.bag(course.test))
    truth = as_matrix(course.labels, val, len(course.herbs))
    pred = held.predict(np.arange(len(val)), x, y)
    results["official"] = evaluate(truth, pred, np.arange(len(val)))
    for label, mask in [
        ("single", held.size[:, 0] == 1),
        ("multiple", held.size[:, 0] > 1),
    ]:
        results["official_" + label] = evaluate(truth, pred, mask)
    for seed in SEEDS:
        results[str(seed)] = validate(model, x, y, groups, counts, seed)
        print(f"External CV {seed} done", flush=True)
    summary = {}
    for name in MODES:
        avg = {
            key: float(np.mean([results[str(seed)][key][name] for seed in SEEDS]))
            for key in ("all", "exact", "partial", "multiple", "single", "rare")
        }
        avg["positive_folds"] = sum(
            fold[name] > 0 for seed in SEEDS for fold in results[str(seed)]["folds"]
        )
        avg["course_holdout"] = results["official"][name]
        summary[name] = avg
    results["summary"] = summary
    print(json.dumps(summary, indent=2))
    save_report(output, "validation.json", results)


def run(command, source, check=False):
    course = Course()
    folder = DATA / "reference" if source == "reference" else ROOT / "runs" / source
    output = ROOT / "outputs" / source
    with np.load(DATA / "leaflets.npz", allow_pickle=False) as f:
        x, y, groups = f["x"].astype("f"), f["y"].astype("f"), f["groups"]
    if (
        x.shape != (3503, len(course.symptoms))
        or y.shape != (len(x), len(course.herbs))
        or not x.any(1).all()
    ):
        raise ValueError("Invalid leaflets.npz. Rebuild with prepare.")
    model, inverse, counts = build(course, folder)
    if command == "predict":
        predict(course, model, inverse, x, y, output, check)
    else:
        validate_all(course, model, counts, x, y, groups, folder, output)
