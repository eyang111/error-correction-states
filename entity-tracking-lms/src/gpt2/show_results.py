"""Print the metrics and sample errors from an evaluated run."""
import argparse

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("output_dir")
OUT = parser.parse_args().output_dir
import json, pandas as pd
m = json.load(open(f"{OUT}/metrics.json"))
h = json.load(open(f"{OUT}/dev_history.json"))
print(f"example accuracy: {m['example_accuracy']:.4f}  (n={m['num_examples']})")
print(f"state accuracy:   {m['state_accuracy']:.4f}  (n={m['num_states']})")
print("dev EM during training:", [(r['step'], round(r['dev_exact_match'], 4)) for r in h['history']])
print(pd.DataFrame(m["accuracy_by_numops"]).T.rename_axis("numops").to_string())
print(pd.DataFrame(m["accuracy_by_eq_initial"]).T.rename_axis("state == initial description").to_string())
# Some wrong predictions
preds = pd.read_csv(f"{OUT}/test_predictions.tsv", sep="\t", index_col=0)
wrong = preds[preds.target != preds.prediction]
print(f"{len(wrong)} / {len(preds)} differ as strings (the official metric ignores item order)")
pd.set_option("display.max_colwidth", 120)
print(wrong[["target", "prediction"]].head(15).to_string())
