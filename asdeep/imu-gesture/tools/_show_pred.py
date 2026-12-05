import json

rows = json.load(open("grouped_predictions.json", encoding="utf-8"))
rows.sort(key=lambda r: r["trial_id"])
for r in rows:
    print(f"{r['trial_id'][-10:]:>10}  MovementId={r['movement_id']}  ->  {r['label']:<6}  {r['confidence']:.3f}")
