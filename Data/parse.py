import json
from datetime import datetime
from itertools import combinations
from pathlib import Path
import ast
import numpy as np
import pandas as pd
from scipy.stats import shapiro
import editdistance
import throughput
import string

# from your_module import throughput   # throughput(list_of_trials) -> float
 
 
# ---------------------------------------------------------------- parsing
def key_span(log) -> float:
	"""Seconds from first to last keystroke (timestamps are wall-clock HH:MM:SS.ffffff)."""
	ts = [datetime.strptime(t, "%H:%M:%S.%f") for t, _ in log]
	return (ts[-1] - ts[0]).total_seconds()
 
 
def parse(data_dir: Path) -> dict:
	"""Nested dict: raw[pid][surface] = {'trials': [...], 'tlx': {...}}"""
	raw = {}
	for participant in sorted(data_dir.iterdir()):
		if not participant.is_dir():
			continue
		pid = participant.stem.split("_")[1]
		raw[pid] = {}
 
		for surface in sorted(participant.iterdir()):
			if surface.is_dir():
				trials, tlx = [], None
				for file in sorted(surface.glob("*.json")):
					d = json.loads(file.read_text())          # NOT `data`: that shadowed your dict
					if file.stem == "tlx":
						tlx = d
						continue                              # don't append tlx as a trial
					typed = "".join(c for _, c in d["keyboard_log"])
					if typed != d["final_text"]:
						print(f"final_text != keyboard  in {file}")  # There was a bug in which keystroke_log was not reset before the first phrase but final_text was
						continue
					if d["keyboard_log"] == []:
						print(f"Empty keystroke log in {file}")
						continue
					trials.append({
						"quote": d["quote"],
						"keys": [c for _, c in d["keyboard_log"]],   # keep as a list: special keys may be multi-char
						"key_span": key_span(d["keyboard_log"]),
						"final_text": typed,
						"time_taken": d["time_taken"],
					})
				raw[pid][surface.stem] = {"trials": trials, "tlx": tlx}
 
			elif surface.stem == "tlx_pairwise":
				raw[pid]["tlx_pairwise"] = json.loads(surface.read_text(encoding="utf-8-sig"))
			elif surface.stem == "surface_order":
				raw[pid]["surface_order"] = ast.literal_eval(surface.read_text(encoding="utf-8-sig").strip())
				assert sorted(raw[pid]["surface_order"]) == ["flat", "legs", "regular"], f"{participant}/{surface}"
			# else: no_quotes / no_dataset flags, transcript.txt -> ignore here
	return raw
 
 
# ---------------------------------------------------------------- metrics
TIME_FIELD = "time_taken"   # or "key_span" (first to last keystroke)
 
 
def wpm(final_text: str, seconds: float) -> float:
	return ((len(final_text) - 1) / seconds) * 60 / 5
 
 
def uer(quote: str, final_text: str) -> float:
	# simple MSD-based approximation; swap for your preferred definition
	return editdistance.eval(quote, final_text) / max(len(quote), len(final_text))


_NULL = 27  # index of the null character (omissions / insertions)
_CHAR_FREQ = np.array([
    0.06545420428810268, 0.012614349400134882, 0.022382079660795914, 0.032895839710101495,
    0.10287480840814522, 0.019870906945619955, 0.01628201251975626, 0.0498866519336527,
    0.05679944220647908, 0.0009771967640664421, 0.005621008826086285, 0.03324279082953061,
    0.020306796250368523, 0.057236004874678816, 0.061720746945911634, 0.015073764715016882,
    0.0008384527300266635, 0.049980287430261394, 0.05327793252372975, 0.07532249847431097,
    0.022804128240333354, 0.007977317166161044, 0.017073508770571122, 0.0014120607927983009,
    0.014305632773116854, 0.0005138874382474097, 0.18325568938199557,
])  # 'a'-'z' then space
_CHAR_IDX = {c: i for i, c in enumerate(string.ascii_lowercase)} | {" ": 26}
 
 
def _clean(text: str) -> str:
    """Throughput only models a-z and space: lowercase, drop everything else."""
    return "".join(c for c in text.lower() if c in _CHAR_IDX)
 
 
def _add_alignment_counts(table: np.ndarray, P: str, T: str) -> None:
    """Add, to table[i, j], the expected number of times P-char i was transcribed as T-char j
    (j = null for omissions, i = null for insertions), averaged over all optimal alignments."""
    m, n = len(P), len(T)
    D = [[0] * (n + 1) for _ in range(m + 1)]   # D[i][j] = dist(P[:i], T[:j])
    R = [[0] * (n + 1) for _ in range(m + 1)]   # R[i][j] = dist(P[i:], T[j:])
    for i in range(m + 1):
        D[i][0] = i
    for j in range(n + 1):
        D[0][j] = j
    for i in range(1, m + 1):
        for j in range(1, n + 1):
            D[i][j] = min(D[i - 1][j] + 1, D[i][j - 1] + 1, D[i - 1][j - 1] + (P[i - 1] != T[j - 1]))
    for i in range(m, -1, -1):
        for j in range(n, -1, -1):
            if i == m or j == n:
                R[i][j] = (m - i) + (n - j)
            else:
                R[i][j] = min(R[i + 1][j] + 1, R[i][j + 1] + 1, R[i + 1][j + 1] + (P[i] != T[j]))
    total = D[m][n]
 
    F = [[0] * (n + 1) for _ in range(m + 1)]   # optimal paths (0,0) -> (i,j)
    G = [[0] * (n + 1) for _ in range(m + 1)]   # optimal paths (i,j) -> (m,n)
    F[0][0] = 1
    for i in range(m + 1):
        for j in range(n + 1):
            if i and D[i - 1][j] + 1 == D[i][j]:
                F[i][j] += F[i - 1][j]
            if j and D[i][j - 1] + 1 == D[i][j]:
                F[i][j] += F[i][j - 1]
            if i and j and D[i - 1][j - 1] + (P[i - 1] != T[j - 1]) == D[i][j]:
                F[i][j] += F[i - 1][j - 1]
    G[m][n] = 1
    for i in range(m, -1, -1):
        for j in range(n, -1, -1):
            if i < m and R[i + 1][j] + 1 == R[i][j]:
                G[i][j] += G[i + 1][j]
            if j < n and R[i][j + 1] + 1 == R[i][j]:
                G[i][j] += G[i][j + 1]
            if i < m and j < n and R[i + 1][j + 1] + (P[i] != T[j]) == R[i][j]:
                G[i][j] += G[i + 1][j + 1]
    n_paths = F[m][n]
 
    for i in range(m + 1):
        for j in range(n + 1):
            if D[i][j] + R[i][j] != total:      # node not on any optimal path
                continue
            if i < m and D[i][j] + 1 + R[i + 1][j] == total:                    # omission
                table[_CHAR_IDX[P[i]], _NULL] += F[i][j] * G[i + 1][j] / n_paths
            if j < n and D[i][j] + 1 + R[i][j + 1] == total:                    # insertion
                table[_NULL, _CHAR_IDX[T[j]]] += F[i][j] * G[i][j + 1] / n_paths
            if i < m and j < n and D[i][j] + (P[i] != T[j]) + R[i + 1][j + 1] == total:  # match / substitution
                table[_CHAR_IDX[P[i]], _CHAR_IDX[T[j]]] += F[i][j] * G[i + 1][j + 1] / n_paths
 
 
def throughput(trials: list[dict], time_field: str | None = None) -> float:
    """Throughput in bits/s for a set of trials (dicts with quote, final_text and a time field).
    The error model is estimated over the whole set, so pass all of one participant's trials
    for one surface."""
    time_field = time_field or TIME_FIELD
    table = np.zeros((28, 28))
    total_time = total_char = 0.0
    for t in trials:
        P, T = _clean(t["quote"]), _clean(t["final_text"])
        _add_alignment_counts(table, P, T)
        total_char += len(T)                    # as in the original (transcribed length)
        total_time += t[time_field]
 
    # Step 1: source entropy from the English letter distribution
    source_entropy = -(_CHAR_FREQ * np.log2(_CHAR_FREQ)).sum()
 
    # Step 2: transmission probabilities
    all_count = table.sum()
    prob = table.sum(axis=1) / max(all_count, 1.0)
    table = table / max(all_count, 1.0)
 
    prob_table = table.copy()
    char_prob = prob.copy()
    char_prob[:-1] = (1 - prob[-1]) * _CHAR_FREQ / _CHAR_FREQ.sum()   # formula 5
    omit_prob = table.sum(axis=0)[-1]                                  # formulas 8-11
    insert_prob = table.sum(axis=1)[-1]
    same_prob = table.trace()
    sub_prob = max(1.0 - (omit_prob + insert_prob + same_prob), 0)
 
    prob_table[-1, :-1] = insert_prob / 27.0
    prob_table[:-1, -1] = char_prob[:-1] * (omit_prob / (1 - insert_prob))
    prob_table[:-1, :-1] = (char_prob[:-1] * (sub_prob / (1 - insert_prob)) / 26.0)[:, None]
    for i in range(27):
        prob_table[i, i] = char_prob[i] * (same_prob / (1 - insert_prob))
 
    # Step 3: conditional entropy of the source given the transcription (formulas 4, 6, 7)
    col_sum = np.maximum(prob_table.sum(axis=0), 1e-10)
    nz = prob_table > 0
    p_x_given_y = np.where(nz, prob_table / col_sum[None, :], 1.0)
    cond_entropy = -(prob_table[nz] * np.log2(p_x_given_y[nz])).sum()
 
    cps = total_char / max(total_time, 0.0001)
    return (source_entropy - cond_entropy) * cps

 
TLX_SCALES = ["Mental Demand", "Physical Demand", "Temporal Demand", "Performance", "Effort", "Frustration"]
 
def tlx_scores(tlx: dict, pairwise: dict | None):
	raw_tlx = np.mean([tlx[s] for s in TLX_SCALES])
	weighted = (sum(tlx[s] * pairwise[s] for s in TLX_SCALES) / 15) if pairwise else np.nan
	return raw_tlx, weighted
 
 
# ---------------------------------------------------------------- tidy table
def build_table(raw: dict) -> pd.DataFrame:
	"""One row per participant x surface (trials aggregated), because
	throughput() takes a list of trials and trials are nested within participants."""
	rows = []
	for pid, pdata in raw.items():
		for surface, sdata in pdata.items():
			if not isinstance(sdata, dict) or "trials" not in sdata:
				continue
			t = sdata["trials"]
			row = {
				"participant": pid,
				"surface": surface,
				"wpm": np.mean([wpm(x["final_text"], x[TIME_FIELD]) for x in t]),
				"uer": np.mean([uer(x["quote"], x["final_text"]) for x in t]),
				"throughput": throughput(t),
			}
			if sdata["tlx"]:
				row["raw_tlx"], row["tlx"] = tlx_scores(sdata["tlx"], pdata.get("tlx_pairwise"))
				row.update({f"tlx_{s}": sdata["tlx"][s] for s in TLX_SCALES})
			rows.append(row)
	return pd.DataFrame(rows)
 
 
# ---------------------------------------------------------------- stats
def describe(s: pd.Series) -> pd.Series:
	s = s.dropna()
	W, p = shapiro(s) if len(s) >= 3 else (np.nan, np.nan)
	return pd.Series({
		"n": len(s), "mean": s.mean(), "median": s.median(), "std": s.std(ddof=1),
		"min": s.min(), "max": s.max(), "shapiro_W": W, "shapiro_p": p,
	})
 
 
def surface_descriptives(df: pd.DataFrame, metrics: list[str]) -> pd.DataFrame:
	return (
		df.melt(id_vars=["participant", "surface"], value_vars=metrics, var_name="metric")
		  .groupby(["metric", "surface"])["value"].apply(describe).unstack()
	)
 
 
def delta_descriptives(df: pd.DataFrame, metrics: list[str]) -> pd.DataFrame:
	out = {}
	for m in metrics:
		wide = df.pivot(index="participant", columns="surface", values=m)  # within-subject
		for a, b in combinations(wide.columns, 2):
			out[(m, f"{b} - {a}")] = describe(wide[b] - wide[a])
	return pd.DataFrame(out).T.rename_axis(["metric", "delta"])
 
 
if __name__ == "__main__":
	root = Path(__file__).parent
	raw = parse(root / "phase2")
	(root / "amalgamated.json").write_text(json.dumps(raw, indent=2))   # Path(__file__) / x was a bug
 
	df = build_table(raw)
	df.to_csv(root / "participant_surface.csv", index=False)
 
	metrics = [c for c in df.columns if c not in ("participant", "surface")]
	surface_descriptives(df, metrics).to_csv(root / "descriptives.csv")
	delta_descriptives(df, metrics).to_csv(root / "deltas.csv")
 

# TODO: linear regressions, ANOVAs
# Stretch: Areas of greatest difficulty, map of gaussians of key locations (may be easier to do based on qualitative)