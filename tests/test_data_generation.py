"""Tests for the data generation pipeline (1_create_splits, 2_triplet_gen, 3_build_training_data).

All tests use small synthetic fixtures — no GPU, vLLM, or network access required.
"""

import importlib.util
import sys
from collections import Counter
from pathlib import Path

import pytest
import datasets

# ---------------------------------------------------------------------------
# Import helpers for modules with numeric-prefixed filenames.
# The data-gen scripts do `from utils.utils import ...` which resolves from src/.
# ---------------------------------------------------------------------------

SRC_DIR = Path(__file__).resolve().parents[1] / "src"
DATA_GEN_DIR = SRC_DIR / "data_preparation" / "data_generation"

if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))


def _import_module(name, file_path):
    """Import a module from a file path that isn't a valid Python identifier."""
    spec = importlib.util.spec_from_file_location(name, file_path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


create_splits = _import_module("create_splits", DATA_GEN_DIR / "1_create_splits.py")
triplet_gen = _import_module("triplet_gen", DATA_GEN_DIR / "2_triplet_gen.py")
build_training_data = _import_module("build_training_data", DATA_GEN_DIR / "3_build_training_data.py")
reddit_preprocess = _import_module(
    "reddit_preprocess", DATA_GEN_DIR / "reddit" / "2_reddit_preprocess.py"
)


# ---------------------------------------------------------------------------
# 1_create_splits: parse_level, check_no_exact_overlap
# ---------------------------------------------------------------------------


class TestParseLevel:

    @pytest.mark.parametrize("input_str,expected", [
        ("Level 1", 1),
        ("Level 3", 3),
        ("LEVEL 5", 5),
        ("level 2", 2),
        ("Level 6", 6),
        ("  Level 4  ", 4),
    ])
    def test_valid_levels(self, input_str, expected):
        assert create_splits.parse_level(input_str) == expected

    @pytest.mark.parametrize("input_str", [
        "No level here",
        "",
        "Level",
        "abc",
    ])
    def test_invalid_levels_raise(self, input_str):
        with pytest.raises(ValueError, match="Cannot parse level"):
            create_splits.parse_level(input_str)

    @pytest.mark.parametrize("input_str", [
        "Level 0",
        "Level 7",
        "Level 12",
    ])
    def test_out_of_range_levels_raise(self, input_str):
        with pytest.raises(ValueError, match="out of range"):
            create_splits.parse_level(input_str)

    def test_unrelated_digits_ignored(self):
        # Anchored regex must not pick up non-level digits (e.g. patient age).
        assert create_splits.parse_level("Patient age 42, Level 3") == 3


class TestCheckNoExactOverlap:

    def test_disjoint_splits_pass(self):
        create_splits.check_no_exact_overlap(["a", "b"], ["c", "d"], ["e", "f"])

    def test_train_dev_overlap_raises(self):
        with pytest.raises(AssertionError, match="train/dev overlap"):
            create_splits.check_no_exact_overlap(["a", "b"], ["b", "c"], ["d"])

    def test_train_test_overlap_raises(self):
        with pytest.raises(AssertionError, match="train/test overlap"):
            create_splits.check_no_exact_overlap(["a", "b"], ["c"], ["b", "d"])

    def test_dev_test_overlap_raises(self):
        with pytest.raises(AssertionError, match="dev/test overlap"):
            create_splits.check_no_exact_overlap(["a"], ["b", "c"], ["c", "d"])

    def test_empty_splits_pass(self):
        create_splits.check_no_exact_overlap([], [], [])


class TestCheckNoPatientOverlap:

    def test_disjoint_splits_pass(self):
        create_splits.check_no_patient_overlap(["p1", "p2"], ["p3", "p4"], ["p5", "p6"])

    def test_train_dev_overlap_raises(self):
        with pytest.raises(AssertionError, match="train/dev patient overlap"):
            create_splits.check_no_patient_overlap(["p1", "p2"], ["p2", "p3"], ["p4"])

    def test_train_test_overlap_raises(self):
        with pytest.raises(AssertionError, match="train/test patient overlap"):
            create_splits.check_no_patient_overlap(["p1", "p2"], ["p3"], ["p2", "p4"])

    def test_dev_test_overlap_raises(self):
        with pytest.raises(AssertionError, match="dev/test patient overlap"):
            create_splits.check_no_patient_overlap(["p1"], ["p2", "p3"], ["p3", "p4"])

    def test_repeated_pid_within_split_ok(self):
        # A patient_id appearing multiple times *within* one split is expected
        # (multiple messages per patient) and should not trip the overlap check.
        create_splits.check_no_patient_overlap(["p1", "p1", "p2"], ["p3"], ["p4"])


def _make_patient_dataset(n_patients=30, msgs_per_patient=10, n_levels=6, seed=0):
    """Build a splits-shaped dataset with a patient_id column and multiple messages per patient.

    Each patient is assigned a base level deterministically (round-robin over 1..n_levels);
    messages within a patient mostly share that base level but a small minority drift, so
    the per-patient majority level is well defined and stratification has a meaningful
    signal to align on.
    """
    import random
    rng = random.Random(seed)
    rows = []
    for p in range(n_patients):
        base_level = (p % n_levels) + 1
        for m in range(msgs_per_patient):
            # ~80% of a patient's messages stay at base_level; the rest jitter by ±1
            # (clamped to 1..n_levels) so majority-level is unambiguous but levels per
            # patient aren't perfectly homogeneous.
            if rng.random() < 0.2:
                drift = rng.choice([-1, 1])
                lvl = max(1, min(n_levels, base_level + drift))
            else:
                lvl = base_level
            rows.append({
                "patient_id": f"P{p:03d}",
                "patient_message": f"P{p:03d}_msg{m}",
                "ehr": f"EHR_P{p:03d}",
                "triage_level_int": lvl,
            })
    return datasets.Dataset.from_list(rows)


class TestSplitByPatient:

    def test_patients_disjoint_across_splits(self):
        ds = _make_patient_dataset(n_patients=30, msgs_per_patient=10)
        train, dev, test = create_splits.split_by_patient(
            ds, patient_id_col="patient_id", level_col="triage_level_int",
            test_size=0.4, seed=42,
        )
        train_pids, dev_pids, test_pids = set(train["patient_id"]), set(dev["patient_id"]), set(test["patient_id"])
        assert not (train_pids & dev_pids)
        assert not (train_pids & test_pids)
        assert not (dev_pids & test_pids)
        # Union covers every patient — nothing dropped.
        assert train_pids | dev_pids | test_pids == set(ds["patient_id"])

    def test_all_rows_for_patient_stay_together(self):
        """Every message of a given patient must land in the same split as the others."""
        ds = _make_patient_dataset(n_patients=30, msgs_per_patient=10)
        train, dev, test = create_splits.split_by_patient(
            ds, patient_id_col="patient_id", level_col="triage_level_int",
            test_size=0.4, seed=42,
        )
        msgs_per_patient = Counter(ds["patient_id"])
        for split in (train, dev, test):
            split_counts = Counter(split["patient_id"])
            for pid, count in split_counts.items():
                assert count == msgs_per_patient[pid], (
                    f"patient {pid} has {count} rows in split but {msgs_per_patient[pid]} total — got fragmented"
                )

    def test_no_message_loss(self):
        ds = _make_patient_dataset(n_patients=30, msgs_per_patient=10)
        train, dev, test = create_splits.split_by_patient(
            ds, patient_id_col="patient_id", level_col="triage_level_int",
            test_size=0.4, seed=42,
        )
        assert len(train) + len(dev) + len(test) == len(ds)

    def test_sample_counts_reflect_test_size(self):
        """train ~60%, dev ~20%, test ~20% of patients (test_size=0.4 split 50/50 into dev/test)."""
        ds = _make_patient_dataset(n_patients=50, msgs_per_patient=10)
        train, dev, test = create_splits.split_by_patient(
            ds, patient_id_col="patient_id", level_col="triage_level_int",
            test_size=0.4, seed=42,
        )
        n_train = len(set(train["patient_id"]))
        n_dev = len(set(dev["patient_id"]))
        n_test = len(set(test["patient_id"]))
        # Allow ±2 patients of slack for stratification rounding.
        assert abs(n_train - 30) <= 2
        assert abs(n_dev - 10) <= 2
        assert abs(n_test - 10) <= 2

    def test_stratification_keeps_all_levels_in_every_split(self):
        """Each split should see all six levels — the whole point of stratifying on majority level."""
        ds = _make_patient_dataset(n_patients=60, msgs_per_patient=10)
        train, dev, test = create_splits.split_by_patient(
            ds, patient_id_col="patient_id", level_col="triage_level_int",
            test_size=0.4, seed=42,
        )
        for name, split in [("train", train), ("dev", dev), ("test", test)]:
            present = set(split["triage_level_int"])
            assert present == {1, 2, 3, 4, 5, 6}, f"{name} missing levels: {set(range(1, 7)) - present}"

    def test_deterministic_with_seed(self):
        ds = _make_patient_dataset(n_patients=30, msgs_per_patient=10)
        a_train, a_dev, a_test = create_splits.split_by_patient(
            ds, patient_id_col="patient_id", level_col="triage_level_int", test_size=0.4, seed=7,
        )
        b_train, b_dev, b_test = create_splits.split_by_patient(
            ds, patient_id_col="patient_id", level_col="triage_level_int", test_size=0.4, seed=7,
        )
        assert list(a_train["patient_id"]) == list(b_train["patient_id"])
        assert list(a_dev["patient_id"]) == list(b_dev["patient_id"])
        assert list(a_test["patient_id"]) == list(b_test["patient_id"])

    def test_different_seeds_produce_different_splits(self):
        ds = _make_patient_dataset(n_patients=30, msgs_per_patient=10)
        a_train, _, _ = create_splits.split_by_patient(
            ds, patient_id_col="patient_id", level_col="triage_level_int", test_size=0.4, seed=1,
        )
        b_train, _, _ = create_splits.split_by_patient(
            ds, patient_id_col="patient_id", level_col="triage_level_int", test_size=0.4, seed=999,
        )
        assert set(a_train["patient_id"]) != set(b_train["patient_id"])

    def test_preserves_all_columns(self):
        """Splitting must not drop the patient_id column or any other passthrough field."""
        ds = _make_patient_dataset(n_patients=30, msgs_per_patient=5)
        train, dev, test = create_splits.split_by_patient(
            ds, patient_id_col="patient_id", level_col="triage_level_int", test_size=0.4, seed=42,
        )
        for split in (train, dev, test):
            assert set(split.column_names) == set(ds.column_names)


def _make_raw_patient_preprocess_dataset(n_patients=30, msgs_per_patient=10, n_levels=6):
    """Like _make_raw_preprocess_dataset but groups messages by patient_id and uses
    distinct symptom phrases per row so the SBERT dedup pass doesn't collapse them.

    Carries `triage_level` strings (Level N) — `1_create_splits.parse_level` converts
    these to ints in the split flow.
    """
    symptoms = [
        "crushing chest pain radiating to left arm with diaphoresis",
        "sudden visual loss in right eye with floaters",
        "intractable vomiting with coffee-ground emesis",
        "severe headache described as worst in my life",
        "new-onset right-sided weakness and slurred speech",
        "swollen tender calf after a long flight home",
        "cough productive of rust-colored sputum with fevers",
        "jaundice with pale stools and dark urine",
        "palpitations and presyncope on exertion",
        "burning dysuria with flank pain and rigors",
        "bilateral ankle swelling with orthopnea overnight",
        "rash on both palms with sore throat",
        "seizure witnessed by spouse lasting two minutes",
        "numbness and tingling in both feet progressing upward",
        "right lower quadrant pain migrating from the umbilicus",
        "breast lump discovered during self exam this morning",
        "vaginal bleeding six months after menopause began",
        "sudden hearing loss in left ear with vertigo",
        "painful red eye with photophobia and blurred vision",
        "back pain with saddle anesthesia and urinary retention",
        "unintentional weight loss of twenty pounds over two months",
        "recurrent epistaxis unresponsive to pressure",
        "hemoptysis with night sweats and low-grade fevers",
        "acute scrotal pain waking patient from sleep",
        "bilateral hand tremor worse with intentional movement",
        "progressive dyspnea climbing a single flight of stairs",
        "painful swallowing with inability to tolerate solids",
        "right upper quadrant pain after fatty meals",
        "confusion and agitation in an elderly diabetic",
        "hematuria bright red without associated pain",
    ]
    rows = []
    counter = 0
    for p in range(n_patients):
        base_level = (p % n_levels) + 1
        for m in range(msgs_per_patient):
            rows.append({
                "patient_id": f"P{p:03d}",
                "patient_message": f"{symptoms[counter % len(symptoms)]} — patient {p} message {m}",
                "ehr": f"EHR_P{p:03d}",
                "triage_level": f"Level {base_level}",
            })
            counter += 1
    return datasets.Dataset.from_list(rows)


class TestCreateSplitsPatientIdCli:

    def test_main_with_patient_id_col_keeps_patients_disjoint(self, tmp_path, monkeypatch):
        """End-to-end: invoke main() with --patient_id_col, verify saved splits are patient-disjoint."""
        source = tmp_path / "source"
        _make_raw_patient_preprocess_dataset(n_patients=30, msgs_per_patient=10).save_to_disk(str(source))
        splits_out = tmp_path / "splits"

        # Bypass SBERT — this test verifies the patient-grouped split wiring, not dedup.
        monkeypatch.setattr(create_splits, "deduplicate_by_sbert", lambda texts, **kw: list(range(len(texts))))
        monkeypatch.setattr(create_splits, "check_max_cross_split_similarity", lambda *a, **kw: None)

        argv = [
            "1_create_splits",
            "--source_dataset", str(source),
            "--output_path", str(splits_out),
            "--multiclass_output", str(tmp_path / "mc"),
            "--patient_id_col", "patient_id",
            "--test_size", "0.4",
        ]
        monkeypatch.setattr(sys, "argv", argv)
        create_splits.main()

        loaded = datasets.load_from_disk(str(splits_out))
        train_pids = set(loaded["train"]["patient_id"])
        dev_pids = set(loaded["dev"]["patient_id"])
        test_pids = set(loaded["test"]["patient_id"])
        assert not (train_pids & dev_pids)
        assert not (train_pids & test_pids)
        assert not (dev_pids & test_pids)
        # Every original patient is somewhere.
        assert train_pids | dev_pids | test_pids == {f"P{i:03d}" for i in range(30)}

    def test_main_raises_when_patient_id_col_missing(self, tmp_path, monkeypatch):
        source = tmp_path / "source"
        _make_raw_patient_preprocess_dataset(n_patients=10, msgs_per_patient=5).save_to_disk(str(source))
        splits_out = tmp_path / "splits"

        monkeypatch.setattr(create_splits, "deduplicate_by_sbert", lambda texts, **kw: list(range(len(texts))))
        monkeypatch.setattr(create_splits, "check_max_cross_split_similarity", lambda *a, **kw: None)

        argv = [
            "1_create_splits",
            "--source_dataset", str(source),
            "--output_path", str(splits_out),
            "--multiclass_output", str(tmp_path / "mc"),
            "--patient_id_col", "no_such_column",
            "--test_size", "0.4",
        ]
        monkeypatch.setattr(sys, "argv", argv)
        with pytest.raises(ValueError, match="--patient_id_col 'no_such_column' not in dataset columns"):
            create_splits.main()

    def test_main_without_patient_id_col_uses_message_level_split(self, tmp_path, monkeypatch):
        """Sanity: omitting --patient_id_col preserves the original message-level behaviour
        — patients can (and likely will) appear in multiple splits."""
        source = tmp_path / "source"
        _make_raw_patient_preprocess_dataset(n_patients=30, msgs_per_patient=10).save_to_disk(str(source))
        splits_out = tmp_path / "splits"

        monkeypatch.setattr(create_splits, "deduplicate_by_sbert", lambda texts, **kw: list(range(len(texts))))
        monkeypatch.setattr(create_splits, "check_max_cross_split_similarity", lambda *a, **kw: None)

        argv = [
            "1_create_splits",
            "--source_dataset", str(source),
            "--output_path", str(splits_out),
            "--multiclass_output", str(tmp_path / "mc"),
            "--test_size", "0.4",
        ]
        monkeypatch.setattr(sys, "argv", argv)
        create_splits.main()

        loaded = datasets.load_from_disk(str(splits_out))
        # patient_id passes through (HF train_test_split preserves columns), but the
        # split is message-level so we expect at least one patient to bleed across splits.
        train_pids = set(loaded["train"]["patient_id"])
        dev_pids = set(loaded["dev"]["patient_id"])
        test_pids = set(loaded["test"]["patient_id"])
        assert (train_pids & dev_pids) or (train_pids & test_pids) or (dev_pids & test_pids), (
            "message-level split should leak some patient across splits with 30 patients × 10 msgs"
        )


# ---------------------------------------------------------------------------
# 2_triplet_gen: generate_triplet_indices, parse_ranking
# ---------------------------------------------------------------------------


class TestGenerateTripletIndices:

    def _make_levels(self, counts_per_level):
        """Build a flat levels list, e.g. {1: 3, 2: 4, 3: 5} -> [1,1,1,2,2,2,2,3,3,3,3,3]."""
        levels = []
        for lvl, count in sorted(counts_per_level.items()):
            levels.extend([lvl] * count)
        return levels

    def test_basic_output_count(self):
        levels = self._make_levels({1: 10, 2: 10, 3: 10})
        triplets = triplet_gen.generate_triplet_indices(levels, max_triplets=5, max_usage=3)
        assert len(triplets) == 5

    def test_respects_max_triplets(self):
        levels = self._make_levels({1: 50, 2: 50, 3: 50})
        triplets = triplet_gen.generate_triplet_indices(levels, max_triplets=10, max_usage=10)
        assert len(triplets) == 10

    def test_all_three_levels_differ(self):
        levels = self._make_levels({1: 20, 2: 20, 3: 20, 4: 20})
        triplets = triplet_gen.generate_triplet_indices(levels, max_triplets=50, max_usage=10)
        for a, b, c in triplets:
            assert len({levels[a], levels[b], levels[c]}) == 3

    def test_no_duplicate_triplets(self):
        levels = self._make_levels({1: 20, 2: 20, 3: 20})
        triplets = triplet_gen.generate_triplet_indices(levels, max_triplets=50, max_usage=10)
        seen = set()
        for t in triplets:
            key = frozenset(t)
            assert key not in seen, f"Duplicate triplet: {t}"
            seen.add(key)

    def test_max_usage_respected(self):
        levels = self._make_levels({1: 10, 2: 10, 3: 10})
        max_usage = 2
        triplets = triplet_gen.generate_triplet_indices(levels, max_triplets=100, max_usage=max_usage)
        usage = Counter()
        for a, b, c in triplets:
            usage[a] += 1
            usage[b] += 1
            usage[c] += 1
        for idx, count in usage.items():
            assert count <= max_usage, f"Index {idx} used {count} times (max_usage={max_usage})"

    def test_fewer_than_three_levels_returns_empty(self):
        levels = [1, 1, 1, 2, 2, 2]  # only 2 distinct levels
        triplets = triplet_gen.generate_triplet_indices(levels, max_triplets=10, max_usage=5)
        assert len(triplets) == 0

    def test_single_doc_per_level(self):
        levels = [1, 2, 3]
        triplets = triplet_gen.generate_triplet_indices(levels, max_triplets=10, max_usage=5)
        assert len(triplets) == 1

    def test_stops_early_when_exhausted(self):
        levels = self._make_levels({1: 2, 2: 2, 3: 2})
        triplets = triplet_gen.generate_triplet_indices(levels, max_triplets=1000, max_usage=1)
        assert len(triplets) < 1000

    def test_deterministic_with_seed(self):
        levels = self._make_levels({1: 10, 2: 10, 3: 10})
        t1 = triplet_gen.generate_triplet_indices(levels, max_triplets=20, max_usage=5, seed=99)
        t2 = triplet_gen.generate_triplet_indices(levels, max_triplets=20, max_usage=5, seed=99)
        assert t1 == t2


class TestParseRanking:

    def test_valid_json_code_fence(self):
        text = '```json\n{"rank1": 2, "rank2": 1, "rank3": 3}\n```'
        assert triplet_gen.parse_ranking(text) == [2, 1, 3]

    def test_valid_raw_json(self):
        text = '{"rank1": 1, "rank2": 2, "rank3": 3}'
        assert triplet_gen.parse_ranking(text) == [1, 2, 3]

    def test_code_fence_no_lang(self):
        text = '```\n{"rank1": 3, "rank2": 2, "rank3": 1}\n```'
        assert triplet_gen.parse_ranking(text) == [3, 2, 1]

    def test_surrounding_text(self):
        text = 'Here is my ranking:\n```json\n{"rank1": 1, "rank2": 3, "rank3": 2}\n```\nDone.'
        assert triplet_gen.parse_ranking(text) == [1, 3, 2]

    def test_invalid_permutation_returns_none(self):
        text = '{"rank1": 1, "rank2": 1, "rank3": 3}'
        assert triplet_gen.parse_ranking(text) is None

    def test_missing_key_returns_none(self):
        text = '{"rank1": 1, "rank2": 2}'
        assert triplet_gen.parse_ranking(text) is None

    def test_garbage_returns_none(self):
        assert triplet_gen.parse_ranking("not json at all") is None

    def test_empty_string_returns_none(self):
        assert triplet_gen.parse_ranking("") is None

    def test_out_of_range_values_returns_none(self):
        text = '{"rank1": 0, "rank2": 1, "rank3": 2}'
        assert triplet_gen.parse_ranking(text) is None


# ---------------------------------------------------------------------------
# 3_build_training_data: _difficulty, build_test_pairs, build_samples
# ---------------------------------------------------------------------------


class TestDifficulty:

    @pytest.mark.parametrize("level_a,level_b,expected", [
        (1, 5, "easy"),     # diff=4
        (1, 6, "easy"),     # diff=5
        (1, 3, "medium"),   # diff=2
        (2, 4, "medium"),   # diff=2
        (1, 4, "medium"),   # diff=3
        (1, 2, "hard"),     # diff=1
    ])
    def test_difficulty_buckets(self, level_a, level_b, expected):
        assert build_training_data.difficulty(level_a, level_b) == expected

    def test_equal_levels_raise(self):
        with pytest.raises(ValueError, match="equal triage levels"):
            build_training_data.difficulty(3, 3)

    def test_symmetric(self):
        assert build_training_data.difficulty(1, 5) == build_training_data.difficulty(5, 1)


# -- Shared fixture for build_test_pairs and build_samples -----------------

def _make_triplet_dataset(n=3):
    """Create a minimal triplet dataset with n rows."""
    rows = []
    for i in range(n):
        rows.append({
            "anchor": f"anchor_{i}",
            "more_urgent": f"more_{i}",
            "less_urgent": f"less_{i}",
            "anchor_response": f"anchor_resp_{i}",
            "more_urgent_response": f"more_resp_{i}",
            "less_urgent_response": f"less_resp_{i}",
            "anchor_level": 3,
            "more_urgent_level": 1,
            "less_urgent_level": 5,
            "anchor_id": f"a_{i}",
            "more_urgent_id": f"m_{i}",
            "less_urgent_id": f"l_{i}",
            "ranking_matches_levels": True,
        })
    return datasets.Dataset.from_list(rows)


class TestBuildTestPairs:

    def test_count(self):
        """Each triplet produces 3 pairs."""
        ds = _make_triplet_dataset(4)
        result = build_training_data.build_test_pairs(ds)
        assert len(result) == 12

    def test_chosen_more_urgent_than_rejected(self):
        """chosen_level should always be <= rejected_level (lower = more urgent)."""
        ds = _make_triplet_dataset(5)
        result = build_training_data.build_test_pairs(ds)
        for row in result:
            assert row["chosen_level"] <= row["rejected_level"]

    def test_difficulty_values(self):
        ds = _make_triplet_dataset(1)
        result = build_training_data.build_test_pairs(ds)
        difficulties = {row["difficulty"] for row in result}
        # levels 1,3,5: diffs are 2 (medium), 2 (medium), 4 (easy)
        assert difficulties == {"medium", "easy"}

    def test_ids_carried_through(self):
        ds = _make_triplet_dataset(1)
        result = build_training_data.build_test_pairs(ds)
        all_chosen_ids = {row["chosen_id"] for row in result}
        all_rejected_ids = {row["rejected_id"] for row in result}
        assert "m_0" in all_chosen_ids
        assert "a_0" in all_chosen_ids | all_rejected_ids
        assert "l_0" in all_rejected_ids

    def test_empty_input(self):
        ds = _make_triplet_dataset(0)
        with pytest.raises(ValueError, match="build_test_pairs: no rows"):
            build_training_data.build_test_pairs(ds)


class TestBuildSamples:

    def test_counts(self):
        """Each triplet produces 2 RM samples and 6 SFT samples."""
        ds = _make_triplet_dataset(3)
        reward_ds, sft_ds = build_training_data.build_samples(ds)
        assert len(reward_ds) == 6   # 3 * 2
        assert len(sft_ds) == 18     # 3 * 6

    def test_reward_structure(self):
        """Each reward sample has chosen and rejected keys, both are message lists."""
        ds = _make_triplet_dataset(2)
        reward_ds, _ = build_training_data.build_samples(ds)
        for row in reward_ds:
            assert "chosen" in row
            assert "rejected" in row
            assert isinstance(row["chosen"], list)
            assert isinstance(row["rejected"], list)
            assert len(row["chosen"]) == 3
            assert len(row["rejected"]) == 3
            assert row["chosen"][0]["role"] == "system"
            assert row["chosen"][1]["role"] == "user"
            assert row["chosen"][2]["role"] == "assistant"

    def test_sft_structure(self):
        """Each SFT sample has prompt and completion keys."""
        ds = _make_triplet_dataset(2)
        _, sft_ds = build_training_data.build_samples(ds)
        for row in sft_ds:
            assert "prompt" in row
            assert "completion" in row
            assert isinstance(row["prompt"], list)
            assert isinstance(row["completion"], list)
            assert len(row["prompt"]) == 2
            assert len(row["completion"]) == 1
            assert row["completion"][0]["role"] == "assistant"

    def test_sft_labels_are_yes_or_no(self):
        ds = _make_triplet_dataset(5)
        _, sft_ds = build_training_data.build_samples(ds)
        labels = {row["completion"][0]["content"] for row in sft_ds}
        assert labels == {"YES", "NO"}

    def test_sft_balanced_labels(self):
        """Each triplet produces 3 YES and 3 NO, so labels should be balanced."""
        ds = _make_triplet_dataset(10)
        _, sft_ds = build_training_data.build_samples(ds)
        counts = Counter(row["completion"][0]["content"] for row in sft_ds)
        assert counts["YES"] == counts["NO"]

    def test_reward_chosen_differs_from_rejected(self):
        ds = _make_triplet_dataset(3)
        reward_ds, _ = build_training_data.build_samples(ds)
        for row in reward_ds:
            chosen_text = row["chosen"][2]["content"]
            rejected_text = row["rejected"][2]["content"]
            assert chosen_text != rejected_text

    def test_empty_input(self):
        ds = _make_triplet_dataset(0)
        with pytest.raises(ValueError, match="build_samples reward: no rows"):
            build_training_data.build_samples(ds)


# ---------------------------------------------------------------------------
# Shared helpers: filter_by_predictions
# ---------------------------------------------------------------------------


class TestFilterByPredictions:

    def test_basic_filter(self):
        ds = datasets.Dataset.from_dict({"text": ["a", "b", "c", "d"]})
        preds = ["YES", "NO", "YES", "NO"]
        filtered_ds, filtered_preds = reddit_preprocess.filter_by_predictions(
            ds, preds, lambda p: p == "YES"
        )
        assert len(filtered_ds) == 2
        assert filtered_preds == ["YES", "YES"]
        assert list(filtered_ds["text"]) == ["a", "c"]

    def test_none_match(self):
        ds = datasets.Dataset.from_dict({"text": ["a", "b"]})
        preds = ["NO", "NO"]
        filtered_ds, filtered_preds = reddit_preprocess.filter_by_predictions(
            ds, preds, lambda p: p == "YES"
        )
        assert len(filtered_ds) == 0
        assert filtered_preds == []

    def test_all_match(self):
        ds = datasets.Dataset.from_dict({"text": ["a", "b", "c"]})
        preds = ["YES", "YES", "YES"]
        filtered_ds, filtered_preds = reddit_preprocess.filter_by_predictions(
            ds, preds, lambda p: p == "YES"
        )
        assert len(filtered_ds) == 3
        assert filtered_preds == ["YES", "YES", "YES"]

    def test_preserves_all_columns(self):
        ds = datasets.Dataset.from_dict({
            "text": ["a", "b", "c"],
            "score": [1, 2, 3],
            "label": ["x", "y", "z"],
        })
        preds = ["YES", "NO", "YES"]
        filtered_ds, _ = reddit_preprocess.filter_by_predictions(
            ds, preds, lambda p: p == "YES"
        )
        assert set(filtered_ds.column_names) == {"text", "score", "label"}
        assert list(filtered_ds["score"]) == [1, 3]


# ---------------------------------------------------------------------------
# VALID_TRIAGE_LEVELS constant
# ---------------------------------------------------------------------------


class TestValidTriageLevelsConstant:

    def test_contains_levels_1_through_6(self):
        expected = {f"LEVEL {i}" for i in range(1, 7)}
        assert reddit_preprocess.VALID_TRIAGE_LEVELS == expected


# ---------------------------------------------------------------------------
# Prediction normalization: .strip().upper() + filter_by_predictions
# ---------------------------------------------------------------------------


def _normalize_and_filter(ds, raw_preds, keep_fn):
    """Reproduce the normalization pattern used in the preprocess scripts."""
    preds = [p.strip().upper() for p in raw_preds]
    return reddit_preprocess.filter_by_predictions(ds, preds, keep_fn)


class TestPredictionNormalization:
    """Tests the .strip().upper() + exact-match filter pattern."""

    def _ds(self, n):
        return datasets.Dataset.from_dict({"text": [f"row_{i}" for i in range(n)]})

    # -- YES filter (age / acute stages) --

    def test_yes_lowercase_passes(self):
        ds, preds = _normalize_and_filter(self._ds(2), ["yes", "no"], lambda p: p == "YES")
        assert len(ds) == 1

    def test_yes_mixed_case_passes(self):
        ds, preds = _normalize_and_filter(self._ds(3), ["Yes", "yEs", "YES"], lambda p: p == "YES")
        assert len(ds) == 3

    def test_yes_whitespace_padded_passes(self):
        ds, preds = _normalize_and_filter(self._ds(2), [" yes ", " YES\n"], lambda p: p == "YES")
        assert len(ds) == 2

    def test_yes_garbage_rejected(self):
        ds, preds = _normalize_and_filter(
            self._ds(3), ["YES!", "definitely yes", "yes sir"], lambda p: p == "YES"
        )
        assert len(ds) == 0

    # -- POSSIBLE filter --

    def test_possible_lowercase_passes(self):
        ds, preds = _normalize_and_filter(
            self._ds(2), ["possible", "impossible"], lambda p: p == "POSSIBLE"
        )
        assert len(ds) == 1

    def test_possible_mixed_case_passes(self):
        ds, preds = _normalize_and_filter(
            self._ds(2), ["Possible", "pOsSiBlE"], lambda p: p == "POSSIBLE"
        )
        assert len(ds) == 2

    def test_possible_garbage_rejected(self):
        ds, preds = _normalize_and_filter(
            self._ds(2), ["not possible", "POSSIBLE!"], lambda p: p == "POSSIBLE"
        )
        assert len(ds) == 0

    # -- LEVEL filter (triage labeling stage) --

    def test_level_lowercase_passes(self):
        valid = reddit_preprocess.VALID_TRIAGE_LEVELS
        ds, preds = _normalize_and_filter(self._ds(2), ["level 1", "level 3"], lambda p: p in valid)
        assert len(ds) == 2

    def test_level_mixed_case_passes(self):
        valid = reddit_preprocess.VALID_TRIAGE_LEVELS
        ds, preds = _normalize_and_filter(
            self._ds(3), ["Level 2", "LEVEL 4", "level 6"], lambda p: p in valid
        )
        assert len(ds) == 3

    def test_level_whitespace_padded_passes(self):
        valid = reddit_preprocess.VALID_TRIAGE_LEVELS
        ds, preds = _normalize_and_filter(
            self._ds(2), [" LEVEL 1 ", "\tLevel 5\n"], lambda p: p in valid
        )
        assert len(ds) == 2

    def test_level_garbage_with_valid_substring_rejected(self):
        valid = reddit_preprocess.VALID_TRIAGE_LEVELS
        garbage = [
            "BLABLABLA LEVEL 2 LKSJLK",
            "some LEVEL 3 junk",
            "I think LEVEL 1 is right",
            "LEVEL2",
        ]
        ds, preds = _normalize_and_filter(self._ds(len(garbage)), garbage, lambda p: p in valid)
        assert len(ds) == 0

    def test_level_partial_or_invalid_rejected(self):
        valid = reddit_preprocess.VALID_TRIAGE_LEVELS
        bad = ["LEVEL", "LEVEL 7", "LEVEL 0", "LEVEL X", "2", ""]
        ds, preds = _normalize_and_filter(self._ds(len(bad)), bad, lambda p: p in valid)
        assert len(ds) == 0

    def test_all_six_levels_pass(self):
        valid = reddit_preprocess.VALID_TRIAGE_LEVELS
        raw = [f"level {i}" for i in range(1, 7)]
        ds, preds = _normalize_and_filter(self._ds(6), raw, lambda p: p in valid)
        assert len(ds) == 6
        assert set(preds) == valid


# ---------------------------------------------------------------------------
# standardize_columns
# ---------------------------------------------------------------------------


class TestStandardizeColumns:

    def test_renames_columns(self):
        ds = datasets.Dataset.from_dict({"text": ["a"], "comment": ["b"], "extra": ["c"]})
        result = reddit_preprocess.standardize_columns(
            ds, {"text": "patient_message", "comment": "provider_response"}
        )
        assert "patient_message" in result.column_names
        assert "provider_response" in result.column_names
        assert "text" not in result.column_names
        assert "extra" in result.column_names

    def test_noop_when_same_name(self):
        ds = datasets.Dataset.from_dict({"patient_message": ["a"]})
        result = reddit_preprocess.standardize_columns(
            ds, {"patient_message": "patient_message"}
        )
        assert list(result["patient_message"]) == ["a"]


# ---------------------------------------------------------------------------
# EHR+message formatting
# ---------------------------------------------------------------------------


class TestFormatEhrMessage:

    def test_basic_format(self):
        result = create_splits._format_ehr_message("diabetes, hypertension", "I have chest pain")
        assert result == "# Patient Context: diabetes, hypertension # Message: I have chest pain"

    def test_empty_ehr(self):
        result = create_splits._format_ehr_message("", "I have chest pain")
        assert result == "# Patient Context:  # Message: I have chest pain"

    def test_format_matches_shared_util(self):
        """1_create_splits's private helper must stay in sync with the shared data_gen_utils one."""
        from data_preparation.data_generation.data_gen_utils import format_ehr_message
        ehr, msg = "med list", "patient text"
        assert create_splits._format_ehr_message(ehr, msg) == format_ehr_message(ehr, msg)


# ---------------------------------------------------------------------------
# 1_create_splits: build_multiclass_sft (message-only vs EHR)
# ---------------------------------------------------------------------------


def _make_split_dataset(n=3):
    """Create a minimal split dataset with message, EHR, and triage level columns."""
    return datasets.Dataset.from_dict({
        "patient_message": [f"msg_{i}" for i in range(n)],
        "ehr": [f"ehr_{i}" for i in range(n)],
        "triage_level_int": [1, 3, 5][:n],
    })


class TestBuildMulticlassSft:

    def test_message_only(self):
        ds = _make_split_dataset(3)
        result = create_splits.build_multiclass_sft(ds, "patient_message")
        assert len(result) == 3
        for row in result:
            user_content = row["prompt"][1]["content"]
            assert "# Patient Context:" not in user_content

    def test_with_ehr(self):
        ds = _make_split_dataset(3)
        result = create_splits.build_multiclass_sft(ds, "patient_message", ehr_col="ehr")
        assert len(result) == 3
        for i, row in enumerate(result):
            user_content = row["prompt"][1]["content"]
            assert f"# Patient Context: ehr_{i}" in user_content
            assert f"# Message: msg_{i}" in user_content

    def test_completion_has_level(self):
        ds = _make_split_dataset(3)
        result = create_splits.build_multiclass_sft(ds, "patient_message")
        levels = [row["completion"][0]["content"] for row in result]
        assert levels == ["Level 1", "Level 3", "Level 5"]

    def test_chatml_structure(self):
        ds = _make_split_dataset(1)
        result = create_splits.build_multiclass_sft(ds, "patient_message")
        row = result[0]
        assert len(row["prompt"]) == 2
        assert row["prompt"][0]["role"] == "system"
        assert row["prompt"][1]["role"] == "user"
        assert len(row["completion"]) == 1
        assert row["completion"][0]["role"] == "assistant"


# ---------------------------------------------------------------------------
# 2_triplet_gen: build_triplet_dataframe with ehr_col
# ---------------------------------------------------------------------------


def _make_source_dataset(n=6):
    """Create a minimal source dataset for triplet generation."""
    return datasets.Dataset.from_dict({
        "id": [f"doc_{i}" for i in range(n)],
        "patient_message": [f"msg_{i}" for i in range(n)],
        "provider_response": [f"resp_{i}" for i in range(n)],
        "ehr": [f"ehr_{i}" for i in range(n)],
        "triage_level_int": [1, 2, 3, 4, 5, 6][:n],
    })


class TestBuildTripletDataframeEhr:

    def test_without_ehr_col(self):
        ds = _make_source_dataset(3)
        triplets = [(0, 1, 2)]
        rankings = [[1, 2, 3]]
        df = triplet_gen.build_triplet_dataframe(ds, triplets, rankings, "triage_level_int", "id", "patient_message", "provider_response")
        assert "anchor_ehr" not in df.columns

    def test_with_ehr_col(self):
        ds = _make_source_dataset(3)
        triplets = [(0, 1, 2)]
        rankings = [[1, 2, 3]]
        df = triplet_gen.build_triplet_dataframe(ds, triplets, rankings, "triage_level_int", "id", "patient_message", "provider_response", ehr_col="ehr")
        assert "anchor_ehr" in df.columns
        assert "more_urgent_ehr" in df.columns
        assert "less_urgent_ehr" in df.columns

    def test_ehr_values_match_ranking(self):
        """EHR values should follow the LLM ranking, not the original triplet order."""
        ds = _make_source_dataset(3)
        triplets = [(0, 1, 2)]
        # ranking [3, 1, 2] means: doc 2 is most urgent, doc 0 is mid, doc 1 is least
        rankings = [[3, 1, 2]]
        df = triplet_gen.build_triplet_dataframe(ds, triplets, rankings, "triage_level_int", "id", "patient_message", "provider_response", ehr_col="ehr")
        assert df.iloc[0]["more_urgent_ehr"] == "ehr_2"
        assert df.iloc[0]["anchor_ehr"] == "ehr_0"
        assert df.iloc[0]["less_urgent_ehr"] == "ehr_1"

    def test_none_ranking_skipped(self):
        ds = _make_source_dataset(3)
        triplets = [(0, 1, 2)]
        rankings = [None]
        df = triplet_gen.build_triplet_dataframe(ds, triplets, rankings, "triage_level_int", "id", "patient_message", "provider_response", ehr_col="ehr")
        assert len(df) == 0

    def test_ranking_count_must_match_triplets(self):
        ds = _make_source_dataset(3)
        triplets = [(0, 1, 2)]
        rankings = []
        with pytest.raises(ValueError, match="one ranking per triplet"):
            triplet_gen.build_triplet_dataframe(
                ds, triplets, rankings, "triage_level_int", "id", "patient_message", "provider_response",
            )


# ---------------------------------------------------------------------------
# 3_build_training_data: build_samples and build_test_pairs with use_ehr=True
# ---------------------------------------------------------------------------


def _make_triplet_dataset_with_ehr(n=3):
    """Create a minimal triplet dataset with EHR columns."""
    rows = []
    for i in range(n):
        rows.append({
            "anchor": f"anchor_{i}",
            "more_urgent": f"more_{i}",
            "less_urgent": f"less_{i}",
            "anchor_ehr": f"anchor_ehr_{i}",
            "more_urgent_ehr": f"more_ehr_{i}",
            "less_urgent_ehr": f"less_ehr_{i}",
            "anchor_response": f"anchor_resp_{i}",
            "more_urgent_response": f"more_resp_{i}",
            "less_urgent_response": f"less_resp_{i}",
            "anchor_level": 3,
            "more_urgent_level": 1,
            "less_urgent_level": 5,
            "anchor_id": f"a_{i}",
            "more_urgent_id": f"m_{i}",
            "less_urgent_id": f"l_{i}",
            "ranking_matches_levels": True,
        })
    return datasets.Dataset.from_list(rows)


class TestBuildSamplesEhr:

    def test_ehr_text_in_reward_samples(self):
        ds = _make_triplet_dataset_with_ehr(2)
        reward_ds, _ = build_training_data.build_samples(ds, use_ehr=True)
        for row in reward_ds:
            user_content = row["chosen"][1]["content"]
            assert "# Patient Context:" in user_content
            assert "# Message:" in user_content

    def test_ehr_text_in_sft_samples(self):
        ds = _make_triplet_dataset_with_ehr(2)
        _, sft_ds = build_training_data.build_samples(ds, use_ehr=True)
        for row in sft_ds:
            user_content = row["prompt"][1]["content"]
            assert "# Patient Context:" in user_content
            assert "# Message:" in user_content

    def test_message_only_has_no_ehr(self):
        ds = _make_triplet_dataset_with_ehr(2)
        reward_ds, sft_ds = build_training_data.build_samples(ds, use_ehr=False)
        for row in reward_ds:
            user_content = row["chosen"][1]["content"]
            assert "# Patient Context:" not in user_content
        for row in sft_ds:
            user_content = row["prompt"][1]["content"]
            assert "# Patient Context:" not in user_content

    def test_counts_unchanged_with_ehr(self):
        """EHR flag shouldn't change sample counts — still 2 RM + 6 SFT per triplet."""
        ds = _make_triplet_dataset_with_ehr(3)
        reward_ds, sft_ds = build_training_data.build_samples(ds, use_ehr=True)
        assert len(reward_ds) == 6
        assert len(sft_ds) == 18


class TestBuildTestPairsEhr:

    def test_ehr_text_in_chosen_rejected(self):
        ds = _make_triplet_dataset_with_ehr(2)
        result = build_training_data.build_test_pairs(ds, use_ehr=True)
        for row in result:
            assert "# Patient Context:" in row["chosen"]
            assert "# Message:" in row["chosen"]
            assert "# Patient Context:" in row["rejected"]
            assert "# Message:" in row["rejected"]

    def test_message_only_has_no_ehr(self):
        ds = _make_triplet_dataset_with_ehr(2)
        result = build_training_data.build_test_pairs(ds, use_ehr=False)
        for row in result:
            assert "# Patient Context:" not in row["chosen"]
            assert "# Patient Context:" not in row["rejected"]

    def test_count_unchanged_with_ehr(self):
        ds = _make_triplet_dataset_with_ehr(4)
        result = build_training_data.build_test_pairs(ds, use_ehr=True)
        assert len(result) == 12

    def test_levels_and_ids_preserved_with_ehr(self):
        """EHR flag changes text but shouldn't affect metadata columns."""
        ds = _make_triplet_dataset_with_ehr(1)
        result_ehr = build_training_data.build_test_pairs(ds, use_ehr=True)
        result_msg = build_training_data.build_test_pairs(ds, use_ehr=False)
        for ehr_row, msg_row in zip(result_ehr, result_msg):
            assert ehr_row["chosen_level"] == msg_row["chosen_level"]
            assert ehr_row["rejected_level"] == msg_row["rejected_level"]
            assert ehr_row["chosen_id"] == msg_row["chosen_id"]
            assert ehr_row["difficulty"] == msg_row["difficulty"]


# ---------------------------------------------------------------------------
# data_gen_utils: build_test_inbox (rerank test-inbox construction)
# ---------------------------------------------------------------------------


def _make_inbox_pool(per_level=7, levels=range(1, 7)):
    """Build a splits-shaped dataset with `per_level` rows for each of the given levels.

    Mirrors the columns emitted by 1_create_splits (patient_message, ehr,
    triage_level_int, post_id), so build_test_inbox can pull from it as if from
    a real test split.
    """
    rows = []
    counter = 0
    for lvl in levels:
        for _ in range(per_level):
            rows.append({
                "patient_message": f"msg_{counter}_L{lvl}",
                "ehr": f"ehr_{counter}_L{lvl}",
                "triage_level_int": lvl,
                "post_id": f"id_{counter}",
            })
            counter += 1
    return datasets.Dataset.from_list(rows)


class TestBuildTestInbox:

    def _util(self):
        from data_preparation.data_generation.data_gen_utils import build_test_inbox
        return build_test_inbox

    def test_size_and_per_level_distribution(self):
        """30 rows total, exactly 5 per level across 1-6."""
        build_test_inbox = self._util()
        inbox = build_test_inbox(_make_inbox_pool(per_level=7), message_col="patient_message")
        assert len(inbox) == 30
        assert Counter(inbox["level"]) == {1: 5, 2: 5, 3: 5, 4: 5, 5: 5, 6: 5}

    def test_label_follows_level_to_relevance(self):
        """Each row's label must match LEVEL_TO_RELEVANCE for its level."""
        from data_preparation.data_generation.data_gen_utils import LEVEL_TO_RELEVANCE
        build_test_inbox = self._util()
        inbox = build_test_inbox(_make_inbox_pool(per_level=6), message_col="patient_message")
        for row in inbox:
            assert row["label"] == LEVEL_TO_RELEVANCE[row["level"]]

    def test_message_only_text(self):
        """Without ehr_col, `text` is the raw message — no Patient Context prefix."""
        build_test_inbox = self._util()
        inbox = build_test_inbox(_make_inbox_pool(per_level=5), message_col="patient_message")
        for row in inbox:
            assert row["text"].startswith("msg_")
            assert "# Patient Context:" not in row["text"]

    def test_ehr_variant_text(self):
        """With ehr_col, `text` uses the shared format_ehr_message template."""
        build_test_inbox = self._util()
        inbox = build_test_inbox(
            _make_inbox_pool(per_level=5),
            message_col="patient_message",
            ehr_col="ehr",
        )
        for row in inbox:
            assert row["text"].startswith("# Patient Context: ehr_")
            assert "# Message: msg_" in row["text"]

    def test_raises_when_level_underfilled(self):
        """Loud failure when any level has fewer than per_level candidates."""
        build_test_inbox = self._util()
        pool = _make_inbox_pool(per_level=5, levels=[1, 2, 3, 4, 5])  # no level 6
        with pytest.raises(ValueError, match="Level 6"):
            build_test_inbox(pool, message_col="patient_message")

    def test_deterministic_seed(self):
        """Same seed + same pool -> identical inbox rows in identical order."""
        build_test_inbox = self._util()
        pool = _make_inbox_pool(per_level=10)
        a = build_test_inbox(pool, message_col="patient_message", seed=123)
        b = build_test_inbox(pool, message_col="patient_message", seed=123)
        assert a["text"] == b["text"]
        assert a["level"] == b["level"]

    def test_different_seeds_sample_differently(self):
        """With a pool bigger than per_level, different seeds should pick different rows."""
        build_test_inbox = self._util()
        pool = _make_inbox_pool(per_level=20)
        a = build_test_inbox(pool, message_col="patient_message", seed=1)
        b = build_test_inbox(pool, message_col="patient_message", seed=999)
        assert a["text"] != b["text"]

    def test_id_col_carried_through(self):
        build_test_inbox = self._util()
        inbox = build_test_inbox(
            _make_inbox_pool(per_level=5),
            message_col="patient_message",
            id_col="post_id",
        )
        assert all(row["id"].startswith("id_") for row in inbox)

    def test_id_empty_without_id_col(self):
        build_test_inbox = self._util()
        inbox = build_test_inbox(_make_inbox_pool(per_level=5), message_col="patient_message")
        assert all(row["id"] == "" for row in inbox)


# ---------------------------------------------------------------------------
# synth/prep_synth_data: build_test_inbox_from_ranked
# ---------------------------------------------------------------------------


def _make_ranked_inbox(n_per_level=5):
    """Mimic the 30-row ranked_a emitted by rank_inbox_by_win_rate (5 per level)."""
    rows = []
    rank = 0
    for lvl in range(1, 7):
        for _ in range(n_per_level):
            rows.append({
                "message": f"msg_{rank}",
                "ehr": f"ehr_{rank}",
                "text": f"text_{rank}",
                "win_rate": 30 - rank,
                "rank": rank,
                "level": lvl,
            })
            rank += 1
    return datasets.Dataset.from_list(rows)


class TestBuildTestInboxFromRanked:

    def _fn(self):
        from data_preparation.data_generation.data_gen_utils import build_test_inbox_from_ranked
        return build_test_inbox_from_ranked

    def test_shape_and_label(self):
        from data_preparation.data_generation.data_gen_utils import LEVEL_TO_RELEVANCE
        fn = self._fn()
        inbox = fn(_make_ranked_inbox())
        assert len(inbox) == 30
        assert Counter(inbox["level"]) == {1: 5, 2: 5, 3: 5, 4: 5, 5: 5, 6: 5}
        for row in inbox:
            assert row["label"] == LEVEL_TO_RELEVANCE[row["level"]]

    def test_text_uses_ehr_message_format(self):
        fn = self._fn()
        inbox = fn(_make_ranked_inbox())
        for row in inbox:
            assert row["text"].startswith("# Patient Context: ehr_")
            assert "# Message: msg_" in row["text"]

    def test_id_is_rank_string(self):
        fn = self._fn()
        inbox = fn(_make_ranked_inbox())
        assert [row["id"] for row in inbox] == [str(i) for i in range(30)]


# ---------------------------------------------------------------------------
# Cross-source relevance consistency: Reddit (build_test_inbox) and Synth
# (build_test_inbox_from_ranked) must agree on the level -> label mapping so
# T-NDCG numbers are comparable across PMR-Bench.
# ---------------------------------------------------------------------------


class TestInboxRelevanceConsistency:

    def test_same_mapping_across_sources(self):
        from data_preparation.data_generation.data_gen_utils import (
            build_test_inbox, build_test_inbox_from_ranked,
        )
        reddit_like = build_test_inbox(_make_inbox_pool(per_level=5), message_col="patient_message")
        ehr_like = build_test_inbox(
            _make_inbox_pool(per_level=5), message_col="patient_message", ehr_col="ehr",
        )
        synth_like = build_test_inbox_from_ranked(_make_ranked_inbox())

        def level_to_label(inbox):
            return {row["level"]: row["label"] for row in inbox}

        expected = {1: 6, 2: 5, 3: 4, 4: 3, 5: 2, 6: 1}
        assert level_to_label(reddit_like) == expected
        assert level_to_label(ehr_like) == expected
        assert level_to_label(synth_like) == expected


# ---------------------------------------------------------------------------
# Round-trip with the rerank loader: an emitted inbox must load cleanly
# through src.data_preparation.rerank.data_prep_functions.load_sorting_input_data
# without hitting the `relevancy`-column fallback. Pins the contract at the
# boundary between data generation and rerank eval.
# ---------------------------------------------------------------------------


class TestInboxRerankLoaderRoundTrip:

    def test_load_sorting_input_data_accepts_inbox(self, tmp_path):
        from data_preparation.data_generation.data_gen_utils import build_test_inbox
        from data_preparation.rerank.data_prep_functions import load_sorting_input_data

        inbox = build_test_inbox(_make_inbox_pool(per_level=5), message_col="patient_message")
        dd = datasets.DatasetDict({"test_inbox": inbox})
        out = tmp_path / "inbox"
        dd.save_to_disk(str(out))

        df = load_sorting_input_data(str(out), split="test_inbox")
        assert len(df) == 30
        assert set(["text", "label"]).issubset(df.columns)
        # The loader falls back to `relevancy` only when `label` is missing —
        # confirm our emitted inbox has `label` populated directly.
        assert df["label"].min() == 1 and df["label"].max() == 6
        assert df["label"].notna().all()


# ---------------------------------------------------------------------------
# 1_create_splits CLI smoke test: wiring from --inbox_output / --inbox_ehr_output
# through to an on-disk DatasetDict with a `test_inbox` split.
# ---------------------------------------------------------------------------


def _make_raw_preprocess_dataset(rows_per_level=60):
    """Emulate a post-LLM-preprocess dataset: patient_message, ehr, triage_level strings.

    `1_create_splits.main()` runs SBERT dedup (threshold 0.9) + stratified 80/10/10
    split before the inbox step, so the messages must be lexically and semantically
    distinct enough that dedup doesn't collapse them. We sample from wildly
    different symptom vocabularies per row to keep cosine similarity below 0.9.
    """
    symptoms = [
        "crushing chest pain radiating to left arm with diaphoresis",
        "sudden visual loss in right eye with floaters",
        "intractable vomiting with coffee-ground emesis",
        "severe headache described as worst in my life",
        "new-onset right-sided weakness and slurred speech",
        "swollen tender calf after a long flight home",
        "cough productive of rust-colored sputum with fevers",
        "jaundice with pale stools and dark urine",
        "palpitations and presyncope on exertion",
        "burning dysuria with flank pain and rigors",
        "bilateral ankle swelling with orthopnea overnight",
        "rash on both palms with sore throat",
        "seizure witnessed by spouse lasting two minutes",
        "numbness and tingling in both feet progressing upward",
        "right lower quadrant pain migrating from the umbilicus",
        "breast lump discovered during self exam this morning",
        "vaginal bleeding six months after menopause began",
        "sudden hearing loss in left ear with vertigo",
        "painful red eye with photophobia and blurred vision",
        "back pain with saddle anesthesia and urinary retention",
        "unintentional weight loss of twenty pounds over two months",
        "recurrent epistaxis unresponsive to pressure",
        "hemoptysis with night sweats and low-grade fevers",
        "acute scrotal pain waking patient from sleep",
        "bilateral hand tremor worse with intentional movement",
        "progressive dyspnea climbing a single flight of stairs",
        "painful swallowing with inability to tolerate solids",
        "right upper quadrant pain after fatty meals",
        "confusion and agitation in an elderly diabetic",
        "hematuria bright red without associated pain",
    ]
    rows = []
    counter = 0
    for lvl in range(1, 7):
        for i in range(rows_per_level):
            rows.append({
                "patient_message": f"{symptoms[(counter) % len(symptoms)]} — case {counter} level {lvl}",
                "ehr": f"EHR for patient {counter} level {lvl}",
                "triage_level": f"Level {lvl}",
            })
            counter += 1
    return datasets.Dataset.from_list(rows)


class TestCreateSplitsInboxCli:

    def test_main_emits_inbox_with_test_inbox_split(self, tmp_path, monkeypatch):
        source = tmp_path / "source"
        _make_raw_preprocess_dataset(rows_per_level=60).save_to_disk(str(source))
        splits_out = tmp_path / "splits"
        inbox_out = tmp_path / "inbox"

        # Bypass the SBERT dedup + similarity checks — this test verifies the
        # inbox-emission wiring, not the dedup logic (covered separately), and
        # SBERT would collapse our synthetic fixture down below the 5-per-level
        # floor build_test_inbox requires.
        monkeypatch.setattr(create_splits, "deduplicate_by_sbert", lambda texts, **kw: list(range(len(texts))))
        monkeypatch.setattr(create_splits, "check_max_cross_split_similarity", lambda *a, **kw: None)

        argv = [
            "1_create_splits",
            "--source_dataset", str(source),
            "--output_path", str(splits_out),
            "--multiclass_output", str(tmp_path / "mc"),
            "--inbox_output", str(inbox_out),
            "--inbox_seed", "42",
        ]
        monkeypatch.setattr(sys, "argv", argv)
        create_splits.main()

        loaded = datasets.load_from_disk(str(inbox_out))
        assert "test_inbox" in loaded
        assert len(loaded["test_inbox"]) == 30
        assert Counter(loaded["test_inbox"]["level"]) == {1: 5, 2: 5, 3: 5, 4: 5, 5: 5, 6: 5}
        for row in loaded["test_inbox"]:
            assert row["label"] == 7 - row["level"]
