import numpy as np

from mxfp4_benchmark.glue import align_logits_to_dataset_labels, compute_glue_metrics


def test_mnli_semantic_logit_reorder():
    # Source order: contradiction, entailment, neutral.
    logits = np.array([[9.0, 1.0, 0.0], [0.0, 8.0, 1.0], [0.0, 1.0, 7.0]])
    aligned = align_logits_to_dataset_labels(
        logits,
        id2label={0: "contradiction", 1: "entailment", 2: "neutral"},
        dataset_label_names=["entailment", "neutral", "contradiction"],
    )
    assert np.argmax(aligned, axis=-1).tolist() == [2, 0, 1]


def test_glue_accuracy_after_reorder():
    logits = np.array([[9.0, 1.0, 0.0], [0.0, 8.0, 1.0], [0.0, 1.0, 7.0]])
    labels = np.array([2, 0, 1])
    metrics = compute_glue_metrics(
        "mnli",
        logits,
        labels,
        id2label={0: "contradiction", 1: "entailment", 2: "neutral"},
        dataset_label_names=["entailment", "neutral", "contradiction"],
    )
    assert metrics["accuracy"] == 1.0
