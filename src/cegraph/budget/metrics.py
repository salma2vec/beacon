"""Line-recovery metrics are retrieval evidence, never inferred repair success."""
from .tasks import validate_tasks
from .verify import verify_selection


def retrieval_metrics(instance, certificate, task):
    validate_tasks((task,), instance.sources)
    checked = verify_selection(instance, certificate)
    if checked["valid"] is not True:
        raise ValueError("Metrics require a verified selection")
    selected = {(s["path"], n) for s in certificate["context"]["segments"]
                for n in range(s["start"], s["end"]+1)}
    relevant = {(s.path, n) for s in task.gold for n in range(s.start, s.end+1)}
    hit = len(selected & relevant)
    return {"task_id": task.id, "group": task.group, "has_gold": bool(relevant),
            "gold_lines": len(relevant), "selected_lines": len(selected), "relevant_lines": hit,
            "gold_line_recall": hit/len(relevant) if relevant else None,
            "relevant_line_fraction": hit/len(selected) if selected else None,
            "complete_gold_recovered": relevant <= selected if relevant else None,
            "abstained": not selected, "false_retrieval_no_gold": bool(selected) and not relevant,
            "rendered_tokens": certificate["context"]["tokens"],
            "tokens_per_relevant_line": certificate["context"]["tokens"]/hit if hit else None,
            "duplicate_lines_removed": certificate["context"]["duplicate_lines_removed"]}
