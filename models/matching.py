def utility_value(row: dict) -> float | None:
    task = row.get("utility_task")
    if task == "binary":
        return row.get("utility_auc")
    if task == "regression":
        return row.get("utility_r2")
    return None
