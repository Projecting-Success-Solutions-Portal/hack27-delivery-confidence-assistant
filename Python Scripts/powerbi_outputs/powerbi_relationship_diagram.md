# Power BI Relationship Diagram

```mermaid
flowchart LR
    exec["executive_summary_snapshot<br/>1 row per Snapshot AP"]
    prog["programme_snapshot_features<br/>1 row per ProgrammeSnapshotKey"]
    work["workcentre_snapshot_features<br/>1 row per WorkCentreSnapshotKey"]
    task["task_snapshot_scored<br/>many rows per snapshot/programme/work centre"]
    cluster["clustering_summary<br/>disconnected reference"]
    metrics["model_metrics<br/>disconnected reference"]

    exec -- "1:* Snapshot AP<br/>active, single direction" --> task
    prog -- "1:* ProgrammeSnapshotKey<br/>active, single direction" --> task
    work -- "1:* WorkCentreSnapshotKey<br/>active, single direction" --> task
    cluster -. "tooltip/reference only" .-> prog
    cluster -. "tooltip/reference only" .-> work
    metrics -. "cards/tooltips only" .-> task
```

## Relationship Notes

- Build Power BI relationships from the one-side tables into `task_snapshot_scored`.
- Use single-direction filtering to keep report pages predictable.
- `ProgrammeSnapshotKey` is built from `Snapshot AP` and `P6 Level 2 Org`.
- `WorkCentreSnapshotKey` is built from `Snapshot AP`, `Delivering DBU`, `Delivering Cost Centre`, and `Work Centre Code`.
- Keep `clustering_summary` and `model_metrics` disconnected; they are reference/interpretation tables, not operational filters.
