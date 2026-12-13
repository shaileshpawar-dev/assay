# Platform hardening (Phase 8)

Done locally: chaos scenarios with recovery times checked
(`tests/unit/test_chaos.py`): a worker killed mid-job, a restarted database, a
killed gateway; a corrupted artifact, the gateway down during promotions and
an expired judge are covered by their own tests.

Not done: Postgres
with `FOR UPDATE SKIP LOCKED` claims, MinIO, kind and a Helm chart, an
OpenTelemetry collector, Terraform for GCP. Compose remains the quick start. State is SQLite on one disk, so
Assay runs as a single copy.
