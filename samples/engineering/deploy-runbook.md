---
owner: platform-team
tags: runbook
---
# Deploy runbook: payments-service

This runbook covers how to deploy, verify and roll back the payments-service.

## Prerequisites

- You are in the `deployers` group in the CI system.
- The change has an approved pull request and a green build on `main`.
- No active SEV-1 or SEV-2 incident is open for payments.

## Deploy

1. Open the pipeline for payments-service and select the release tag.
2. Start the canary stage. It sends 5% of traffic to the new version for 15 minutes.
3. Watch the canary dashboard: error rate must stay below 0.5% and p95 latency below 300 ms.
4. If the canary is healthy, promote to 100%.

## Verify

- Run the smoke test job `payments-smoke` and confirm all checks pass.
- Check that the `PAY-502` error count in the logs is not rising.

## Rollback

If error rate or latency breaches the thresholds, roll back immediately:

```bash
deployctl rollback payments-service --to previous
```

Rollback takes about 3 minutes. Post in #payments-oncall that a rollback happened and open an incident if customers were affected.
