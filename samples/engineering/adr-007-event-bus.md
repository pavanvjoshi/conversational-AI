# ADR-007: Kafka as the event bus

Status: Accepted. Decided by the architecture review board.

## Context

Services were calling each other synchronously for order events, which caused cascading failures during peak traffic. We needed durable, replayable events.

## Options considered

- RabbitMQ: simple to run, but weak replay and retention.
- Amazon SQS/SNS: managed, but no ordered replay across consumers.
- Apache Kafka: durable log, consumer groups, replay by offset.

## Decision

We use Apache Kafka (managed) as the company event bus. The data-platform team owns the clusters. Topic names follow `<domain>.<entity>.<event>`, for example `orders.order.created`.

## Consequences

- Teams must define schemas in the schema registry before producing.
- Retention is 7 days by default; longer retention needs data-platform approval.
