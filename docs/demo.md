# Demo gallery

Screenshots from the deployed service (on Amazon Web Services) and the local monitoring stack, taken on 21 Nov 2026. The
live service needs an access code (ask the owner); there is no public URL in this repository.

## The demo page

![Live demo page answering with sources](images/demo_site_answer.png)

The live demo page answering a question, with the filing and page behind each figure.

![Demo page refusing a question about a made-up company](images/demo_site_refusal.png)

A question about a made-up company is refused instead of answered.

## Watching the service

![Amazon Web Services (AWS) Lambda monitoring graphs for a demo session](images/aws_lambda_monitoring.png)

Function invocations, duration and errors during a demo session.

![AWS CloudWatch alarms, all OK](images/aws_alarms.png)

The six alarms, all in the OK state, with actions enabled.

![Grafana dashboard during a 150-request load test](images/grafana_dashboard.png)

The local dashboard (Prometheus and Grafana) during a 150-request load test.

![Grafana dashboard during the forced-failure drill](images/grafana_failure_drill.png)

Forced-failure drill: the model server was stopped, every request failed (error rate 100%), and the error alarm fired.

## Example request

`$API` is the service address and `$KEY` is the access code, both set in your own shell. Without
the header the service returns HTTP 401.

```bash
curl -s "$API/chat" \
  -H "X-API-Key: $KEY" \
  -H "content-type: application/json" \
  -d '{"question": "What was Verizon'\''s total debt at the end of 2022?"}'
```

Response (the fields of `ChatResponse`; the trace id, document name, quote and seconds are
illustrative, only the figure and the page come from the demo):

```json
{
  "answer": "Verizon's total debt at the end of 2022 was $150,639 million.",
  "refused": false,
  "reason": "",
  "citations": [
    {
      "n": 1,
      "document": "VERIZON_2022_10K",
      "pages": [77],
      "quote": "... total debt ... 150,639 ..."
    }
  ],
  "seconds": 13.4,
  "trace_id": "3f9a1c2e5b7d4e60",
  "model": "claude-haiku-5-5"
}
```

- `answer`: the reply text. `refused`: true if the filings do not hold the answer or a quote
  could not be found on its page; then `reason` says why and `citations` is empty.
- `citations`: one entry per checked fact, with the document name, the page numbers and the quote
  that code found in the source.
- `seconds`: time for this request. On AWS, warm answers took 8.9-17.3 s over 12 demo questions;
  the value shown is an illustrative example inside that range.
- `trace_id`: matches the request's log line (which never contains the question text).
- `model`: the answering model.

Other statuses: 401 without or with a wrong access code, 429 over the per-key rate limit or the
gateway throttle, 503 when the daily spend cap is reached, the circuit breaker is tripped, or the
language model is unreachable.
