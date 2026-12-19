# Contributing to Nimbus

We welcome **bug reports** and **design specs** through
[GitHub Issues](https://github.com/HarvardMadSys/Nimbus/issues).

**Pull requests are by invitation only.** Nimbus maintains strict invariants
around scheduling, timing, and engine modeling, and changes go through our
internal implementation and verification workflow. Unsolicited pull requests
are closed without review. To propose a change, open a design spec issue first;
maintainers will either implement it directly or invite a scoped pull request on
that issue.

## Propose a feature or design spec

For new capabilities—such as an engine adapter, gateway hook, HTTP header
contract, or scheduling behavior—open an issue with a concise spec rather than a
code patch:

- **Problem and deployment context**: your gateway architecture, local engine,
  and what blocks you today.
- **Proposed contract**: the exact Python API signature, HTTP header or status
  code, or routing decision rule you have in mind.
- **Invariants and edge cases**: how the proposal interacts with TTFT and TPOT
  deadlines, remote cutoffs, KV-cache accounting, cancellations, or fallback
  behavior.

## Report a bug

Include your `llm-nimbus` and Python versions, integration mode (embedded
`Nimbus` / `Delivery` or `llm_nimbus.server`), a minimal reproducer, and the
expected versus actual behavior. If you run the HTTP server, include the engine
version and launch flags.

Use synthetic inputs and remove credentials, private prompts, and customer
identifiers from logs and profiles. Do not open public issues for suspected
security vulnerabilities; report them privately via
[GitHub Security Advisories](https://github.com/HarvardMadSys/Nimbus/security).

### Reproduce a routing decision

For routing issues, adapt [examples/basic.py](examples/basic.py). Replace
`WORKLOAD` with a few requests that reproduce the problem. Each row gives the
arrival time in milliseconds, request ID, prompt token count, and output token
count.

Run the example from the repository root with Python 3.11–3.14. It needs no
GPU, model weights, or provider credentials:

```bash
python -m examples.basic
```

In the issue, share the workload, policy, and relevant `Profile` settings (such
as `step`, `slo`, `provider`, and batching or context limits), and point out
the first request that took an unexpected route.

## Run the test suite

The core library test suite uses only the Python standard library:

```bash
python -m unittest discover -s llm_nimbus/tests -t .
```

To run both the library and HTTP server suites with development dependencies:

```bash
uv sync --locked
uv run --locked python -m unittest discover -s llm_nimbus/tests -t .
uv run --locked python -m unittest discover -s llm_nimbus/server/tests -t .
```
