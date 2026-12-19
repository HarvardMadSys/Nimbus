"""The router as a process, in the distribution's server extra: an
OpenAI-compatible endpoint in front of one local engine that decides, for each
request, under TTFT and TPOT SLOs, whether the engine serves it, and when, and
declines the rest back to its caller, which owns the remote route. README.md says
how to run it, and ARCHITECTURE.md how it works."""
