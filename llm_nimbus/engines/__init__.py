"""Parts of engine adapters that another host can use too: for SGLang, the
profile its configuration reads back into, its contract checks, the mirror of
its cache (sglang.py, needs numpy), and the subscriber to its cache events
(sglang_events.py, needs pyzmq and msgspec too), all in the sglang extra."""
