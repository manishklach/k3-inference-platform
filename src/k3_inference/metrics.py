from prometheus_client import Counter, Gauge, Histogram

REQUESTS = Counter(
    "k3_gateway_requests_total",
    "Requests received by the gateway",
    ["tier", "status"],
)
REJECTIONS = Counter(
    "k3_gateway_rejections_total",
    "Requests rejected before reaching the upstream engine",
    ["tier", "reason"],
)
ACTIVE = Gauge(
    "k3_gateway_active_requests",
    "Active upstream requests",
    ["tier"],
)
ESTIMATED_INPUT = Histogram(
    "k3_gateway_estimated_input_tokens",
    "Tokenizer-free admission estimate",
    ["tier"],
    buckets=(512, 2048, 8192, 32768, 131072, 262144, 1000000),
)
TTFT = Histogram(
    "k3_gateway_ttft_seconds",
    "Time to first streamed response byte",
    ["tier"],
    buckets=(0.05, 0.1, 0.25, 0.5, 1, 2, 5, 10, 30, 120),
)
UPSTREAM_LATENCY = Histogram(
    "k3_gateway_upstream_seconds",
    "End-to-end upstream request duration",
    ["tier", "stream"],
    buckets=(0.1, 0.5, 1, 2, 5, 10, 30, 60, 300, 1200),
)
