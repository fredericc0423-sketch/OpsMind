# Pod readiness and scheduling

Check workload events, readiness, resource requests and node conditions. A Running pod may still be unready. Confirm the affected service from observed evidence before proposing a cause.

---

# Database connections and timeouts

Inspect active and waiting connections, pool limits and slow queries. A timeout or exhausted pool is a symptom; distinguish a leak, saturation and slow downstream work before diagnosing.

---

# CPU saturation and latency

Compare recent CPU and latency against a stable historical window. Check load, throttling and error logs. A statistical outlier alone does not establish the underlying fault.
