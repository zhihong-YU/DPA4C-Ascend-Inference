"""Topology and graph sizing. Pure functions shared by CPU and NPU tests."""


def matchings(k):
    # k is a power of two. XOR visits every 32-atom block in the same frame exactly once.
    assert k > 0 and k & (k - 1) == 0
    for mask in range(k):
        if mask == 0:
            yield list(range(k))
        else:
            yield [a for i in range(k) if i < (i ^ mask) for a in (i, i ^ mask)]


def orders_for(n, variant):
    if n not in (8, 16, 32, 64, 128, 256, 512, 1024) or variant not in ("auto", "stack"):
        raise ValueError((n, variant))
    groups = max(1, n // 32)
    if variant == "stack":
        if n < 128:
            raise ValueError("A sparse slab plan requires at least four blocks.")
        identity = list(range(groups))
        return [identity, identity, identity[1:] + identity[:1]]
    return list(matchings(groups))


def alert_range(start, end, n, checks):
    # Every 16 consecutive centers share an alert. Multiply before integer division.
    a = start * n * checks // 16
    b = end * n * checks // 16
    if (
        not 0 <= start < end
        or n < 1
        or checks < 1
        or start * n % 16
        or end * n % 16
        or (b - a) * 16 != (end - start) * n * checks
    ):
        raise ValueError("Mismatched alert capacity")
    return a, b
