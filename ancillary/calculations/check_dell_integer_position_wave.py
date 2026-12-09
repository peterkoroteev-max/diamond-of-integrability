"""Compare the unrestricted DELL chamber recurrence with the integer-coupling theta law.

Exact truncated arithmetic over F_1000000007, with the Jacobi series in omega.
The recurrence uses two independent spectral evaluations and imposes only
the position-constant normalization. No translation of the wave is imposed.
"""
from functools import lru_cache
from argparse import ArgumentParser


def test(r, dmax, order, q=2, a=53, prime=1000000007):
    z = (0,) * (order + 1)
    one = (1,) + z[1:]

    def sub(f, g):
        return tuple((v - w) % prime for v, w in zip(f, g))

    def mul(f, g):
        return tuple(sum(f[i] * g[n - i] for i in range(n + 1)) % prime
                     for n in range(order + 1))

    def div(f, g):
        inv = pow(g[0], -1, prime)
        h = []
        for n in range(order + 1):
            h.append((f[n] - sum(h[i] * g[n-i] for i in range(n))) * inv % prime)
        return tuple(h)

    @lru_cache(None)
    def theta(u):
        f = list(z)
        for n in range(-order - 2, order + 3):
            d = n * (n - 1) // 2
            if d <= order:
                f[d] = (f[d] + (-1 if n % 2 else 1) * pow(u, n, prime)) % prime
        return tuple(f)

    @lru_cache(None)
    def kernel(s, v):
        return mul(theta(s * pow(q, v, prime) % prime),
                   theta(s * a * pow(q, -v, prime) % prime))

    # b,c are the two cyclic degrees. E is the scalar J(1)/J(Q);
    # the selected vacuum root gives E(0)=0.
    f, E = {(0, 0): one}, {0: z}

    def output(b, c, s, skip_diagonal=False):
        val = z
        for j in range(-dmax, dmax + 1):
            u, v = b-j*(j+1)//2, c-j*(j-1)//2
            if (u, v) not in f or (skip_diagonal and j == 0):
                continue
            term = mul(kernel(s, b-c-(r+1)*j), f[u, v])
            val = sub(val, term if j % 2 else sub(z, term))
        return val

    for d in range(1, dmax + 1):
        for c in range(d+1):
            b = d-c
            val = output(b, c, 1, True)
            for h in range(1, min(b, c)+1):
                if h in E:
                    val = sub(val, mul(E[h], output(b-h, c-h, q)))
            if b == c:
                E[c] = div(val, kernel(q, 0))
                f[b, c] = z
            else:
                f[b, c] = div(sub(z, val), kernel(1, b-c))
            res = output(b, c, 1)
            for h in range(1, min(b, c)+1):
                res = sub(res, mul(E[h], output(b-h, c-h, q)))
            assert res == z, ('pencil', r, b, c)

    # [p^k]f_{m+r} = [p^{k-m}](f_r f_m), including both tails.
    checked = 0
    for (b, k), lhs in f.items():
        m = b-k-r
        rhs = z
        indices = [(h, k-m-h) for h in range(k-m+1) if k-h >= 0]
        if any((h+r, h) not in f or (m+j, j) not in f for h, j in indices):
            continue
        for h, j in indices:
            rhs = sub(rhs, sub(z, mul(f[h+r, h], f[m+j, j])))
        assert lhs == rhs, ('translation', r, m, k)
        checked += 1

    # Independently enumerate the one-row product at the support boundary.
    edge = [one]
    for i in range(1, r+1):
        qinv = pow(q, -i, prime)
        beta = pow(q, r+1, prime)
        Hprod = div(mul(theta(beta*qinv % prime), theta(beta*a*qinv % prime)),
                    mul(theta(qinv), theta(a*qinv % prime)))
        edge.append(mul(edge[-1], tuple(w * pow(beta, -1, prime) % prime for w in Hprod)))
    edges = 0
    for (b, k), lhs in f.items():
        l, i = divmod(b-k, r)
        winding = l*i+r*l*(l-1)//2
        if k < winding:
            assert lhs == z
        if k == winding:
            want = edge[i]
            for _ in range(abs(l)):
                want = mul(want, edge[r]) if l > 0 else div(want, edge[r])
            assert want == lhs, ('extremal weight', r, b, k)
            edges += 1
    print(f'r={r}, total cyclic degree <= {dmax}, omega degree <= {order}: '
          f'{checked} translated coefficients and {edges} extremal coefficients verified')


if __name__ == '__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('--degree', type=int, default=18)
    cli.add_argument('--omega', type=int, default=4)
    args = cli.parse_args()
    if args.degree < 1 or args.omega < 0:
        cli.error('a positive cyclic degree and a nonnegative omega degree are required')
    for r in (1, 2, 3, 4):
        test(r, args.degree, args.omega)
