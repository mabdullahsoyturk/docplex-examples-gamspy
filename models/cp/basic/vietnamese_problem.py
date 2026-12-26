"""Digit puzzle posed to Vietnamese pupils (cp/basic/vietnamese_problem.py).

a + 13 b/c + d + 12 e - f - 11 + g h/i - 10 = 66 with the digits 1..9 used once each. The quotients are
linearised with binaries for the value pairs (b, c) and the value triples (g, h, i).
"""

import gamspy as gp

LETTERS = "abcdefghi"


def solve():
    m = gp.Container()
    p = gp.Set(m, "p", records=list(LETTERS), description="positions")
    v = gp.Set(m, "v", records=range(1, 10), description="digits")
    v2 = gp.Alias(m, "v2", alias_with=v)
    v3 = gp.Alias(m, "v3", alias_with=v)

    x = gp.Variable(m, "x", type="binary", domain=[p, v], description="position p holds digit v")
    pair = gp.Variable(m, "pair", type="binary", domain=[v, v2], description="b = v and c = v2")
    triple = gp.Variable(m, "triple", type="binary", domain=[v, v2, v3], description="g = v, h = v2, i = v3")

    one_digit = gp.Equation(m, "one_digit", domain=p)
    one_digit[p] = gp.Sum(v, x[p, v]) == 1
    all_different = gp.Equation(m, "all_different", domain=v)
    all_different[v] = gp.Sum(p, x[p, v]) == 1

    link_b = gp.Equation(m, "link_b", domain=v)
    link_b[v] = gp.Sum(v2, pair[v, v2]) == x["b", v]
    link_c = gp.Equation(m, "link_c", domain=v)
    link_c[v] = gp.Sum(v2, pair[v2, v]) == x["c", v]
    link_g = gp.Equation(m, "link_g", domain=v)
    link_g[v] = gp.Sum((v2, v3), triple[v, v2, v3]) == x["g", v]
    link_h = gp.Equation(m, "link_h", domain=v)
    link_h[v] = gp.Sum((v2, v3), triple[v2, v, v3]) == x["h", v]
    link_i = gp.Equation(m, "link_i", domain=v)
    link_i[v] = gp.Sum((v2, v3), triple[v2, v3, v]) == x["i", v]

    def value(letter):
        return gp.Sum(v, v.val * x[letter, v])

    balance = gp.Equation(m, "balance")
    balance[...] = (
        value("a")
        + gp.Sum((v, v2), 13 * v.val / v2.val * pair[v, v2])
        + value("d")
        + 12 * value("e")
        - value("f")
        - 11
        + gp.Sum((v, v2, v3), v.val * v2.val / v3.val * triple[v, v2, v3])
        - 10
        == 66
    )

    model = gp.Model(m, "vietnamese", equations=m.getEquations(), problem="MIP", sense=gp.Sense.FEASIBILITY)
    model.solve(options=gp.Options(threads=1))
    assert model.status in (gp.ModelStatus.OptimalGlobal, gp.ModelStatus.Integer)
    digits = {row.p: int(row.v) for row in x.records.itertuples() if row.level > 0.5}
    a, b, c, d, e, f, g, h, i = (digits[letter] for letter in LETTERS)
    return {
        "objective": a + 13 * b / c + d + 12 * e - f - 11 + g * h / i - 10,
        "all_different": len(set(digits.values())) == 9,
        "digits": digits,
    }


if __name__ == "__main__":
    print(solve())
