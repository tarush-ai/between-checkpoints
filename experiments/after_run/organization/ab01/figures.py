"""Final atlas graphics. All coordinates and display rounding on the H100."""


def run_figures():
    ld = loadpart("linehistory")
    md = loadpart("movement")
    cg = loadpart("contests")
    trajectory = loadpart("development")
    background = loadpart("background")
    pr = loadpart("boundary")

    def draw(name, x, values, limit=1.0, xmax=29052, low=0.0):
        assert len(values) <= 4
        y = t.stack(values).double()
        assert y.shape[1] == len(x)
        grid = 50 + 740 * x.double() / xmax
        height = 235 - 210 * ((y - low) / (limit - low)).clamp(0, 1)
        labels = (y * 10000).round() / 10000
        code = t.stack([grid.expand_as(height), height], 2).mul(10).round().long()
        assert y.isfinite().all()
        publish(
            name,
            dict(day=x, value=y, coords=code),
            dict(
                days=x,
                points=code,
                clipped=((y > limit) | (y < low)).sum(1),
                labels=labels if len(x) < 200 else None,
            ),
        )

    draw(
        "plotLine",
        ld["day"],
        [ld["p0_line"][:, 8], ld["p0_line"][:, 0], ld["p0_line"][:, 1].square()],
    )
    draw(
        "plotFit",
        ld["day"],
        [ld["skill"][:, 1, 1], ld["skill"][:, 1, 4], ld["skill"][:, 1, 0]],
    )
    draw(
        "plotAxes", days, [md["dot"][:, 2].abs(), md["other"].abs(), md["fixed"].abs()]
    )
    u = cg["u"]
    seg = u // 512

    def totals(x):
        return t.zeros(57, device=dev, dtype=F).index_add_(0, seg, x.double().sum(1))

    n = totals(t.ones_like(cg["counts"]))
    b = totals(cg["counts"])
    draw(
        "plotRows",
        ar(57) * 512,
        [
            b / n,
            totals(cg["winner"]) / n,
            totals(cg["agreement"]) / n,
            totals(cg["second"]) / n,
        ],
    )
    bg = background["history"][:, :, 1].double() / 128
    draw("plotGates", days, [bg[:, 0], bg[:, 1], bg[:, 5], bg[:, 6]])
    errors = trajectory["budget"][:, 0]
    draw("plotError", days, [errors[:, 3], errors[:, 4], errors[:, 5]])
    draw("plotOutside", days, [trajectory["budget"][:, j, 6] for j in range(4)], 2)
    draw(
        "plotPrefix",
        pr["day"],
        [
            pr["ratio"][:, 1, 1, 0],
            pr["ratio"][:, 1, 1, 1],
            pr["ratio"][:, 1, 63, 0],
            pr["ratio"][:, 1, 63, 1],
        ],
        1.5,
    )
    study = loadpart("secants")
    x = study["day"]
    y = study["secant"][:, 0]
    draw("plotSlope", x, [y[:, 1], y[:, 3], y[:, 4], y[:, 7]], 2, low=-2)
    draw(
        "plotSpread",
        x,
        [y[:, 1], study["remain"][:, 0], study["remain"][:, 2], study["remain"][:, 3]],
        1.5,
        low=-1.5,
    )

    j = loadpart("influence")
    r = loadpart("recovery")["signed"][-1]
    draw(
        "plotLag",
        ar(32) + 1,
        [r[0, :, 0], r[0, :, 1], r[1, :, 0], r[1, :, 1]],
        1.1,
        xmax=32,
        low=-0.1,
    )
    draw(
        "plotVote",
        days,
        [j["above"][:, 0, 1] / 128, j["above"][:, 1, 1] / 97, j["pooled"][:, 0, 14]],
    )
    rare_direction(j, trajectory)


def rare_direction(j, trajectory):
    q = catdict(packs("band") + [loadpart("panelgrid")], ["day", "start", "joint"])
    ix = q["day"].argsort()
    assert t.equal(q["day"][ix], days)
    x = q["start"][ix].double()
    keep = ar(128) != j["selection"][0]
    line = x[:, keep].mean(1)
    witness = x[:, ~keep][:, 0]
    par = (line * witness).sum(2) / line.square().sum(2)
    length = witness.norm(dim=2) / line.norm(dim=2)
    cos = par / length
    off = (witness - par[:, :, None] * line).norm(dim=2) / line.norm(dim=2)
    points = t.searchsorted(
        days,
        T(
            [
                19200,
                19300,
                19520,
                19560,
                19620,
                19640,
                19680,
                19800,
                20000,
                22320,
                29052,
            ],
            I,
        ),
    )
    dates = t.searchsorted(days, T([6920, 19300, 19640, 24440, 24620, 24660], I))
    assert t.equal(days[dates], T([6920, 19300, 19640, 24440, 24620, 24660], I))
    layers = T([1, 3, 5, 14, 15], I)
    high = j["pooled"][:, 0, 14] > 0.50
    terminal = trajectory["budget"][:, 0, 6]
    publish(
        "direction",
        dict(day=days, parallel=par, length=length, cosine=cos, off=off),
        dict(
            day=days[points],
            projection=par[points][:, layers],
            ratio=length[points][:, layers],
            cosine=cos[points][:, layers],
            high=days[high],
            alignment=cos[high, 14],
            range=quant(par[high, 14]),
            gain=quant(terminal[high]),
            times=days[dates],
            counts=j["above"][dates],
            passes=j["hit"][dates, j["selection"][0]],
            joint=q["joint"][ix][dates].sum(1),
        ),
    )
