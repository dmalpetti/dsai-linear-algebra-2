"""Videos of the solutions of a system u'(t) = A u(t) of two differential equations, made with manim.

Import them with

    from ode_utils import CASES, video

video(lam1, lam2, x1, x2, u0, T) builds the 2x2 matrix A with eigenvalues lam1, lam2 and
eigenvectors x1, x2, writes the solution with initial condition u0 as a linear combination of
eigenvectors, and shows it for t from 0 to T;
CASES contains the five systems of Figure 3.1 of the Syllabus, e.g. video(**CASES["bounded"]).
"""

from fractions import Fraction

import numpy as np
from IPython.display import Video
from manim import (ITALIC, LEFT, ORIGIN, PI, RIGHT, UP, DOWN, WHITE, ArcBetweenPoints, Arrow, Axes, DashedLine,
                   Dot, Line, MarkupText, Scene, Text, ValueTracker, VGroup, VMobject, always_redraw, linear,
                   tempconfig)

from plot2d_utils import COLORS

# The five systems of Figure 3.1 of the Syllabus, all with the initial condition u0 = (1, 0)
CASES = {
    "convergent, non-oscillating": dict(lam1=-3, lam2=-1, x1=(1, -1), x2=(1, 1), T=4),
    "convergent, oscillating":     dict(lam1=-0.1 + 1j, lam2=-0.1 - 1j, x1=(1, 1j), x2=(1, -1j), T=4 * np.pi),
    "divergent, non-oscillating":  dict(lam1=-1, lam2=1, x1=(1, -1), x2=(1, 1), T=2.5),
    "divergent, oscillating":      dict(lam1=0.1 + 1j, lam2=0.1 - 1j, x1=(1, 1j), x2=(1, -1j), T=4 * np.pi),
    "bounded":                     dict(lam1=1j, lam2=-1j, x1=(1, 1j), x2=(1, -1j), T=4 * np.pi),
}


def build_matrix(lam1, lam2, x1, x2):
    """The real matrix A = S Λ S^(-1), with eigenvalues lam1, lam2 and eigenvectors x1, x2."""
    S = np.column_stack([np.array(x1, dtype=complex), np.array(x2, dtype=complex)])
    A = S @ np.diag([lam1, lam2]) @ np.linalg.inv(S)
    if np.abs(A.imag).max() > 1e-9:
        raise ValueError("A is not real: if lam1 is complex, lam2 must be its conjugate and x2 the conjugate of x1")
    return A.real


def solution(lam1, lam2, x1, x2, u0, times):
    """u(t) = c1 e^(lam1 t) x1 + c2 e^(lam2 t) x2 at the given times, one row (u1, u2) per time."""
    S = np.column_stack([np.array(x1, dtype=complex), np.array(x2, dtype=complex)])
    c = np.linalg.solve(S, np.array(u0, dtype=complex))   # the components of u0 in the basis of eigenvectors
    terms = [c[i] * np.exp(lam * times)[:, None] * S[:, i] for i, lam in enumerate((lam1, lam2))]
    return (terms[0] + terms[1]).real


def show(z):
    """A number written as in the Syllabus, e.g. -0.1 + i."""
    z = complex(z)
    re, im = round(z.real, 10), round(z.imag, 10)
    def num(v):
        return f"{abs(v):g}"
    if im == 0:
        return ("−" if re < 0 else "") + num(re)
    imag = "i" if abs(im) == 1 else num(im) + "i"
    if re == 0:
        return ("−" if im < 0 else "") + imag
    return ("−" if re < 0 else "") + num(re) + (" − " if im < 0 else " + ") + imag


def _parts(z):
    """Real and imaginary part of z, with the rounding errors removed."""
    z = complex(z)
    return tuple(0.0 if abs(v) < 1e-10 else round(v, 10) for v in (z.real, z.imag))


# The solution is written as a list of pieces: strings of text (Pango markup, e.g. "<i>t</i>"), powers
# ("sup", base, exponent), fractions ("frac", numerator, denominator) and column vectors ("vec", [entry, entry]),
# where the entries are lists of pieces too. _render turns the list into a manim object.

def _number(v):
    """|v| as a list of pieces: an integer, a fraction like 1/2, or a decimal."""
    v = abs(v)
    f = Fraction(v).limit_denominator(100)
    if abs(float(f) - v) < 1e-9:
        return [str(f.numerator)] if f.denominator == 1 else [("frac", str(f.numerator), str(f.denominator))]
    return [f"{v:.4g}"]


def _entry(z):
    """A complex number, e.g. 1, −2i, 1/2+i."""
    re, im = _parts(z)
    if im == 0:
        return (["−"] if re < 0 else []) + _number(re)
    imag = ([] if abs(im) == 1 else _number(im)) + ["<i>i</i>"]
    if re == 0:
        return (["−"] if im < 0 else []) + imag
    return (["−"] if re < 0 else []) + _number(re) + (["−"] if im < 0 else ["+"]) + imag


def _column(x):
    """A column vector; its entries are numbers or lists of pieces."""
    return [("vec", [v if isinstance(v, list) else _entry(v) for v in x])]


def _exp(lam):
    """e^(lam t), written as in the Syllabus (e^t, e^(−3t), e^((−0.1+i)t)); nothing if lam = 0."""
    re, im = _parts(lam)
    def times_t(v, unit=""):
        return ("−" if v < 0 else "") + ("" if abs(v) == 1 else f"{abs(v):g}") + unit + "<i>t</i>"
    if re == 0 and im == 0:
        return []
    if im == 0:
        return [("sup", "e", times_t(re))]
    if re == 0:
        return [("sup", "e", times_t(im, "<i>i</i>"))]
    imag = ("" if abs(im) == 1 else f"{abs(im):g}") + "<i>i</i>"
    return [("sup", "e", "(" + f"{re:g}".replace("-", "−") + ("−" if im < 0 else "+") + imag + ")<i>t</i>")]


def _term(sign, body, factor, first):
    """One term of a sum: its sign (omitted if it is a + in front), its coefficient and the rest."""
    if first:
        return (["−"] if sign == "−" else []) + body + factor
    return [f" {sign} "] + body + factor


def _sum(terms):
    """A sum of real coefficients times factors, e.g. 3e^t − e^(−t); 0 if all the coefficients are zero."""
    out = []
    for c, factor in terms:
        if abs(c) < 1e-10:
            continue
        body = [] if factor and abs(abs(c) - 1) < 1e-10 else _number(c)
        out += _term("−" if c < 0 else "+", body, factor, not out)
    return out or ["0"]


def formula(lam1, lam2, x1, x2, u0):
    """The solution u(t) = c1 e^(lam1 t) x1 + c2 e^(lam2 t) x2, followed by its explicit (real) form, as pieces."""
    lams = (lam1, lam2)
    S = np.column_stack([np.array(x1, dtype=complex), np.array(x2, dtype=complex)])
    c = np.linalg.solve(S, np.array(u0, dtype=complex))   # the components of u0 in the basis of eigenvectors
    lhs = ["<b>u</b>(<i>t</i>) = "]

    # the linear combination of eigenvectors (the terms with c_i = 0 are left out)
    combination = []
    for ci, lam, x in zip(c, lams, (S[:, 0], S[:, 1])):
        re, im = _parts(ci)
        if re == 0 and im == 0:
            continue
        if im == 0:
            sign, body = ("−" if re < 0 else "+"), ([] if abs(re) == 1 else _number(re))
        elif re == 0:
            sign, body = ("−" if im < 0 else "+"), ([] if abs(im) == 1 else _number(im)) + ["<i>i</i>"]
        else:
            sign, body = "+", ["("] + _entry(ci) + [")"]
        combination += _term(sign, body, _exp(lam) + _column(x), not combination)
    if not combination:
        return lhs + _column((0, 0))

    # the explicit form, with the two components of u(t)
    if all(_parts(lam)[1] == 0 for lam in lams):
        # real eigenvalues: in each component, the coefficients of the same exponential are added up
        exps = {}
        for ci, lam, i in zip(c, lams, (0, 1)):
            exps.setdefault(_parts(lam)[0], []).append((ci, i))
        explicit = _column([_sum([(sum((ci * S[j, i]).real for ci, i in group), _exp(lam))
                                  for lam, group in exps.items()]) for j in (0, 1)])
    else:
        # complex conjugate eigenvalues a ± ib: the two terms are conjugate, so u(t) = 2 Re(c1 e^(lam1 t) x1)
        # = e^(at) (2 Re(c1 x1) cos(bt) − 2 Im(c1 x1) sin(bt))
        a, b = _parts(lam1)
        w = 2 * c[0] * S[:, 0]
        p, q = w.real, -w.imag
        if b < 0:
            b, q = -b, -q
        arg = "<i>t</i>" if b == 1 else f"{b:g}<i>t</i>"
        explicit = _exp(a) + _column([_sum([(p[j], [f"cos({arg})"]), (q[j], [f"sin({arg})"])]) for j in (0, 1)])

    return lhs + combination + [" = "] + explicit


def _text(markup, size, color):
    """A text, with the middle of its letters at y = 0 and its left end at x = 0."""
    # a reference letter x in front, to align the text vertically; then it is removed
    text = MarkupText("x" + markup, font_size=size, color=color)
    ref = text[0]
    text.remove(ref)
    return text.shift(-ref.get_center()[1] * UP - text.get_left()[0] * RIGHT)


def _render(pieces, size, color):
    """The manim object of a list of pieces, with the middle of the letters (the fraction lines) at y = 0."""
    unit = size / 48                                       # lengths proportional to the size of the text
    merged = []                                            # consecutive strings merged in a single text
    for p in pieces:
        if isinstance(p, str) and merged and isinstance(merged[-1], str):
            merged[-1] += p
        else:
            merged.append(p)
    group, x = VGroup(), 0.0
    for p in merged:
        before, after = 0.03 * unit, 0.03 * unit
        if isinstance(p, str):
            if p.strip() == "":
                x += 0.2 * unit * len(p)
                continue
            m = _text(p.strip(), size, color)
            before += 0.2 * unit * (len(p) - len(p.lstrip()))
            after += 0.2 * unit * (len(p) - len(p.rstrip()))
        elif p[0] == "sup":
            base = _text(p[1], size, color)
            exponent = _text(p[2], 0.68 * size, color)
            exponent.shift((base.get_right()[0] + 0.03 * unit) * RIGHT + 0.36 * unit * UP)
            m = VGroup(base, exponent)
        elif p[0] == "frac":
            num, den = (_text(s, 0.7 * size, color) for s in p[1:])
            width = max(num.width, den.width) + 0.06 * unit
            line = Line(LEFT * width / 2, RIGHT * width / 2, color=color, stroke_width=1.5 * size / 30)
            num.next_to(line, UP, buff=0.07 * unit)
            den.next_to(line, DOWN, buff=0.07 * unit)
            m = VGroup(num, line, den)
        else:
            rows = VGroup(*(_render(e, size, color) for e in p[1])).arrange(DOWN, buff=0.25 * unit)
            rows.move_to(ORIGIN)
            h = rows.height + 0.15 * unit
            parens = []
            for side, angle in ((LEFT, PI / 3), (RIGHT, -PI / 3)):
                arc = ArcBetweenPoints(h / 2 * UP, h / 2 * DOWN, angle=angle, color=color, stroke_width=1.6 * size / 30)
                parens.append(arc.next_to(rows, side, buff=0.06 * unit))
            m = VGroup(parens[0], rows, parens[1])
            before = after = 0.06 * unit
        m.shift((x + before - m.get_left()[0]) * RIGHT)
        group.add(m)
        x = m.get_right()[0] + after
    return group


def behaviour(lam1, lam2):
    """The behaviour expected from the eigenvalues, as in Section 3.7 of the Syllabus."""
    lams = [complex(lam1), complex(lam2)]
    oscillating = any(abs(l.imag) > 1e-12 for l in lams)
    re = max(l.real for l in lams)
    if re < 0:
        kind = "convergent"
    elif re > 0:
        kind = "divergent"
    elif all(abs(l.real) < 1e-12 for l in lams) and oscillating:
        return "bounded, oscillating"
    else:
        return "a zero eigenvalue: neither convergent nor divergent"
    return kind + (", oscillating" if oscillating else ", non-oscillating")


class SolutionInTime(Scene):
    """The solution in two panels: u1(t) and u2(t) versus t, and the vector u(t) in the plane."""

    def __init__(self, lam1, lam2, x1, x2, u0, T, **kwargs):
        self.lam1, self.lam2, self.x1, self.x2, self.u0, self.T = lam1, lam2, x1, x2, u0, T
        super().__init__(**kwargs)

    def construct(self):
        lam1, lam2, x1, x2, T = self.lam1, self.lam2, self.x1, self.x2, self.T
        ink, light = COLORS["black"], COLORS["light black"]
        times = np.linspace(0, T, 801)
        U = solution(lam1, lam2, x1, x2, self.u0, times)
        height = 1.15 * np.abs(U).max()                   # vertical range of the left panel
        R = 1.15 * np.linalg.norm(U, axis=1).max()        # range of the right panel

        title = Text(f"λ₁ = {show(lam1)},   λ₂ = {show(lam2)}:   {behaviour(lam1, lam2)}",
                     color=ink, font_size=30).to_edge(UP, buff=0.35)

        # the solution as a linear combination of eigenvectors, at the bottom; the panels fill the space in between
        written = _render(formula(lam1, lam2, x1, x2, self.u0), 26, ink)
        if written.width > 13.4:
            written.scale_to_fit_width(13.4)
        written.to_edge(DOWN, buff=0.3).set_x(0)
        top, bottom = title.get_bottom()[1] - 0.6, written.get_top()[1] + 0.35
        size, middle = min(5, top - bottom), (top + bottom) / 2

        # left panel: u1(t) and u2(t) versus t
        axes = dict(color=light, include_ticks=False, stroke_width=3, tip_width=0.2, tip_height=0.2)
        left = Axes(x_range=[0, 1.08 * T], y_range=[-height, height], x_length=6.4, y_length=size, tips=True,
                    axis_config=axes)
        left.move_to(3.3 * LEFT + middle * UP)
        t_label = Text("t", color=ink, font_size=28, slant=ITALIC).next_to(left.x_axis.get_end(), RIGHT, buff=0.15)
        legend = VGroup(Text("u₁(t)", color=COLORS["blue"], font_size=26),
                        Text("u₂(t)", color=COLORS["green"], font_size=26)).arrange(RIGHT, buff=0.5)
        legend.next_to(left, UP, buff=0.05).align_to(left, RIGHT)

        # right panel: the vector u(t) in the plane, the trajectory of its tip and, if real, the eigenspaces (dashed)
        plane = Axes(x_range=[-R, R], y_range=[-R, R], x_length=size, y_length=size, tips=True, axis_config=axes)
        plane.move_to(3.85 * RIGHT + middle * UP)
        u1_label = Text("u₁", color=ink, font_size=26).next_to(plane.x_axis.get_end(), RIGHT, buff=0.12)
        u2_label = Text("u₂", color=ink, font_size=26).next_to(plane.y_axis.get_end(), UP, buff=0.12)
        eigenspaces = VGroup()
        if abs(complex(lam1).imag) < 1e-12 and abs(complex(lam2).imag) < 1e-12:
            for x in (x1, x2):
                d = np.real(np.array(x, dtype=complex))
                d = d / np.linalg.norm(d) * R
                eigenspaces.add(DashedLine(plane.c2p(*(-d)), plane.c2p(*d), color=light, stroke_width=3, dash_length=0.12))

        k = ValueTracker(0)   # the index of the current time in `times`

        def now():
            return int(round(k.get_value()))

        def up_to_now(ax, xs, ys, color, width):
            n = max(now(), 1)
            curve = VMobject(stroke_color=color, stroke_width=width)
            curve.set_points_as_corners([ax.c2p(x, y) for x, y in zip(xs[:n + 1], ys[:n + 1])])
            return curve

        def vector():
            tip = plane.c2p(*U[now()])
            if np.linalg.norm(tip - plane.c2p(0, 0)) < 0.05:
                return Dot(plane.c2p(0, 0), color=COLORS["orange"], radius=0.05)
            return Arrow(plane.c2p(0, 0), tip, buff=0, color=COLORS["orange"], stroke_width=6,
                         max_tip_length_to_length_ratio=0.25, max_stroke_width_to_length_ratio=12)

        u1_curve = always_redraw(lambda: up_to_now(left, times, U[:, 0], COLORS["blue"], 4))
        u2_curve = always_redraw(lambda: up_to_now(left, times, U[:, 1], COLORS["green"], 4))
        dots = always_redraw(lambda: VGroup(Dot(left.c2p(times[now()], U[now(), 0]), color=COLORS["blue"], radius=0.06),
                                            Dot(left.c2p(times[now()], U[now(), 1]), color=COLORS["green"], radius=0.06)))
        path = always_redraw(lambda: up_to_now(plane, U[:, 0], U[:, 1], COLORS["blue"], 3))
        arrow = always_redraw(vector)

        self.add(title, written, left, t_label, legend, plane, u1_label, u2_label, eigenspaces,
                 u1_curve, u2_curve, path, dots, arrow)
        self.wait(0.5)
        self.play(k.animate.set_value(len(times) - 1), run_time=10, rate_func=linear)
        self.wait(1)


def video(lam1, lam2, x1, x2, u0=(1, 0), T=4 * np.pi):
    """Print the matrix A, write the solution and show its video, for t from 0 to T (about ten seconds)."""
    A = build_matrix(lam1, lam2, x1, x2)
    print("A =")
    print(np.round(A, 3))
    settings = {"quality": "medium_quality", "background_color": WHITE, "verbosity": "WARNING",
                "progress_bar": "none", "disable_caching": True}
    with tempconfig(settings):
        scene = SolutionInTime(lam1, lam2, x1, x2, u0, T)
        scene.render()
        path = scene.renderer.file_writer.movie_file_path
    return Video(str(path), embed=True, html_attributes='controls autoplay loop style="max-width: 100%;"')
