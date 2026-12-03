"""Build thesis.tex from the exported thesis markdown.

1. Clean the text for submission (drop drafting remarks, file names and references to earlier drafts).
2. Mark up the mathematics properly.
3. Convert to a LaTeX report (title page, abstract, contents, lists, abbreviations, notation, chapters, references).
"""
import re, sys, os, textwrap

HERE = os.path.dirname(os.path.abspath(__file__))
FIG = "fig"
md = open(os.path.join(HERE, "thesis_export.md"), encoding="utf-8").read()

# ---------------------------------------------------------------- 0. unescape markdown outside code fences
parts = re.split(r"(```latex\n.*?\n```)", md, flags=re.S)
for i in range(0, len(parts), 2):
    p = parts[i]
    for a, b in (("\\[", "["), ("\\]", "]"), ("\\*", "*"), ("\\_", "_"), ("&#91;", "[")):
        p = p.replace(a, b)
    parts[i] = p
md = "".join(parts)
md = md[md.index("## Abstract"):]                      # title page is generated separately
md = re.sub(r'"([^"\n]+)"', "\u201c\\1\u201d", md)


# ---------------------------------------------------------------- 1. edits
def sub(old, new, count=1):
    global md
    n = md.count(old)
    if (count == "any" and n == 0) or (count != "any" and n != count):
        sys.exit(f"edit failed ({n} matches, expected {count}): {old[:80]!r}")
    md = md.replace(old, new)


# drafting remarks and references to earlier drafts
sub("The previous version of this thesis asked whether a physics-informed neural network (PINN) could reconstruct the flow at the meter from its few readings and so correct this error. It found that a PINN using only the meter's readings reproduces the meter's own estimate, and that the meter's error comes from patterns of flow that its paths cannot see. This version takes that finding as its starting point.",
    "A natural remedy is a physics-informed neural network (PINN) that reconstructs the flow at the meter from its few readings and so corrects the error. Preliminary work for this thesis found that a PINN using only the meter's readings reproduces the meter's own estimate, and that the meter's error comes from patterns of flow that its paths cannot see. This thesis takes that finding as its starting point.")
sub("checked against out-of-family test flows, and with a Bayesian PINN", "checked against out-of-family test flows and real data, and with a Bayesian PINN")
sub("This chapter explains, without assuming prior knowledge, how the meter works", "This chapter explains how the meter works")
sub(" The previous version of this thesis found an instance of this: a reconstruction constrained by the laminar flow equations reproduced the meter's own estimate exactly.", "")
sub(" Pulsating flow and steady streaming, treated in the previous version, are left out (Section 6.5).", " Pulsating flow and steady streaming are left out.")
sub(" All code is in the breakdown folder: bayes_ufm.py (model and exact estimator), test_null_field.py, test_series.py and bpinn_series.py.", "")
sub("; the earlier reference flow leaked through the wall and inflated the swirl error.", ".")
sub(" As in the laminar case of the previous version, the PINN reproduces the best possible estimate; it does not beat it.", " The PINN reproduces the best possible estimate; it does not beat it.")
sub("the B-PINN's interval", "the Bayesian PINN's interval")
sub(" The previous version's reference flow leaked through the wall and inflated this error; corrected results are summarised here.", "")
sub("The test is in real_data_test.py and the recalculation in recalibrate.py.\n\n", "")
i0 = md.index("### 6.5 What changed from the previous version"); i1 = md.index("## 7. Conclusions")
md = md[:i0] + md[i1:]
i0 = md.index("**Note on references.**"); md = md[:i0].rstrip() + "\n"
sub("within two standard deviations of the thesis prior (Table 5.7)", "within two standard deviations of the baseline prior of Section 4.2 (Table 5.7)")
sub("thesis prior", "baseline prior", "any"); sub("Thesis prior", "Baseline prior", "any")
sub("**Objective 5.** Implement a Bayesian PINN after Molnar and Grauer (2022) for meters in series, and check its estimate and its uncertainty against the exact answer.",
    "**Objective 5.** Implement a Bayesian PINN after Molnar and Grauer (2022) for meters in series, and check its estimate and its uncertainty against the exact answer.\n\n**Objective 6.** Test the model against measured bend flows and published tests of real meters, and recalibrate the prior from them.")
sub("Hamiltonian Monte Carlo then starts from the best of these.", "Hamiltonian Monte Carlo (Neal, 2011) then starts from the best of these.")

# references: corrections checked against Crossref
sub("(Norton, 1988; Braun and Hauck, 1991)", "(Norton, 1989; Braun and Hauck, 1991)", 2)
sub("Norton, S. J. (1988). Tomographic reconstruction of 2-D vector fields: application to flow imaging. Geophysical Journal International, 97(1), 161–168.",
    "Norton, S. J. (1989). Tomographic reconstruction of 2-D vector fields: application to flow imaging. Geophysical Journal International, 97(1), 161–168. DOI 10.1111/j.1365-246X.1989.tb00491.x.")
sub("Dean, W. R. (1928). The stream-line motion of fluid in a curved pipe. Philosophical Magazine, 5(30), 673–695.",
    "Dean, W. R. (1928). The stream-line motion of fluid in a curved pipe (second paper). Philosophical Magazine, Series 7, 5(30), 673–695. DOI 10.1080/14786440408564513.")
sub("IEEE Transactions on Signal Processing, 39(2), 464–471.", "IEEE Transactions on Signal Processing, 39(2), 464–471. DOI 10.1109/78.80830.")
sub("Ultrasonics, 44, e1371–e1378.", "Ultrasonics, 44, e1371–e1378. DOI 10.1016/j.ultras.2006.05.046.")
sub("Optimal Estimation in Approximation Theory, 1–54. Plenum Press, New York.", "Optimal Estimation in Approximation Theory, 1–54. Plenum Press, New York. DOI 10.1007/978-1-4684-2388-4_1.")
md = re.sub(r"\n\d+\. Raynaud, G\.[^\n]*", "", md)
assert "Raynaud" not in md

# ---------------------------------------------------------------- 2. mathematics
M = [
 ("Here u is the fluid velocity, ê is the unit vector along the path and L is the path length.",
  r"Here $\mathbf{u}$ is the fluid velocity, $\hat{\mathbf{e}}_i$ is the unit vector along path $i$ and $L_i$ is its length."),
 ("And a meter with n paths produces exactly n numbers", "And a meter with $n$ paths produces exactly $n$ numbers"),
 ("The flow rate Q is the volume passing per second: the axial velocity w integrated over the cross-section. Slicing the circle into horizontal strips, the strip at height y has length 2R√(1−ŷ²), where R is the pipe radius and ŷ = y/R:",
  r"The flow rate $Q$ is the volume passing per second: the axial velocity $w$ integrated over the cross-section. Slicing the circle into horizontal strips, the strip at height $y$ has length $2R\sqrt{1-\hat y^{2}}$, where $R$ is the pipe radius and $\hat y = y/R$:"),
 ("The factor √(1−ŷ²) is the chord length", r"The factor $\sqrt{1-\hat y^{2}}$ is the chord length"),
 ("where to place n chords", "where to place $n$ chords"),
 ("degree up to 2n−1:", "degree up to $2n-1$:"),
 ("±0.309R and ±0.809R", r"$\pm 0.309R$ and $\pm 0.809R$"),
 ("behaves like (1−r/R) raised to a small power", "behaves like $(1-r/R)$ raised to a small power"),
 ("w ∝ (1−r/R)^(1/n), where n grows slowly", r"$w \propto (1-r/R)^{1/n}$, where $n$ grows slowly"),
 ("n = 7 is typical", "$n = 7$ is typical"),
 ("Two-equation models such as k–ε compute it", r"Two-equation models such as the $k$–$\varepsilon$ model compute it"),
 ("Let w(x, y) be", "Let $w(x, y)$ be"),
 ("Path i returns the chord average Aᵢ[w].", "Path $i$ returns the chord average $A_i[w]$."),
 ("A field h for which every reading is zero, Aᵢ[h] = 0 for all paths,", "A field $h$ for which every reading is zero, $A_i[h] = 0$ for all paths,"),
 ("The flow rate Q[w] is", "The flow rate $Q[w]$ is"),
 ("carries no net flow, Q[h] = 0,", "carries no net flow, $Q[h] = 0$,"),
 ("identical readings for w and for w + h, yet their flow rates differ by Q[h].", "identical readings for $w$ and for $w + h$, yet their flow rates differ by $Q[h]$."),
 ("w = a₀ w_dev + d, so Q = πR²a₀. If the disturbance d has a Gaussian prior with covariance Γ, and F is the matrix of chord averages of the disturbance shapes, the readings are y = a₀ b + F d + ε. Here b holds the readings of the developed profile and ε is measurement noise of variance σ² per path. The best estimate of a₀ and its variance",
  r"$w = a_0 w_{\mathrm{dev}} + d$, so $Q = \pi R^2 a_0$. If the disturbance $d$ has a Gaussian prior with covariance $\Gamma$, and $F$ is the matrix of chord averages of the disturbance shapes, the readings are $y = a_0 b + F d + \varepsilon$. Here $b$ holds the readings of the developed profile and $\varepsilon$ is measurement noise of variance $\sigma^2$ per path. The best estimate of $a_0$ and its variance"),
 ("Setting σ = 0 gives the unavoidable error. The same algebra gives the most probable harmful null field explicitly. The disturbance d* = ΓFᵀ(FΓFᵀ)⁻¹b produces exactly the readings of the developed profile, so the field h* = w_dev − d* reads zero on every path while carrying the full flow of w_dev. Scaled to one standard deviation of the prior, h* is the pattern",
  "Setting $\\sigma = 0$ gives the unavoidable error. The same algebra gives the most probable harmful null field explicitly. The disturbance\n\n```latex\nd^{*} = \\Gamma F^{\\mathsf T}\\left(F\\Gamma F^{\\mathsf T}\\right)^{-1} b\n```\n\nproduces exactly the readings of the developed profile, so the field $h^{*} = w_{\\mathrm{dev}} - d^{*}$ reads zero on every path while carrying the full flow of $w_{\\mathrm{dev}}$. Scaled to one standard deviation of the prior, $h^{*}$ is the pattern"),
 ("w₇ is the 1/7 power-law profile scaled to unit mean velocity, so the flow rate is exactly πR²a₀ and depends on a₀ alone.",
  r"$w_7$ is the 1/7 power-law profile scaled to unit mean velocity, so the flow rate is exactly $\pi R^2 a_0$ and depends on $a_0$ alone."),
 ("s is the change in the developed profile when the exponent n changes by one. Its amplitude η is unknown, with prior standard deviation 1 (n between 6 and 8). Without this term, a model that trusts n = 7 exactly picked up a 0.23 per cent bias at eight paths when the true profile had n = 8.",
  r"$s$ is the change in the developed profile when the exponent $n$ changes by one. Its amplitude $\eta$ is unknown, with prior standard deviation 1 ($n$ between 6 and 8). Without this term, a model that trusts $n = 7$ exactly picked up a 0.23 per cent bias at eight paths when the true profile had $n = 8$."),
 ("Each φₖ carries zero net flow", r"Each $\varphi_k$ carries zero net flow"),
 ("J₀(kr) − J₀(k) for axisymmetric shapes, with k a root of J₂ (the zero-flow condition); and Jₘ(kr)cos mθ and Jₘ(kr)sin mθ for m = 1, 2, …, with k a root of Jₘ. Here m counts how many times the pattern repeats around the pipe: m = 1 is a lopsided profile, m = 2 a two-lobed one. The estimator uses 102 shapes (m up to 8, six radial shapes each).",
  r"$J_0(kr) - J_0(k)$ for axisymmetric shapes, with $k$ a root of $J_2$ (the zero-flow condition); and $J_m(kr)\cos m\theta$ and $J_m(kr)\sin m\theta$ for $m = 1, 2, \dots$, with $k$ a root of $J_m$. Here $m$ counts how many times the pattern repeats around the pipe: $m = 1$ is a lopsided profile, $m = 2$ a two-lobed one. The estimator uses 102 shapes ($m$ up to 8, six radial shapes each)."),
 ("the disturbance w′ is carried downstream at the mean velocity U and mixed by a constant eddy viscosity ν_t:",
  r"the disturbance $w'$ is carried downstream at the mean velocity $U$ and mixed by a constant eddy viscosity $\nu_t$:"),
 ("which rotates the pattern at a rate Ω.", r"which rotates the pattern at a rate $\Omega$."),
 ("Each shape φₖ is an exact solution: its amplitude decays as exp(−ν̂k²z/R), and swirl turns it by m times the swirl angle. The decay constant ν̂ = ν_t/(UR) = 0.0028 follows from a mean eddy viscosity of about 0.07u_τR and a friction velocity u_τ of about 0.04U.",
  r"Each shape $\varphi_k$ is an exact solution: its amplitude decays as $\exp(-\hat\nu k^2 z/R)$, and swirl turns it by $m$ times the swirl angle. The decay constant $\hat\nu = \nu_t/(UR) = 0.0028$ follows from a mean eddy viscosity of about $0.07\,u_\tau R$ and a friction velocity $u_\tau$ of about $0.04\,U$."),
 ("a lopsided profile (m = 1) falls", "a lopsided profile ($m = 1$) falls"),
 ("meters in series share one value of a₀.", "meters in series share one value of $a_0$."),
 ("Larger k means finer structure", "Larger $k$ means finer structure"),
 ("(290 shapes, m up to 14)", "(290 shapes, $m$ up to 14)"),
 ("a developed profile with n = 8 instead of 7", "a developed profile with $n = 8$ instead of 7"),
 ("displaced by 0.3R towards", "displaced by $0.3R$ towards"),
 ("Readings are y = a₀(b + η d) + F E(z) c₀ + ε. Here F holds the chord averages of the shapes, E(z) applies the decay and swirl rotation between the disturbance and the station, c₀ are the shape amplitudes at the disturbance, and ε is the per-path noise.",
  "The readings are\n\n```latex\ny = a_0\\,(b + \\eta\\, d) + F\\,E(z)\\,c_0 + \\varepsilon\n```\n\nwhere $F$ holds the chord averages of the shapes, $E(z)$ applies the decay and swirl rotation between the disturbance and the station, $c_0$ are the shape amplitudes at the disturbance, and $\\varepsilon$ is the per-path noise."),
 ("maps (x, y, z) to an output v (943 weights). The disturbance is w′ = (1 − r²)(v − c(z)), where c(z) is computed at each cross-section so that w′ carries no net flow.",
  r"maps $(x, y, z)$ to an output $v$ (943 weights). The disturbance is $w' = (1 - r^2)\,(v - c(z))$, where $c(z)$ is computed at each cross-section so that $w'$ carries no net flow."),
 ("the flow rate is πR²a₀ with a₀ a trainable number. The Reynolds-number amplitude η is", r"the flow rate is $\pi R^2 a_0$ with $a_0$ a trainable number. The Reynolds-number amplitude $\eta$ is"),
 ("The negative log-posterior is ½Σ(reading misfit)²/σₙ² + ½Σ(residual)²/σ_phys² + ½|weights|² + ½η², with σₙ = 0.003 and σ_phys = 2 × 10⁻⁴.",
  r"The negative log-posterior is $$-\log p = \frac{1}{2\sigma_n^2}\sum(\text{reading misfit})^2 + \frac{1}{2\sigma_{\mathrm{phys}}^2}\sum(\text{residual})^2 + \tfrac12\lVert\text{weights}\rVert^2 + \tfrac12\eta^2,$$ with $\sigma_n = 0.003$ and $\sigma_{\mathrm{phys}} = 2\times10^{-4}$."),
 ("104 − n combinations", "$104 - n$ combinations"),
 ("A meter with n paths gives n readings", "A meter with $n$ paths gives $n$ readings"),
 ("about 8 × 10⁻⁶", r"about $8\times10^{-6}$"),
 ("ring-shaped (m = 0), lopsided (m = 1) and two-lobed (m = 2, cos 2θ) parts", r"ring-shaped ($m = 0$), lopsided ($m = 1$) and two-lobed ($m = 2$, $\cos 2\theta$) parts"),
 ("Four radii cannot separate m = 0 from m = 4, and the parts with m ≥ 3 are missing.", r"Four radii cannot separate $m = 0$ from $m = 4$, and the parts with $m \geq 3$ are missing."),
]
for a, b in M:
    sub(a, b)
sub("At a distance z downstream", "At a distance $z$ downstream")
sub("falls by a factor e every", "falls by a factor $e$ every")
sub("Path offsets (y/R)", "Path offsets ($y/R$)")
sub("at ±0.22R and ±0.65R", r"at $\pm 0.22R$ and $\pm 0.65R$")
for a, b in (("k⁻¹·⁵", "$k^{-1.5}$"), ("k⁻¹", "$k^{-1}$"), ("k⁻²", "$k^{-2}$"), ("10⁻¹³", "$10^{-13}$"),
             ("10⁻⁷", "$10^{-7}$"), ("k–ε", r"$k$–$\varepsilon$")):
    sub(a, b, "any")

open(os.path.join(HERE, "thesis_clean.md"), "w", encoding="utf-8").write(md)

# ---------------------------------------------------------------- 3. inline conversion
UMATH = {"−": "-", "×": r"\times", "±": r"\pm", "≥": r"\geq", "≤": r"\leq", "∝": r"\propto", "≈": r"\approx",
         "σ": r"\sigma", "θ": r"\theta", "η": r"\eta", "ε": r"\varepsilon", "Γ": r"\Gamma", "Ω": r"\Omega",
         "φ": r"\varphi", "ν": r"\nu", "π": r"\pi", "τ": r"\tau", "Σ": r"\Sigma", "μ": r"\mu", "²": "^{2}"}
BAD = set("⁻¹₀₁₂ₖₘᵢᵀ√ŷê′̂ᵢ")


def esc(s):
    out = []
    for ch in s:
        if ch in UMATH:
            out.append("$" + UMATH[ch] + "$")
        elif ch in BAD:
            sys.exit(f"unconverted symbol {ch!r} in: {s[:120]!r}")
        else:
            out.append({"\\": r"\textbackslash{}", "&": r"\&", "%": r"\%", "#": r"\#", "_": r"\_", "{": r"\{",
                        "}": r"\}", "~": r"\textasciitilde{}", "^": r"\^{}", "…": r"\dots{}"}.get(ch, ch))
    return "".join(out).replace("$$", "")


def inline(s):
    links = []
    def keep(m):
        links.append((m.group(1), m.group(2))); return f"\x00{len(links) - 1}\x00"
    disp = []
    def keepd(m):
        disp.append(m.group(1)); return f"\x05{len(disp) - 1}\x05"
    s = re.sub(r"\$\$(.+?)\$\$", keepd, s)
    s = re.sub(r"\[([^\]]+)\]\((https?://[^)]+)\)", keep, s)
    s = re.sub(r"\*\*(.+?)\*\*", lambda m: "\x01" + m.group(1) + "\x02", s)
    toks = re.split(r"(\$[^$]+\$)", s)
    out = "".join(t if (t.startswith("$") and t.endswith("$") and len(t) > 1) else esc(t) for t in toks)
    out = out.replace("\x01", r"\textbf{").replace("\x02", "}")
    out = re.sub(r"\x05(\d+)\x05", lambda m: "\n\\[ %s \\]\n" % disp[int(m.group(1))], out)
    out = re.sub(r"\x00(\d+)\x00", lambda m: r"\href{%s}{%s}" % (links[int(m.group(1))][1], esc(links[int(m.group(1))][0])), out)
    out = re.sub(r"\bDOI (10\.\S+?)(\.?)$", lambda m: r"DOI \href{https://doi.org/%s}{\nolinkurl{%s}}%s" % (m.group(1).replace("\\_", "_"), m.group(1).replace("\\_", "_"), m.group(2)), out)
    return out


# ---------------------------------------------------------------- 4. blocks
FIGS = ["b1_null_fields.png", "b2_layouts.png", "b3_series.png", "b4_series_sweep.png", "b5_bpinn.png",
        "13_swirl_paths.png", "b6_real_data.png"]
blocks, buf, in_code = [], [], False
for line in md.split("\n"):
    if line.startswith("```"):
        buf.append(line)
        in_code = not in_code
        if not in_code:
            blocks.append("\n".join(buf)); buf = []
        continue
    if in_code:
        buf.append(line); continue
    if line.strip() == "":
        if buf: blocks.append("\n".join(buf)); buf = []
    else:
        buf.append(line)
if buf: blocks.append("\n".join(buf))


def short(cap):
    m = re.match(r"(.+?\.)(\s|$)", cap)
    return m.group(1) if m else cap


def _plain_len(c):
    return len(re.sub(r"\$|\\[a-zA-Z]+|[{}^]|\*\*", "", c))


def _wrap_header(h, width):
    prot = re.sub(r"\$[^$]+\$", lambda m: m.group(0).replace(" ", "\x04"), h)
    lines = textwrap.wrap(prot, max(width, 6), break_long_words=False)
    lines = [inline(l.replace("\x04", " ")) for l in lines]
    if len(lines) == 1:
        return lines[0]
    return "\\begin{tabular}[b]{@{}l@{}}%s\\end{tabular}" % " \\\\ ".join(lines)


def table_tex(lines, caption, label):
    rows = [[c.strip() for c in l.strip().strip("|").split("|")] for l in lines if not re.match(r"^\|\s*-", l)]
    ncol = len(rows[0])
    spec, head = "", []
    for j in range(ncol):
        bodymax = max(_plain_len(r[j]) for r in rows[1:])
        if bodymax <= 16:
            spec += "l"
            head.append(_wrap_header(rows[0][j], max(bodymax, 11 if ncol <= 5 else 0, max(len(w) for w in (rows[0][j].split() or [""])))))
        else:
            spec += "L"
            head.append(inline(rows[0][j]))
    body = [" & ".join(head) + r" \\ \midrule"]
    body += [" & ".join(inline(c) for c in r) + r" \\" for r in rows[1:]]
    return ("\\begin{table}[!htbp]\n\\centering\\small\\setlength{\\tabcolsep}{5pt}\n\\caption[%s]{%s}\\label{%s}\n\\begin{tabulary}{\\textwidth}{@{}%s@{}}\n\\toprule\n%s\n\\bottomrule\n\\end{tabulary}\n\\end{table}"
            % (inline(short(caption)), inline(caption), label, spec, "\n".join(body)))


tex, chap, sec, tcount, fcount, figi = [], 0, 0, 0, 0, 0
abstract, refs, mode, prev_eq = [], [], None, False
i = 0
while i < len(blocks):
    b = blocks[i]; nxt = blocks[i + 1] if i + 1 < len(blocks) else ""
    if b == "## Abstract":
        mode = "abstract"; i += 1; continue
    if b == "## References":
        mode = "refs"; i += 1; continue
    m = re.match(r"^## (\d+)\. (.+)$", b)
    if m:
        mode = "body"; chap += 1; sec = 0; tcount = 0; fcount = 0
        assert int(m.group(1)) == chap, b
        tex.append("\\chapter{%s}\\label{ch:%d}" % (inline(m.group(2)), chap)); i += 1; prev_eq = False; continue
    m = re.match(r"^### (\d+)\.(\d+) (.+)$", b)
    if m:
        sec += 1
        assert (int(m.group(1)), int(m.group(2))) == (chap, sec), b
        tex.append("\\section{%s}" % inline(m.group(3))); i += 1; prev_eq = False; continue
    if mode == "abstract":
        abstract.append(inline(b)); i += 1; continue
    if mode == "refs":
        for l in b.split("\n"):
            refs.append(inline(re.sub(r"^\d+\.\s+", "", l)))
        i += 1; continue
    if b.startswith("```latex"):
        eq = b.split("\n", 1)[1].rsplit("\n```", 1)[0].strip()
        tex.append("\\begin{equation}\n%s\n\\end{equation}" % eq); i += 1; prev_eq = True; continue
    if b.startswith("|"):
        mcap = re.match(r"^Table (\d+)\.(\d+)\. (.+)$", nxt, re.S)
        tcount += 1
        if mcap:
            assert (int(mcap.group(1)), int(mcap.group(2))) == (chap, tcount), nxt[:30]
            tex.append(table_tex(b.split("\n"), mcap.group(3), f"tab:{chap}.{tcount}")); i += 2
        else:
            tex.append(table_tex(b.split("\n"), "Estimators compared.", f"tab:{chap}.{tcount}")); i += 1
        prev_eq = False; continue
    if b.startswith("[image:"):
        mcap = re.match(r"^Figure (\d+)\.(\d+)\. (.+)$", nxt, re.S)
        fcount += 1
        assert mcap and (int(mcap.group(1)), int(mcap.group(2))) == (chap, fcount), nxt[:30]
        tex.append("\\begin{figure}[!htbp]\n\\centering\n\\includegraphics[width=\\textwidth]{%s}\n\\caption[%s]{%s}\\label{fig:%d.%d}\n\\end{figure}"
                   % (os.path.join(FIG, FIGS[figi]), inline(short(mcap.group(3))), inline(mcap.group(3)), chap, fcount))
        figi += 1; i += 2; prev_eq = False; continue
    if b.startswith("> "):
        tex.append("\\begin{quote}\\itshape\n%s\n\\end{quote}" % inline(b[2:])); i += 1; prev_eq = False; continue
    if re.match(r"^- ", b):
        items = re.split(r"\n(?=- )", b)
        tex.append("\\begin{itemize}\n%s\n\\end{itemize}" % "\n".join("\\item " + inline(it[2:]) for it in items)); i += 1; prev_eq = False; continue
    if re.match(r"^\d+\. ", b):
        items = re.split(r"\n(?=\d+\. )", b)
        tex.append("\\begin{enumerate}\n%s\n\\end{enumerate}" % "\n".join("\\item " + inline(re.sub(r"^\d+\.\s+", "", it)) for it in items)); i += 1; prev_eq = False; continue
    para = inline(b)
    if prev_eq and (b[:1].islower() or b.startswith("where")):
        para = "\\noindent " + para
    tex.append(para); i += 1; prev_eq = False

assert figi == len(FIGS), figi
body = "\n\n".join(tex)
open(os.path.join(HERE, "body.tex"), "w", encoding="utf-8").write(body)
open(os.path.join(HERE, "abstract.tex"), "w", encoding="utf-8").write("\n\n".join(abstract))
open(os.path.join(HERE, "references.tex"), "w", encoding="utf-8").write(
    "\n\n".join("\\noindent\\hangindent=1.5em\\hangafter=1 " + r for r in refs))
print("chapters", chap, "refs", len(refs), "figures", figi)
