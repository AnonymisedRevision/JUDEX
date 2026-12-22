"""Build the flat, self-contained LaTeX source required by IEEE (one .tex file, bibliography inlined,
figures next to it) from main.tex and its \\input files.

Usage (from the paper/ folder, after compiling main.tex so that main.bbl exists):
    python make_flat.py ../TKDE_submission
"""
import os
import re
import shutil
import sys

FIGS = {"fig_toy.pdf": "fig1.pdf", "fig_selfval.pdf": "fig2.pdf", "fig_curves.pdf": "fig3.pdf"}


def inline(path):
    text = open(path, encoding="utf-8").read()

    def repl(m):
        name = m.group(1)
        f = name if name.endswith(".tex") else name + ".tex"
        return inline(f).rstrip("\n")

    return re.sub(r"\\input\{([^}]+)\}", repl, text)


def supplement_labels(aux="supplement.aux"):
    """Label -> printed number (e.g. 'tab:toy' -> 'S6') from the supplement's aux file."""
    labels = {}
    for line in open(aux, encoding="utf-8", errors="ignore"):
        m = re.match(r"\\newlabel\{([^}]+)\}\{\{([^}]*)\}", line)
        if m:
            labels[m.group(1)] = m.group(2)
    return labels


def main(out_dir):
    os.makedirs(out_dir, exist_ok=True)
    tex = inline("main.tex")
    # references into the supplement become literal numbers, and the xr machinery is removed
    labels = supplement_labels()

    def sref(m):
        key = m.group(1)
        if key not in labels:
            raise KeyError("unresolved supplement reference: " + key)
        return labels[key]

    tex = re.sub(r"\\ref\{S-([^}]+)\}", sref, tex)
    tex = tex.replace("\\usepackage{xr-hyper}\n", "").replace("\\externaldocument[S-]{supplement}\n", "")
    bbl = open("main.bbl", encoding="utf-8").read().strip()
    tex = tex.replace("\\bibliographystyle{IEEEtran}\n\\bibliography{refs}", bbl)
    for old, new in FIGS.items():
        tex = tex.replace("{" + old + "}", "{" + new + "}")
        shutil.copyfile(old, os.path.join(out_dir, new))
    # drop full-line comments (escaped \% inside text and tables is untouched)
    tex = "\n".join(l for l in tex.split("\n") if not re.match(r"^\s*%", l))
    tex = re.sub(r"\n{3,}", "\n\n", tex)
    assert "\\input{" not in tex and "\\bibliography{" not in tex
    assert "\\ref{S-" not in tex and "externaldocument" not in tex
    open(os.path.join(out_dir, "manuscript.tex"), "w", encoding="utf-8").write(tex)
    print("wrote", os.path.join(out_dir, "manuscript.tex"), len(tex.split("\n")), "lines")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "../TKDE_submission")
