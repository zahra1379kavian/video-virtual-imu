"""Build a standalone reader and an aggregate-only study archive from the finished report."""

import base64
import hashlib
import json
from zipfile import ZIP_DEFLATED, ZipFile

import markdown
from bs4 import BeautifulSoup

from study import FIG, FOLLOW, HERE, OUT

DELIVERY = HERE / "delivery"
DOCS = {"README.md": "results", "METHODS.md": "methods", "PROTOCOL.md": "plan"}
STYLE = """
html{background:#f0f4f5;color:#142b3b;font:18px/1.48 'Times New Roman',Times,serif}
body{max-width:1080px;margin:auto;background:white;padding:2% 5% 6%}
nav{border-bottom:1px solid #9bb0b9;padding:.8rem 0;color:#415969}
nav a{margin-right:1.5em}a{color:#005f63;text-underline-offset:3px}
h1{font-size:2rem;line-height:1.1;margin-top:1em}h2{font-size:1.52rem;margin-top:1.75em}
h3{font-size:1.17rem;margin-top:1.6em}p,li{max-width:91ch}li{margin:.48em 0}
strong,h3{color:#005b56}small{font-size:.87em;color:#415969}
figure{margin:1.55rem 0;break-inside:avoid}img{display:block;width:100%;height:auto}
figcaption{font-size:.94rem;color:#30495a;margin:.55em 0}
table{border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums;font-size:.94em}
td,th{padding:.42em .62em}tr{border-bottom:1px solid #d6e1e4}
thead{background:#e3f2ef;border-top:2px solid #005b56;text-align:left}
code{font-size:.8em;overflow-wrap:anywhere}pre{background:#f0f4f5;padding:1em;white-space:pre-wrap}
.scroll{overflow-x:auto}section+section{margin-top:3em;border-top:2px solid #9bb0b9}
summary{cursor:pointer;color:#005b56;padding:.48em 0;font-weight:bold}
@media(max-width:720px){html{font-size:16px}nav a{display:inline-block}}
@media print{body{padding:0}html{font-size:11pt;background:white}h2,h3{break-after:avoid}
nav{display:none}a{text-decoration:none;color:inherit}section+section{break-before:page}}
"""


def document(plots):
    source = "".join(
        f'<section id="{key}">'
        + markdown.markdown((HERE / name).read_text(), extensions=["tables", "fenced_code"])
        + "</section>"
        for name, key in DOCS.items()
    )
    tree = BeautifulSoup(source, "html.parser")
    for t in tree.find_all("table"):
        t.wrap(tree.new_tag("div", attrs={"class": "scroll"}))
    used = set()

    def embed(img, path):
        assert path in plots
        used.add(path)
        img["src"] = "data:image/png;base64," + base64.b64encode(path.read_bytes()).decode("ascii")
        img["loading"] = "lazy"

    for img in tree.find_all("img"):
        embed(img, (HERE / img["src"]).resolve())
        caption = img.parent.find_next_sibling()
        fig = tree.new_tag("figure")
        paragraph = img.parent
        paragraph.wrap(fig)
        paragraph.unwrap()
        if caption and caption.name == "p" and caption.get_text().startswith(("Figure ", "Table ")):
            caption.name = "figcaption"
            fig.append(caption.extract())
    for link in tree.select("a[href]"):
        href = link["href"]
        if href in DOCS:
            link["href"] = "#" + DOCS[href]
        elif href.startswith("../figures/revised/comparisons/supplement"):
            link["href"] = "#supplement"
        elif not href.startswith(("https://", "http://", "#")):
            assert (HERE / href).exists(), href
            link.unwrap()
    appendix = tree.new_tag("section", id="supplement")
    title = tree.new_tag("h1")
    title.string = "Supplementary tables"
    appendix.append(title)
    for path in sorted(plots - used):
        panel, suffix = path.stem.split("_", 1)
        name = {"ablation": "Ablations", "external": "Replacements"}[panel]
        desc = {
            "icc": "Mean ICC(A,1)",
            "rho": "Mean Spearman ρ",
            "standing_icc": "Standing ICC(A,1)",
            "standing_rho": "Standing Spearman ρ",
            "moving_icc": "Moving ICC(A,1)",
            "moving_rho": "Moving Spearman ρ",
            "acc_bands": "Acceleration by frequency",
            "gyr_bands": "Angular velocity by frequency",
            "signal_scales": "Trunk and head signal scale",
            "controls": "Controlled comparisons",
        }[suffix]
        block = tree.new_tag("details")
        summary = tree.new_tag("summary")
        summary.string = f"{name} · {desc}"
        block.append(summary)
        img = tree.new_tag("img", alt=summary.string)
        embed(img, path)
        block.append(img)
        appendix.append(block)
    tree.append(appendix)
    assert plots == used
    return f"""<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Virtual IMU reconstruction | Comparisons and ablations</title><style>{STYLE}</style>
<body><nav><a href="#results">Results</a><a href="#methods">Methods</a><a href="#plan">Analysis plan</a><a href="#supplement">Supplement</a></nav>
{tree}</body></html>"""


def main():
    DELIVERY.mkdir(exist_ok=True)
    manifest = json.loads((OUT / "provenance.json").read_text())
    files = [OUT / "provenance.json"]
    for name, sha in manifest["aggregates_sha256"].items():
        path = OUT / name
        assert hashlib.sha256(path.read_bytes()).hexdigest() == sha
        files.append(path)
    plots = set(FIG.glob("*.png")) | set((FIG / "supplement").glob("*.png"))
    assert len(plots) == 29
    report = DELIVERY / "report.html"
    report.write_text(document(plots))
    files += [
        *(HERE / n for n in DOCS),
        *HERE.glob("*.py"),
        *HERE.glob("*.sh"),
        *plots,
        *(FOLLOW / "paper_figures" / n for n in ["labels.py", "layout.py"]),
    ]
    target = DELIVERY / "virtual_imu_comparisons.zip"
    with ZipFile(target, "w", ZIP_DEFLATED, compresslevel=6) as bundle:
        bundle.write(report, report.name)
        for path in sorted(files):
            name = path.relative_to(HERE.parent)
            assert "private" not in name.parts and not path.is_symlink()
            bundle.write(path, str(name))
    with ZipFile(target) as check:
        assert check.testzip() is None
        print(len(check.namelist()), "verified files in", target)


if __name__ == "__main__":
    main()
