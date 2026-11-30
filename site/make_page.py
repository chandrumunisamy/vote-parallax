"""Build the GitHub Pages demo (docs/2d/index.html) from template.html and the two data files."""
from pathlib import Path

here = Path(__file__).resolve().parent
NL = chr(10)


def safe(text: str) -> str:
    return text.replace("</", "<" + chr(92) + "/")      # keep inline JSON from closing the script tag


page = (here / "template.html").read_text(encoding="utf-8")
samples = safe((here / "site_data.json").read_text(encoding="utf-8"))
items = safe((here / "items.json").read_text(encoding="utf-8"))
page = page.replace("/*__ITEMS__*/null", items).replace("/*__SAMPLES__*/null", samples)
head, rest = page.split("</style>", 1)
html = NL.join([
    "<!doctype html>",
    '<html lang="en">',
    "<head>",
    '<meta charset="utf-8">',
    '<meta name="viewport" content="width=device-width, initial-scale=1, viewport-fit=cover">',
    "<style>body{margin:0}img{max-width:100%}[hidden]{display:none!important}</style>",
    head + "</style>",
    "</head>",
    "<body>",
    rest,
    "</body>",
    "</html>",
    "",
])
out = here.parent / "docs" / "2d" / "index.html"
out.parent.mkdir(exist_ok=True)
out.write_text(html, encoding="utf-8", newline=NL)
print(out, len(html))
