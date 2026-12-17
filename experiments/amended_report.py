"""Compose the audited data and failure-aware views into a local HTML file."""

import json
from pathlib import Path

from ev_charging import provenance
from ev_charging.deep_training import canonical
from experiments.amended_evidence import OUT, locked, publish, require, seal, session
from experiments.balanced_report import TEMPLATE
from tests.check_torch_environment import verified_manifest

SCRIPT = Path("experiments/amended_report.js")
EXTRA = """
<section id="stability"><h2>Stability and failed assignments</h2>
<p class="notice">Double DQN C06 passed short screening and exceeded the Q limit
during longer training. The owner approved an amendment after seeing this
failure. Any numerical failure excludes the pair from recommendation.
No substitutions or second chances. Survivor performance may be optimistic.</p>
<h3>Confirmation failures by size · out of five</h3>
<div id="failureRates"></div>
<h3>All numerical stops</h3><div id="failures"></div>
<article><h3>One forensic reconstruction · Double DQN C06</h3>
<p>Two chargers, block 2. The original day-256 model and all four final extrema
matched exactly. Positive idle predictions exceeded 100,000 CU in three
sampled feasible rows. The true feasible return lies within [−16,800, 0]
under the approved two-point generator. The green series shows feasible
maxima and orange shows masked-out maxima. The forensic run adds no repetition.</p>
<div class="grid"><div id="growth"></div><div id="norms"></div></div>
</article><article><h3>Runtime by station · confirmation</h3><div id="runtime"></div>
<p class="muted">Peak memory is the cumulative process high-water mark.
Training includes durable logging. Full fit time also includes checkpoint
writes, evaluation and verification. Lighter and heavier demand use distinct days.</p>
</article></section>
"""


def render(payload: dict, digest: str) -> str:
    """Reuse the earlier page shell and graph primitives with updated views."""
    base = TEMPLATE.split('options("size",')[0]
    base = base.replace('<a href="#methods">', '<a href="#stability">Stability</a>'
                        '<a href="#methods">')
    base = base.replace('<section id="methods">', EXTRA+'<section id="methods">')
    base = base.replace('All fits, stability and compute', 'Completed fits and compute')
    base = base.replace('minmax(min(380px', 'minmax(min(400px')
    base = base.replace('</style>', '''
    .scroll{max-width:100%}section{scroll-margin-top:12px}
    th:first-child,td:first-child{position:sticky;left:0;background:#f5faf8}
    th:first-child{z-index:2}th{z-index:1}nav{font-size:14px}
    .scroll+ h3{margin-top:22px}#failureRates{margin-bottom:22px}
    #ranks td:last-child{white-space:normal;min-width:140px}
    @media(max-width:620px){.card strong{font-size:20px}.scroll{max-height:385px}
    td:first-child,th:first-child{position:static}#growth svg,#norms svg{min-width:0}}
    </style>''')
    base = base.replace("are descriptive and conditional on this study.</p>",
                        "are descriptive and conditional on this study.</p>"
                        '<p id="decision" class="notice"></p>')
    base = base.replace('<section id="confirmation">', """
<section><h2>What the completed comparisons show</h2>
<p>Both searches selected C01, which reduces the Adam learning rate from 0.001
to 0.0003. In nominal shared-grid comparisons both selected agents spent less
than Least Slack Time and delivered less of the requested energy. Neither met
the historical service and savings rule. A less negative return is better.</p>
<div id="overview"></div><p class="muted">Secondary contrasts against Least
Slack Time at nominal demand. Return and bill differences are daily CU.
Energy and completion are admitted service differences in percentage points.
Brackets give paired 95% intervals. Missing fits preclude a comparison.</p></section>
<section id="confirmation">""")
    base = base.replace("Completed fits and compute</summary>",
                        "Completed fits and compute</summary><p>Service here averages "
                        "daily rates over defined days. Block IDs in job names start at 0. "
                        "The selectors and block lists start at 1.</p>")
    base = base.replace('x=t=>134+348', 'x=t=>146+336').replace(
        'x="118"', 'x="137"')
    base = base.replace("'+fmt(a,Math.abs", "'+(i&&lo==hi?'':fmt(a,Math.abs").replace(
        "<3?2:1)+'</text>'", "<3?2:1))+'</text>'")
    base = base.replace("if(!rows)svg", "if(!rows&&(!i||bottom!=top))svg")
    recipe = "const recipes="+TEMPLATE.split("const recipes=")[1].split('put("chosen"')[0]
    # Other ordinary script fragments are static project resources.
    tail = TEMPLATE.split('put("fits",')[1].split('document.querySelectorAll')[0]
    page = (base+recipe+SCRIPT.read_text()+'\nput("fits",'+tail+
            '\n</script></html>')
    return page.replace("__HASH__", digest).replace(
        "__DATA__", canonical(payload).replace("<", "\\u003c"))


def main() -> None:
    with session() as clock:
        source = verified_manifest("experiments.amended_report")
        data = locked("analysis")
        checksum = provenance.digest(OUT/"analysis.json")
        page = render(data, checksum)
        path = OUT/"report.html"
        if not path.exists():
            publish(path, page)
        require(path.read_text() == page, "Report drift")
        raw = page.split('id="records" type="application/json">')[1].split("</script>")[0]
        require(json.loads(raw) == data, "Embedded study drift")
        if not (OUT/"report_source.json").exists():
            seal("report_source", source)
        provenance.verify(locked("report_source"))
        print(seal("report", dict(html=provenance.digest(path), analysis=checksum,
                                  script=provenance.digest(SCRIPT))))
        clock.boundary()


if __name__ == "__main__":
    main()
