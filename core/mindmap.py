"""Mind maps: a hierarchical map of a lecture, rendered as a clean SVG.

The structure comes from the LLM as JSON; the drawing is done here in
pure Python (no system packages, no browser CDN), so it works the same
on Streamlit Cloud, and the SVG itself is the export file.

    {"title": "Backpropagation", "children": [{"title": "...", "children": [...]}]}

This module does not import Streamlit, so it can be tested on its own.
"""

from xml.sax.saxutils import escape as xml_escape

from core.generate import parse_json_loose

MAX_CHARS = 9000
MAX_DEPTH = 4
MAX_NODES = 60

# layout constants (px)
NODE_W = 210
NODE_H = 40
LEVEL_GAP = 70
ROW_GAP = 14
PAD = 20


def build_mindmap_prompt(lecture, chunks):
    text = "\n".join(c["text"] for c in chunks)[:MAX_CHARS]

    return f"""Turn this lecture into a mind map for revision.

Rules:
- One root: the lecture's main topic.
- 3 to 6 branches, each with up to 4 sub-points (one more level if needed).
- Short labels: 2 to 6 words each, no sentences.
- Everything must come from the text below.
- Reply with ONLY valid JSON, no markdown fences:

{{"title": "...", "children": [{{"title": "...", "children": [{{"title": "..."}}]}}]}}

Lecture: {lecture}

{text}
"""


def parse_mindmap(text):
    """Parse + validate the model's JSON into a clean tree dict."""

    data = parse_json_loose(text)

    if not isinstance(data, dict) or not data.get("title"):
        raise ValueError("The mind map did not come back as JSON.")

    count = [0]

    def clean(node, depth):
        if count[0] >= MAX_NODES or not isinstance(node, dict):
            return None
        title = " ".join(str(node.get("title", "")).split())[:90]
        if not title:
            return None
        count[0] += 1
        out = {"title": title, "children": []}
        if depth < MAX_DEPTH:
            for child in node.get("children", []) or []:
                c = clean(child, depth + 1)
                if c:
                    out["children"].append(c)
        return out

    tree = clean(data, 1)
    if tree is None:
        raise ValueError("The mind map came back empty. Try again.")
    return tree


def to_markdown(tree):
    lines = []

    def walk(node, depth):
        lines.append("  " * depth + "- " + node["title"])
        for child in node.get("children", []):
            walk(child, depth + 1)

    lines.append("# " + tree["title"])
    for child in tree.get("children", []):
        walk(child, 1)
    return "\n".join(lines) + "\n"


def _layout(tree):
    """Assign (x, y) to every node; returns (nodes, links, width, height).

    Left-to-right tidy tree: x by depth, leaves stacked top to bottom,
    parents centered on their children.
    """

    next_y = [PAD]

    def place2(node, depth, parent=None):
        x = PAD + depth * (NODE_W + LEVEL_GAP)
        kids = node.get("children", [])
        me = {"title": node["title"], "x": x, "y": 0, "depth": depth,
              "kids": []}
        if not kids:
            me["y"] = next_y[0]
            next_y[0] += NODE_H + ROW_GAP
        else:
            for k in kids:
                me["kids"].append(place2(k, depth + 1, me))
            me["y"] = (me["kids"][0]["y"] + me["kids"][-1]["y"]) / 2
        return me

    root = place2(tree, 0)

    flat = []
    edges = []

    def flatten(node, parent=None):
        flat.append(node)
        if parent is not None:
            edges.append((parent, node))
        for k in node["kids"]:
            flatten(k, node)

    flatten(root)

    max_depth = max(n["depth"] for n in flat)
    width = PAD * 2 + (max_depth + 1) * NODE_W + max_depth * LEVEL_GAP
    height = next_y[0] + PAD - ROW_GAP
    return flat, edges, width, height


def render_svg(tree):
    """The whole mind map as one standalone SVG string."""

    nodes, edges, width, height = _layout(tree)

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" '
        f'height="{height}" viewBox="0 0 {width} {height}" '
        'font-family="Inter, Segoe UI, sans-serif">',
        f'<rect width="{width}" height="{height}" fill="transparent"/>',
    ]

    for parent, child in edges:
        x1 = parent["x"] + NODE_W
        y1 = parent["y"] + NODE_H / 2
        x2 = child["x"]
        y2 = child["y"] + NODE_H / 2
        mid = (x1 + x2) / 2
        parts.append(
            f'<path d="M{x1},{y1} C{mid},{y1} {mid},{y2} {x2},{y2}" '
            'fill="none" stroke="#94A3B8" stroke-width="1.6"/>'
        )

    for n in nodes:
        root = n["depth"] == 0
        fill = "#1E3A5F" if root else "#FFFFFF"
        stroke = "#1E3A5F" if root else "#CBD5E1"
        color = "#FFFFFF" if root else "#1F2A37"
        weight = 700 if root else 500
        x, y = n["x"], n["y"]
        title = xml_escape(n["title"])
        if len(n["title"]) > 30:
            # two lines for long labels
            words = n["title"].split()
            half = len(words) // 2 or 1
            line1 = xml_escape(" ".join(words[:half]))
            line2 = xml_escape(" ".join(words[half:]))
            text = (
                f'<text x="{x + NODE_W / 2}" y="{y + 16}" text-anchor="middle"'
                f' font-size="12" font-weight="{weight}" fill="{color}">{line1}</text>'
                f'<text x="{x + NODE_W / 2}" y="{y + 31}" text-anchor="middle"'
                f' font-size="12" font-weight="{weight}" fill="{color}">{line2}</text>'
            )
        else:
            text = (
                f'<text x="{x + NODE_W / 2}" y="{y + NODE_H / 2 + 4}" '
                f'text-anchor="middle" font-size="12.5" font-weight="{weight}" '
                f'fill="{color}">{title}</text>'
            )
        parts.append(
            f'<rect x="{x}" y="{y}" width="{NODE_W}" height="{NODE_H}" rx="9" '
            f'fill="{fill}" stroke="{stroke}" stroke-width="1.4"/>'
            + text
        )

    parts.append("</svg>")
    return "".join(parts)
