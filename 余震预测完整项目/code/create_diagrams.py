from pathlib import Path
import xml.etree.ElementTree as ET
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from matplotlib import font_manager

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "figures"
OUT.mkdir(exist_ok=True)
cn_font = Path(r"C:\Windows\Fonts\msyh.ttc")
if cn_font.exists():
    plt.rcParams["font.family"] = font_manager.FontProperties(fname=str(cn_font)).get_name()
    plt.rcParams["axes.unicode_minus"] = False

def make_drawio(name, nodes, edges):
    mxfile = ET.Element("mxfile", host="app.diagrams.net", version="24.7.17")
    diagram = ET.SubElement(mxfile, "diagram", name="Page-1", id=name)
    model = ET.SubElement(diagram, "mxGraphModel", dx="1200", dy="800", grid="1", gridSize="10", page="1", pageWidth="1100", pageHeight="750")
    root = ET.SubElement(model, "root")
    ET.SubElement(root, "mxCell", id="0")
    ET.SubElement(root, "mxCell", id="1", parent="0")
    for n in nodes:
        cell = ET.SubElement(root, "mxCell", id=n["id"], value=n["label"], style="rounded=1;whiteSpace=wrap;html=1;fillColor=#EAF2F8;strokeColor=#4A6A82;fontSize=16;", vertex="1", parent="1")
        ET.SubElement(cell, "mxGeometry", x=str(n["x"]), y=str(n["y"]), width=str(n["w"]), height=str(n["h"]), **{"as":"geometry"})
    for i, (a, b) in enumerate(edges, start=20):
        cell = ET.SubElement(root, "mxCell", id=str(i), style="edgeStyle=orthogonalEdgeStyle;rounded=0;orthogonalLoop=1;jettySize=auto;html=1;endArrow=block;strokeWidth=2;", edge="1", parent="1", source=a, target=b)
        ET.SubElement(cell, "mxGeometry", relative="1", **{"as":"geometry"})
    ET.ElementTree(mxfile).write(OUT / f"{name}.drawio", encoding="utf-8", xml_declaration=True)

def render_pdf(name, nodes, edges):
    fig, ax = plt.subplots(figsize=(11, 7))
    ax.set_xlim(0, 1100); ax.set_ylim(0, 700); ax.axis("off")
    centers = {}
    for n in nodes:
        x, y, w, h = n["x"], 700 - n["y"] - n["h"], n["w"], n["h"]
        box = FancyBboxPatch((x,y),w,h,boxstyle="round,pad=0.02,rounding_size=12",fc="#EAF2F8",ec="#4A6A82",lw=1.5)
        ax.add_patch(box); ax.text(x+w/2,y+h/2,n["label"],ha="center",va="center",fontsize=10,wrap=True)
        centers[n["id"]] = (x+w/2,y+h/2)
    for a,b in edges:
        ax.add_patch(FancyArrowPatch(centers[a],centers[b],arrowstyle="-|>",mutation_scale=13,color="#526D82",lw=1.3,connectionstyle="arc3,rad=0"))
    fig.savefig(OUT / f"{name}.pdf",bbox_inches="tight")
    plt.close(fig)

road_nodes = [
 {"id":"a","label":"赛题与目录核对","x":390,"y":25,"w":300,"h":60},
 {"id":"b","label":"清洗时间、位置与字段","x":390,"y":125,"w":300,"h":60},
 {"id":"c","label":"震级类型审计\n构造 Mw 家族标签","x":390,"y":225,"w":300,"h":70},
 {"id":"d","label":"按提交时点截断特征\nT1 / T2 / T3","x":390,"y":335,"w":300,"h":70},
 {"id":"e","label":"基线与岭回归\n按主震序列留一验证","x":390,"y":445,"w":300,"h":70},
 {"id":"f","label":"误差分析、图表与限制说明","x":390,"y":555,"w":300,"h":60},
]
road_edges=[("a","b"),("b","c"),("c","d"),("d","e"),("e","f")]
make_drawio("fig_roadmap",road_nodes,road_edges); render_pdf("fig_roadmap",road_nodes,road_edges)

pipe_nodes=[
 {"id":"a","label":"主震目录\n+t=0","x":40,"y":80,"w":210,"h":80},
 {"id":"b","label":"可用序列\n按截止时点过滤","x":320,"y":80,"w":210,"h":80},
 {"id":"c","label":"窗口特征\n事件数、Mw最大值","x":600,"y":80,"w":210,"h":80},
 {"id":"d","label":"模型预测\n震级与发生时间","x":880,"y":80,"w":180,"h":80},
 {"id":"e","label":"T1\n不使用余震特征","x":320,"y":250,"w":210,"h":70},
 {"id":"f","label":"T2\n仅用前24小时","x":600,"y":250,"w":210,"h":70},
 {"id":"g","label":"T3\n仅用前72小时","x":600,"y":390,"w":210,"h":70},
]
pipe_edges=[("a","b"),("b","c"),("c","d"),("b","e"),("e","d"),("b","f"),("f","d"),("b","g"),("g","d")]
make_drawio("fig_pipeline",pipe_nodes,pipe_edges); render_pdf("fig_pipeline",pipe_nodes,pipe_edges)
print("Created DrawIO sources and matching vector PDFs in", OUT)
