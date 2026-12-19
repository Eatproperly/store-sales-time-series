"""Create an executed, evidence-backed Notebook and an offline HTML report."""

from pathlib import Path
import nbformat as nb
from nbclient import NotebookClient
from nbconvert import HTMLExporter
import re

d = Path("zero")
md = nb.v4.new_markdown_cell
code = nb.v4.new_code_cell
source = (d / "README.md").read_text()
sections = source.split("\n## ")
cells = [md(sections[0].split("[查看")[0] + "\n\n## " + sections[1])]
cells.append(
    code("""from pathlib import Path
import json
import numpy as np
import pandas as pd
from IPython.display import display, Image
base = Path('zero') if Path('zero/results').exists() else Path('.')
r = base / 'results'
m = pd.read_csv(r / 'metrics.csv')
lock = json.loads((r / 'lock.json').read_text())
def pooled(t):
    return np.sqrt(t.pow(2).mean())
columns = ['reference', 'state_only', 'tree', 'neural', 'blend', 'event']
assert set(m.loc[m.group == 'dev', 'origin']) == set(lock['selection'])
print('融合权重', lock['weights'])
display(m[['group','origin']+columns].round(5))
display(m.groupby('group')[columns].agg(pooled).round(5))
display(pd.read_csv(r / 'full_b3_extension.csv').round(5))""")
)
cells.append(
    code("""import io
from matplotlib.figure import Figure
fig = Figure(figsize=(9, 4.4), dpi=140, layout='constrained')
for ax, group, title in zip(fig.subplots(1,2), ['dev','extension'], ['Original development windows','Additional windows · sampled control']):
    s = m[m.group.eq(group)].sort_values('origin')
    for i, (_, row) in enumerate(s.iterrows()):
        ax.plot([row.blend,row.reference],[i,i],color='#9aaeb8',lw=2)
        for col, colour, name in [('reference','#cc6b35','Reference'),('blend','#006c71','Blend')]:
            ax.scatter(row[col],i,s=62,c=colour,zorder=3,label=name if i==0 else None)
            ax.annotate(f'{row[col]:.3f}', (row[col],i), xytext=(0,10 if col=='reference' else -16),textcoords='offset points',ha='center',fontsize=9)
    ax.set_yticks(range(4),s.origin)
    ax.set_ylim(3.55,-.55)
    ax.set_xlabel('RMSLE  /  lower is better')
    ax.set_title(title,fontsize=11,pad=14)
    ax.grid(axis='x',alpha=.18)
    ax.spines[['top','right','left']].set_visible(False)
    ax.margins(x=.14)
    ax.legend(loc='lower center',bbox_to_anchor=(.5,-.32),ncol=2,frameon=False)
buf = io.BytesIO()
fig.savefig(buf,format='png')
display(Image(data=buf.getvalue()))""")
)
cells.append(md("## " + sections[2]))
cells.append(
    code("""grid = pd.read_csv(r / 'weight_grid.csv')
assert len(grid) == 66
assert np.allclose(grid.iloc[0,:3], lock['weights'])
display(grid.head(5).round(5))
print('特征数量',len((r / 'columns.txt').read_text().splitlines()))""")
)
cells.append(
    md(
        "### 网络实现\n每个训练样本组同时包含同一品类的 54 家门店。最后一层返回正销量的对数几率、正销量条件均值、对数期望和直接回归预测。"
    )
)
model = (d / "net.py").read_text().split("class Peer")[1].split("def groups")[0]
cells.append(
    code(
        "import torch\nfrom torch import nn\nfrom torch.nn import functional as F\nclass Peer"
        + model
        + "\nprint('参数数量',sum(p.numel() for p in Peer(64).parameters()))"
    )
)
cells.append(md("## " + sections[3]))
cells.append(
    code("""study=pd.read_csv(r / 'probe.csv')
display(study[['origin','family_days','true_all_zero','base','with_rule']].round(5))
sub=m[m.group.eq('extension')]
display(sub[['origin','tree_without_last6','tree','direct_head','neural']].round(5))""")
)
cells.append(md("## " + sections[4]))
cells.append(
    code("""diagnostics=pd.read_csv(r / 'diagnostics.csv')
display(diagnostics.drop(columns='origin').groupby('group').agg(pooled).round(5))
print('0.01 的总误差预算',28512 * 0.01**2)
print('单行从 0 误报为 5 的平方误差',round(np.log1p(5)**2,5))""")
)
cells.append(md("## " + sections[5]))
cells.append(
    code("""submission=pd.read_csv(r / 'submission_zero.csv')
assert submission.columns.tolist()==['id','sales'] and len(submission)==28512
assert submission.id.is_unique and np.isfinite(submission.sales).all() and submission.sales.min()>=0
display(submission.head())
print(json.loads((r/'verification.json').read_text()))""")
)
cells.append(
    md(
        "### 可选的完整重训\n运行 Notebook 默认读取已保存的实验结果。启用以下单元格可从原始表格重新训练，所需目录见上文。"
    )
)
cells.append(
    code("""RETRAIN=False
if RETRAIN:
    import subprocess,sys
    subprocess.run([sys.executable,'zero/run.py'],cwd=base.resolve().parent,check=True)""")
)
book = nb.v4.new_notebook(cells=cells)
NotebookClient(book, timeout=120, kernel_name="python3").execute()
nb.validate(book)
nb.write(book, d / "Project_Zero.ipynb")
html, _ = HTMLExporter(
    template_name="lab",
    exclude_input=True,
    exclude_input_prompt=True,
    exclude_output_prompt=True,
).from_notebook_node(book)
html = re.sub(r"<script\b[^>]*>.*?</script>", "", html, flags=re.S | re.I)
html = html.replace(
    "<title>Notebook</title>", "<title>Project Zero · 门店状态与跨店需求预测</title>"
)
html = html.replace(
    "</head>",
    "<style>body{max-width:1080px;margin:auto!important;padding:24px;line-height:1.7} h1,h2,h3{color:#075957} th{background:#ebf6f6} table{font-size:14px!important} p,li{font-size:16px!important}</style></head>",
)
(d / "Project_Zero.html").write_text(html)
print("Notebook cells", len(cells), "HTML bytes", len(html.encode()))
