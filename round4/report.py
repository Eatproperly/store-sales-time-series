"""Generate the Chinese Markdown, notebook and HTML views of the frozen experiment."""

import json
import re
from pathlib import Path

import nbformat as nb
import pandas as pd
from nbclient import NotebookClient
from nbconvert import HTMLExporter

root = Path("round4")
out = root / "results"
table = pd.read_csv(out / "summary.csv").set_index("group")
detail = pd.read_csv(out / "periods.csv")
check = json.loads((out / "verification.json").read_text())
choice = json.loads((out / "lock.json").read_text())
metrics = pd.read_csv(out / "selection.csv").set_index("model")
selected = metrics.loc[choice["model"]]
diagnosis = (
    pd.read_csv(out / "diagnosis.csv")
    .set_index(["group", "version"])
    .loc[("late", "v4")]
)
new = table.loc["new"]
recent = table.loc["late"]
w = pd.read_csv(out / "weights.csv").iloc[0]
assert choice["model"] == "shared"


def row(g, label):
    s = table.loc[g]
    return f"| {label} | {s.v3:.5f} | {s.v4:.5f} | {s.improvement:+.5f} | {int(s.wins)}/{int(s.windows)} | {int(s.won_days)}/{int(s.days)} |"


main = "\n".join(
    [
        row("new", "新增普通日期"),
        row("late", "最近 62 天"),
        row("december", "圣诞节前压力测试"),
        row("dev", "开发集，拟合后"),
    ]
)
intro = f"""# 商店销量预测 V4

厄瓜多尔 54 家门店和 33 个品类，每天 1,782 条预测。提交日期覆盖 2017 年 8 月 16 日至 31 日。

V4 在最近四段历史回测中全部优于 V3，合并 RMSLE 从 {recent.v3:.5f} 降至 {recent.v4:.5f}，相对降低 {recent.improvement / recent.v3:.2%}。另外六段新增回测有四段改善。V4 尚无 Kaggle 成绩。此前提交者反馈的线上分数为 V1 的 0.41543、首日修正版的 0.37749、V2 的 0.37538 和 V3 的 0.37361。

| 回测组 | V3 | V4 | RMSLE 降低值 | 改善窗口 | 改善天数 |
|---|---:|---:|---:|---:|---:|
{main}

每天对各门店、品类的销量加一取自然对数，再计算真实值与预测值之差。RMSLE 是各行误差平方的均值开方，越低越好。分组得分根据所有行合并计算。表中使用未舍入数据计算差值。"""
evaluation = f"""## 一、把最近两个月留到最后

我们先用 15 个旧窗口比较组合方法。固定方案后再评估新增的 6 个窗口、最近的 4 个窗口和圣诞节前的 1 个压力测试窗口。每次生成 16 天预测，按预设长度取前 6 至 16 天计分，所有组共 {check["unique_days"]} 个不同日期。最近四段首尾相接，覆盖 2017 年 6 月 15 日至 8 月 15 日。去掉其中任意一段，其他三段合并仍至少改善 {recent.min_gain_excluding_one:.5f}。

新增日期的 V3 对照按上一轮的历史抽样流程重建，B3 分量使用 125 棵树。最近四段沿用上一轮存档的完整配置。各次模型训练按起点截断真实销量及交易数据。旧窗口曾参与 V3 的开发，新增日期与开发窗口在日历上也有交错。这些结果用于比较同一天上两种方法的差异，无法替代 Kaggle 实测。

两段退步都出现在 2016 年 7 月。新增组的平均绝对误差由 {new.mae3:.2f} 增至 {new.mae4:.2f} 个销量单位。RMSLE 更关注相对误差，绝对误差仍可能上升。节前 12 天的改善较大，因此单独报告。"""
methods = f"""## 二、预测门店需求、是否售出和每日变化

同一家门店的多个品类可能同时高于预期。第一组模型分别估计 10 个高频品类和另外 15 个品类的平均对数销量。模型学习发薪日、星期、节假日和促销安排与需求的关系，将预测与 V3 隐含的门店需求比较。另行预测交易笔数的实验对开发集增益很小，最终组合只采用两组销量修正。历史交易笔数仍作为输入。

第二组模型使用共享门店表示，同时输出直接对数销量、销量大于零的概率和售出时的对数销量。后两个量相乘得到另一份预测。模型会比较有促销、无促销及促销数相近的历史日期。根据训练记录中的关联，条件预测在促销数大于零时将售出概率设为 1。若促销记录包含未售商品，该假设可能产生偏差，直接预测分支和 V3 保留了其他估计。两个随机种子分别为 46、105，训练 1,450 和 1,720 步，预测取平均。

第三组模型从已结束的 V3 回测中学习预测偏差。先对每家店的每个品类计算整段平均误差，再从逐日误差中扣掉这个平均值。两类误差分别用岭回归拟合，按品类向全局系数收缩。每个预测起点只用当时已结束的旧窗口。少于两个可用窗口时跳过该项。

我们在开发集逐窗留出比较四种组合。共用系数的留出 RMSLE 为 {selected.v4:.5f}，V3 为 {selected.v3:.5f}。分品类估计系数没有带来更好的留出成绩。最终方案在 V3 对数预测上叠加六项修正，系数依次为高频需求 {w.core:.3f}、其他需求 {w.broad:.3f}、直接预测差 {w.direct:.3f}、条件预测差 {w.hurdle:.3f}、逐日起伏 {w["shape"]:.3f}、整段水平 {w.level:.3f}。这些系数乘在不同修正量上，无需加总为 1。"""
findings = f"""## 三、改善来自哪里

对最近 62 天，单独校正历史误差得到 {recent.cycles_only:.5f}，单独加入双分支网络得到 {recent.network_only:.5f}，单独修正门店需求得到 {recent.store_only:.5f}。各项合用得到 {recent.v4:.5f}。单用第二个随机种子在最近组得到 {recent.seed105:.5f}，略优于平均方案。为避免根据复核结果反复改权，提交沿用预先确定的双种子平均。

最近四段中有 26 个品类改善，酒类、杂货 II 和海鲜贡献较大。按天分解 V4 的平方对数误差，扣除全网共同偏差、门店偏差和品类偏差后，仍有 {diagnosis.interaction:.1%} 留在具体的门店与品类组合中。实际销量为零的行占总平方误差的 {diagnosis.zero_share:.1%}，销量不超过 5 的行合计占 {diagnosis.at_most_five_share:.1%}。这两组有包含关系。后续可优先分析低销量商品在相邻日期持续售出或断销的条件。"""
verification = f"""## 四、文件核验与复现

提交文件为 `results/submission_v4.csv`，共 28,512 行。第一天沿用 V3。最近 56 天营业不足 42 天、最近 28 天营业不足 20 天，或全店当日促销数低于 5 的门店日同样沿用 V3。这里把门店当日总销量大于零视为营业。测试期共保留 {check["protected"]:,} 行，修改 {check["changes"]:,} 行。

按日期、门店、品类从原始训练表复核了 {check["unique_rows"]:,} 行历史销量。在 {check["perturbed_origins"]} 个起点替换未来销量、交易笔数及衍生历史数组，重新提取 {check["perturbed_horizons"]} 个预测日的输入，结果不变。检查保留了比赛已提供的未来促销数和日历。独立重建 CSV 与提交版逐字节一致。

数据沿用仓库 zero 目录中已核验的比赛 CSV 公开副本。Python 3.12 环境下将比赛的七份 CSV 放入 data 目录，保留仓库中的 V3 文件，从仓库根目录执行以下命令。

```bash
python -m pip install -r zero/requirements.txt
python round4/workflow.py
```

默认命令从已保存的模型重建 `round4/cache/regenerated_v4.csv`，并核对历史结果。加 `--report` 可重新生成报告。加 `--train` 可重训 V4，使用已归档的 V3 预测。加 `--train --refresh-v3` 可一并重建新增日期的 V3 对照。训练会更新结果文件，建议在单独检出目录运行。"""
links = "[提交 CSV](results/submission_v4.csv) · [实验 Notebook](Zero_v4.ipynb) · [HTML 报告](Zero_v4.html) · [逐窗分数](results/periods.csv) · [核验记录](results/verification.json)"
sections = [intro, links, evaluation, methods, findings, verification]
(root / "README.md").write_text("\n\n".join(sections) + "\n", encoding="utf-8")
md = nb.v4.new_markdown_cell
code = nb.v4.new_code_cell
cells = [
    md(intro),
    md(evaluation),
    code("""from pathlib import Path
from IPython.display import display, Image
from io import BytesIO
import numpy as np
import pandas as pd
import json, hashlib
import matplotlib.pyplot as plt

root = Path('round4') if Path('round4/results').exists() else Path('.')
r = root / 'results'
stats = pd.read_csv(r/'summary.csv').set_index('group')
periods = pd.read_csv(r/'periods.csv')
days = pd.read_csv(r/'days.csv')
assert days.date.is_unique and len(days) == 385
for label, group in days.groupby('group'):
    for col in ('v3','v4'):
        np.testing.assert_allclose(np.sqrt(np.mean(group[col]**2)), stats.loc[label,col])
    assert (group.v3 > group.v4).sum() == stats.loc[label,'won_days']
val = periods[periods.group.isin(['new','late'])].reset_index(drop=True)
view = val[['first','last','v3','v4','improvement']].copy()
view.columns = ['开始日期','结束日期','V3','V4','误差降低值']
display(view.round(5))"""),
    code("""fig,ax = plt.subplots(figsize=(8.6,4.1))
g = val.improvement.to_numpy()
ticks = np.arange(len(val))
ax.axhspan(5.5,9.5,color='#eef5fb')
ax.axvline(0,lw=1,color='#52677b')
ax.barh(ticks,g,color=np.where(g>0,'#08786c','#b9512d'),height=.58)
ax.set_yticks(ticks,[a+'  /  '+b[5:] for a,b in zip(val['first'],val['last'])])
ax.set_xlim(-.0029,.006)
ax.set_ylim(9.7,-.7)
for i,v in enumerate(g):
    ax.text(v+np.sign(v)*.0001,i,f'{v:+.5f}',va='center',ha='left' if v>0 else 'right',fontsize=10)
ax.set_xlabel('RMSLE (V3) − RMSLE (V4)')
ax.grid(axis='x',alpha=.15)
ax.spines[:].set_visible(False)
ax.tick_params(length=0,pad=6)
fig.tight_layout()
buf=BytesIO()
fig.savefig(buf,format='png',dpi=145,bbox_inches='tight')
plt.close(fig)
display(Image(data=buf.getvalue(),width=830))"""),
    md("浅蓝底为最近四个窗口。绿色表示 V4 的 RMSLE 下降，橙色表示上升。"),
    md(methods),
    code("""models=pd.read_csv(r/'selection.csv')
models['model']=['共用系数','按起伏和水平拆分','分品类','分品类并拆分']
models.columns=['组合方式','V3','V4 留出得分','赢得窗口数']
display(models.round(6))"""),
    md(findings),
    code("""df=pd.read_csv(r/'diagnosis.csv').query("group == 'late'")
assert np.allclose(df[['date','store','family','interaction']].sum(axis=1),1.)
part=df.set_index('version')[['date','store','family','interaction']].copy()
part.columns=['日期共同偏差','门店偏差','品类偏差','门店与品类的交互项']
display((100*part).round(2).rename_axis('误差占比（%）'))
families=pd.read_csv(r/'families.csv').query("group == 'late'")
assert np.isclose(families.contribution.sum(),stats.loc['late','v3']**2-stats.loc['late','v4']**2)
print('改善品类数', (families.v4<families.v3).sum())"""),
    md(verification),
    code("""audit=json.loads((r/'verification.json').read_text())
path=r/'submission_v4.csv'
v4=pd.read_csv(path)
assert list(v4)==['id','sales'] and v4.id.is_unique and len(v4)==28512
assert v4.sales.ge(0).all() and np.isfinite(v4.sales).all()
assert hashlib.sha256(path.read_bytes()).hexdigest()==audit['sha256']
print(path.name,'行数',len(v4),'首日变更',audit['first_day_changed'])
print('SHA-256',audit['sha256'])
# 已准备好原始数据和依赖时可开启下方开关，独立重建预测并核对存档。
REBUILD = False
if REBUILD:
    import subprocess,sys
    subprocess.run([sys.executable,'round4/workflow.py'],cwd=root.resolve().parent,check=True)"""),
]
book = nb.v4.new_notebook(cells=cells)
NotebookClient(book, kernel_name="python3", timeout=180).execute()
nb.validate(book)
nb.write(book, root / "Zero_v4.ipynb")
html, _ = HTMLExporter(
    template_name="lab",
    exclude_input=True,
    exclude_input_prompt=True,
    exclude_output_prompt=True,
).from_notebook_node(book)
html = re.sub(r"<script\b[^>]*>.*?</script>", "", html, flags=re.IGNORECASE | re.DOTALL)
html = html.replace("<title>Notebook</title>", "<title>商店销量预测 V4</title>")
html = html.replace(
    "</head>",
    "<style>body{max-width:980px;margin:auto!important;padding:24px;line-height:1.72} h1,h2,h3{color:#075957} th{background:#eef8f6} table{font-size:14px!important} p,li{font-size:16px!important} @media print{body{padding:0} table,img{break-inside:avoid}}</style></head>",
)
(root / "Zero_v4.html").write_text(html, encoding="utf-8")
print(len(cells), "cells executed")
