"""Build an executed experiment notebook, Markdown summary and standalone Chinese HTML report."""

import json
import re
from pathlib import Path

import nbformat as nb
import pandas as pd
from nbclient import NotebookClient
from nbconvert import HTMLExporter

folder = Path("round3")
out = folder / "results"
results = pd.read_csv(out / "summary.csv").set_index("group")
checks = json.loads((out / "verification.json").read_text())
sel = json.loads((out / "selection.json").read_text())
early = checks["early_weights_check"]
fresh = results.loc["fresh"]
detail = pd.read_csv(out / "metrics.csv").query("group=='fresh'")


def row(group, desc):
    r = results.loc[group]
    return f"| {desc} | {r.v2:.5f} | {r.v3:.5f} | {r.gain:+.5f} | {int(r.days_won)}/{int(r.days)} |"


table = "\n".join(
    [
        row("archive", "14 个旧窗口，选择权重"),
        row("fresh", "5 个新增窗口，抽样对照"),
        row("full", "7 月 1–14 日，完整配置"),
    ]
)
periods = "\n".join(
    f"| {r.first} 至 {r.last} | {r.v2:.5f} | {r.v3:.5f} | {r.gain:+.5f} | {r.days_won}/{r.days} |"
    for r in detail.itertuples()
)
weights = sel["weights"]
assert weights == [0.1, 0.3, 0.1, 0.5], (
    "Update the description if retraining changes the selected weights."
)
intro = f"""# 商店销量预测 V3

厄瓜多尔 54 家门店、33 个品类，预测 2017 年 8 月 16 日至 31 日每天的销量。

V3 在五段新增历史数据中的四段降低了误差，合并 RMSLE 从 {fresh.v2:.5f} 降至 {fresh.v3:.5f}，相对降幅为 {100 * fresh.gain / fresh.v2:.2f}%。每次去掉其中一段，剩余四段的合并改善仍至少为 {fresh.min_gain_if_drop_one:.5f}。平均绝对误差由 {fresh.mae_v2:.2f} 降至 {fresh.mae_v3:.2f} 个销量单位。

提交者反馈的 Kaggle 分数为 V1 的 0.41543、首日修正版的 0.37749 和 V2 的 0.37538。V3 尚无线上成绩。不同日期的需求波动差异很大，应在相同日期上比较模型。

| 回测范围 | V2 | V3 | RMSLE 降低值 | 改善天数 |
|---|---:|---:|---:|---:|
{table}

RMSLE 是每行预测销量与实际销量分别加一取自然对数后，两者之差的平方均值再开方。合并分数按全部样本计算，越低越好。改善天数按每日的 1,782 行一起判定。"""

s1 = f"""## 一、在未参与本轮选权的日期上比较

每个起点向后预测 16 天。为避免与旧窗口重叠，最后两段分别只计前 10 天和 14 天。五段合计 72 天、128,304 行。第一段 V3 的合并误差略升，虽然它有 10 天胜出，但误差较大的几天抵消了其余日期的收益。

五段对照都用 125 棵树的抽样版替代 V2 中计算量最大的 B3 模型。预先指定的 2017 年 7 月 1–14 日另用完整 600 棵树复核，双方都恢复同一配置。这 14 天已包含在五段之内。

旧窗口和新增窗口在时间上交错。各模型对销量和交易记录都按预测起点截断，但选择全局权重时用到了部分较晚窗口的表现。为检查这一影响，我们只在截至 2017 年 6 月 4 日已结束的 {early["window_count_for_weights"]} 个旧窗口上重新选择 V3 权重，再回放 6 月 5 日至 8 月 15 日。合并 RMSLE 从 {early["v2"]:.5f} 降至 {early["v3"]:.5f}，{early["days_won"]}/{early["days"]} 天改善。这项事后检查保留了既有的 V2 方案，覆盖的日期与上表有交集。"""

s2 = f"""## 二、比较相似日期与相似门店

同样的促销数变化可能出现在全网，也可能只出现在一家店。我们从三个角度估计它与销量的关系。

1. 时序注意力网络从同一门店、同一品类最近 42 天中寻找可比记录。四个注意力头中，一个优先参考星期相同的日期。模型也读取比赛提供的 16 天促销安排，判断活动是短暂变化还是连续多天。只有当日该品类有促销时才加入这项预测。
2. LightGBM 比较同一品类在 54 家门店的促销分布，从过去 84 天筛选类似活动。它在 V2 的 76 个特征之外加入 28 个特征，估计扣除门店整体波动后的品类需求。
3. 跨店网络同时处理同一品类当天的 54 家店，学习哪些门店可以相互参考。它还估计有销量的概率和误差尺度，辅助训练。

在 14 个旧窗口上比较 {sel["grid_size"]} 组候选权重。对有促销的样本，V2、时序网络、相似活动树模型和跨店网络分别占 50%、10%、30% 和 10%。没有促销时，时序网络的 10% 归回 V2。所有模型都在对数销量上融合。

此外，我们用已经结束的旧窗口估计 V2 的预测偏差。先拟合全部品类共用的岭回归，再估计各品类的偏差。只有至少两段可用历史时，才加上校正量的一半。校正前将单行偏差限制在 ±0.24 内。"""

s3 = f"""## 三、哪些部分带来了改善

在五个新增窗口，三种新模型各自替换适用范围内的 V2 预测时，合并误差都更高。仅作偏差校正得到 {fresh.half_calibration:.5f}，融合三个模型但不作校正得到 {fresh.no_calibration:.5f}，两者合用得到 {fresh.v3:.5f}。

33 个品类中有 31 个改善。杂货 II、家居厨房 I 和女装对误差下降贡献最大。酒类的 RMSLE 从 0.57991 升至 0.58582，内衣从 0.60395 升至 0.60434。下一步值得单独研究这两个品类的促销与零销量现象。"""

s4 = f"""## 四、提交与核验

提交文件为 `results/submission_v3.csv`。第一天沿用 V2 对异常促销记录的处理。对最近 28 天中有销量不足 20 天的门店，以及当日全店促销数低于 5 的门店，也保留 V2 预测。测试期受保护的记录共 {checks["protected_rows"]:,} 行，包括 8 月 17 日的四家店和 8 月 29 日的一家店。其余 {checks["changed_rows"]:,} 行更新了预测。

我们按日期、门店、品类从原始训练表核对了 {checks["unique_rows"]:,} 行历史销量，去重后共 {checks["unique_days"]} 天。改变预测起点之后的销量、交易记录与相应中间数组，重新生成 20 个起点的时序输入和 320 个预测日的表格特征，结果均未改变。使用保存的权重和 V2 文件重建预测，输出与提交文件逐字节一致。

比赛原始 CSV 沿用前两轮核验的公开副本，来源见仓库的 zero 目录。用 Python 3.12 在仓库根目录运行以下命令，七份比赛 CSV 放入 data 目录。默认流程无需历史缓存，重新生成的文件位于 round3/cache/regenerated_v3.csv。

```bash
python -m pip install -r zero/requirements.txt
python round3/workflow.py
```

使用 `python round3/workflow.py --report` 重新执行报告。使用 `python round3/workflow.py --train` 重训本轮模型、重建五个新增对照并更新结果文件，建议在新的检出目录运行。14 个旧窗口使用仓库中已归档的 V2 预测。"""
links = "[提交 CSV](results/submission_v3.csv) · [Notebook](Zero_v3.ipynb) · [HTML 报告](Zero_v3.html) · [逐窗成绩](results/metrics.csv) · [核验记录](results/verification.json)"
dates_table = (
    "| 新增计分日期 | V2 | V3 | RMSLE 降低值 | 改善天数 |\n|---|---:|---:|---:|---:|\n"
    + periods
)
(folder / "README.md").write_text(
    f"{intro}\n\n{links}\n\n{s1}\n\n{dates_table}\n\n{s2}\n\n{s3}\n\n{s4}" + "\n",
    encoding="utf-8",
)
md = nb.v4.new_markdown_cell
code = nb.v4.new_code_cell
cells = [
    md(intro),
    md(s1),
    code("""from pathlib import Path
import hashlib, json
import pandas as pd
import numpy as np
from IPython.display import display

here = Path('round3') if Path('round3/results').is_dir() else Path('.')
results = here / 'results'
m = pd.read_csv(results/'metrics.csv')
new = m[m.group == 'fresh'].copy()
assert new.days.sum() == 72
daily = pd.read_csv(results/'days.csv').query("group == 'fresh'")
assert daily.date.is_unique
for name in ['v2', 'v3']:
    pooled = np.sqrt(np.average(new[name]**2, weights=new.days))
    np.testing.assert_allclose(pooled, np.sqrt(np.mean(daily[name]**2)))
show = new[['first','last','v2','v3','gain','days_won','days']].copy()
show.columns = ['开始日期','结束日期','V2','V3','误差降低值','改善天数','总天数']
display(show.round(5).reset_index(drop=True))"""),
    code("""import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
from IPython.display import Image
from io import BytesIO
fig, ax = plt.subplots(figsize=(8.8, 2.7))
gains = new.gain.to_numpy()
labels = [start + '  /  ' + end[5:] for start,end in zip(new['first'],new['last'])]
ax.barh(labels, gains, height=.53, color=np.where(gains>0,'#0b7666','#b9532c'))
ax.axvline(0, color='#334155', lw=.8)
for i,v in enumerate(gains):
    ax.text(v + np.sign(v)*.00007, i, f'{v:+.5f}', va='center',
            ha='left' if v>0 else 'right', fontsize=10)
ax.invert_yaxis()
ax.set_xlim(-.0015,.0045)
ax.set_xlabel('RMSLE (V2) − RMSLE (V3)')
ax.spines[:].set_visible(False)
ax.tick_params(axis='both',length=0,pad=6)
ax.grid(axis='x', alpha=.15)
ax.xaxis.set_major_formatter(FuncFormatter(lambda n, _: f'{n:.3f}'))
fig.tight_layout()
buf = BytesIO()
fig.savefig(buf, format='png', dpi=140, bbox_inches='tight')
plt.close(fig)
display(Image(data=buf.getvalue(),width=830))"""),
    md(s2),
    code("""grid = pd.read_csv(results/'grid.csv')
p = json.loads((results/'selection.json').read_text())
assert len(grid) == p['grid_size']
np.testing.assert_allclose(grid.iloc[0,:4], p['weights'])
view = grid.head(3).copy()
view.columns = ['促销时序权重','相似活动权重','跨店权重','偏差校正比例','旧窗口 RMSLE']
display(view.round(6))"""),
    md(s3),
    code("""names = ['v2','memory_promo','analog','peer','half_calibration','no_calibration','v3']
scores = np.sqrt(np.average(new[names]**2, axis=0, weights=new.days))
labels = ['V2','时序网络（适用行）','相似活动树模型（适用行）','跨店网络（适用行）','仅校正 V2','仅融合','V3']
display(pd.DataFrame({'模型': labels, 'RMSLE': scores, '相对 V2 的误差降低值': scores[0]-scores}).round(6))
families = pd.read_csv(results/'families.csv').query("group == 'fresh'")
assert np.isclose(families.mse_contribution.sum(),scores[0]**2-scores[-1]**2)
print('改善的品类数', int((families.mse_contribution>0).sum()))"""),
    md(s4),
    code("""audit = json.loads((results/'verification.json').read_text())
file = results/'submission_v3.csv'
pred = pd.read_csv(file)
assert list(pred)==['id','sales'] and len(pred)==28512 and pred.id.is_unique
assert np.isfinite(pred.sales).all() and pred.sales.ge(0).all()
assert hashlib.sha256(file.read_bytes()).hexdigest()==audit['v3_sha256']
print('文件',file.name,'  行数',len(pred),'  首日变更行数',audit['first_day_changed'])
print('SHA-256',audit['v3_sha256'])
# 需要原始 CSV 和项目依赖。改为 True 可从保存的模型独立重建提交。
RUN_INFERENCE = False
if RUN_INFERENCE:
    import subprocess, sys
    subprocess.run([sys.executable,'round3/workflow.py'],cwd=here.resolve().parent,check=True)"""),
]
book = nb.v4.new_notebook(cells=cells)
NotebookClient(book, timeout=180, kernel_name="python3").execute()
nb.validate(book)
nb.write(book, folder / "Zero_v3.ipynb")
html, _ = HTMLExporter(
    template_name="lab",
    exclude_input=True,
    exclude_input_prompt=True,
    exclude_output_prompt=True,
).from_notebook_node(book)
html = re.sub(r"<script\b[^>]*>.*?</script>", "", html, flags=re.DOTALL | re.IGNORECASE)
html = html.replace("<title>Notebook</title>", "<title>商店销量预测 V3</title>")
html = html.replace(
    "</head>",
    "<style>body{max-width:980px;margin:auto!important;padding:24px;line-height:1.72} h1,h2,h3{color:#075957} th{background:#eef8f6} table{font-size:14px!important} p,li{font-size:16px!important} @media print{body{padding:0} table,img{break-inside:avoid}}</style></head>",
)
(folder / "Zero_v3.html").write_text(html, encoding="utf-8")
print(len(cells), "cells executed")
