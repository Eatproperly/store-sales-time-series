"""Generate a Chinese Markdown report and an executed notebook with a self-contained HTML view."""

from pathlib import Path
import json
import re
import nbformat as nb
import pandas as pd
from nbclient import NotebookClient
from nbconvert import HTMLExporter

here = Path("round2")
out = here / "results"
summary = pd.read_csv(out / "summary.csv").set_index("group")
metrics = pd.read_csv(out / "metrics.csv")
v = json.loads((out / "verification.json").read_text())
s = summary.loc["hold"]


def table_row(k, caption):
    v = summary.loc[k]
    return f"| {caption} | {v.old:.5f} | {v.v2:.5f} | {v.improvement_pct:+.2f}% | {int(v.days_won)}/{int(v.windows) * 16} |"


table = "\n".join(
    table_row(k, t)
    for k, t in [
        ("dev", "9 个旧窗口，混合配置"),
        ("hold", "5 个新增窗口，抽样对照"),
        ("full", "5 月 2–17 日，完整配置"),
        ("followup", "1 月 16–31 日，追加完整复核"),
    ]
    if k in summary.index
)
sections = [
    f"""# Project Zero 第二轮实验

门店销量预测 · 厄瓜多尔 · 54 家门店 × 33 个品类 × 16 天

第一版提交的 Kaggle 分数为 0.41543，由提交者反馈，文件已核对。第二版尚无线上分数。每个历史窗口都预测接下来 16 天，按所有行合并计算 RMSLE，数值越低越好。

## 一、五个新增窗口的结果

新旧模型采用相同的抽样对照配置时，新版在 5 个窗口均取得较低的 RMSLE。合并误差从 {s.old:.5f} 降至 {s.v2:.5f}，降低 {s.improvement_pct:.2f}%。逐日比较，80 天中有 {int(s.days_won)} 天改善。平均绝对误差从 {s.old_mae:.2f} 降至 {s.v2_mae:.2f}。

| 历史回测范围 | 第一版 | 第二版 | RMSLE 降幅 | 改善天数 |
|---|---:|---:|---:|---:|
{table}

五窗对比中，双方共用的第一版模型把最重的 B3 换成 125 棵树的抽样对照，其余模块保持原来的训练方式。完整配置恢复了 600 棵树及原有训练起点。5 月窗口在开始前选定。1 月窗口因抽样对照改善最多而追加复核，存在选择偏差。两者与五窗日期重合，均单独列出。旧窗口中有 5 个使用完整配置，4 个使用抽样配置。

新增窗口没有参与权重选择。各次拟合均截断在相应起点，评估采用历史回放。不同窗口间有先后交错，选权时用到了部分较晚时段的表现。测试期异常修正的效果要靠真实提交来判断。""",
    """## 二、测试首日的异常

2017 年 8 月 16 日的促销总数达到 30,539，超过历史单日最大值 26,861。更反常的是，18 个品类在全部 54 家店都有促销，历史最多为 11 个。学校及办公用品单日促销总数为 734，历史最高 160。当天园艺和学校用品的预测对这项输入尤其敏感。

逐品类取各门店促销数的最小值，再加总。若该值超过近 112 天最高值与 90 两者中较大者的 1.5 倍，并且至少 12 个品类在所有门店同时促销，就检查各品类的促销下限。对下限异常偏高的品类，用该店前两周与未来排期内相同星期的促销数中位数替换。前瞻信息仅来自题目提供的 16 天排期。具体阈值根据本次观测确定，实际出现全国大促时可能会压低预测。

此规则在 14 个回测窗口的原始数据里都没有触发，正式测试期触发了 8 月 16 日一天，调整 616 个促销输入。第一版与新版之间的平方对数预测差异约 94% 集中在首日。该比例描述两个模型预测相差多少，无法据此判断谁更接近真实销量。

为检验这条规则，我们冻结最早窗口训练的网络，在各历史窗口首日把促销数抬至至少为各品类近 56 天历史记录的第 99 百分位数，同时保持销量标签不变。14 个首日的合并 RMSLE 由 0.38297 升至 0.42760，修正后回到 0.38993。模拟只检验输入受干扰的情形，无法排除真实大促。""",
    """## 三、模型如何利用促销和客流信息

对同一品类，各店同时增加促销与某一家店单独增加促销，可能反映不同的需求变化。第二版提取 76 个特征，比较同店同星期的常态、同时期其他门店的变化、相似店铺的促销偏差以及活动持续时间。每条预测先估计近期对数销量水平和星期效应，再学习实际销量相对这一基准的偏差。

神经网络以单家门店一天的 33 个品类为一组。每个品类通过共享网络编码，汇总后的门店表示再送回各品类，用于预测销量偏差和正销量概率。历史交易笔数相对过去 56 天的变化作为辅助学习目标，预测时不读取未来交易。训练使用 CPU，随机种子 71，每次抽取 64 个门店日，更新 850 步。树模型用 Huber 损失和定期更新的 7 个训练截点。另以每家店每个品类单独拟合的岭回归作对照。

对最近 28 天中有销量的天数少于 14 天的门店，三个新模型都回退到第一版。全局权重与分品类权重在 9 个旧窗口上逐窗留出比较。全局方案得分 0.40264，分品类方案 0.40291。最终从 286 组候选中固定第一版 40%、新网络 30%、新树 30%、岭回归 0%，在 log(1+销量) 上融合。

在五个新增抽样窗口，新树单独使用的合并 RMSLE 为 0.41252，略优于融合的 0.41306。为保持检验口径，仍保留提前确定的配比。酒类、冷冻食品和学校用品贡献了较多改善。家用电器误差略升，33 个品类中有 32 个在这组窗口改善。""",
    """## 四、提交和复现

主文件 submission_v2.csv 同时使用新版模型和首日促销修正。对照文件 submission_day1.csv 使用第一版权重，仅替换首日预测，其中 648 行数值改变，后 15 天保持原值。比较第一版与对照版，可单独观察首日修正的影响。两份文件均无线上评分。

用原始 CSV 对齐了 14 个互不重叠的窗口，共 399,168 条销量标签。核验覆盖 45 次未来销量、交易笔数和相关中间数据的扰动。另从已保存的模型重新生成两个文件，按测试集 ID 和提交模板逐行比较。完整配置复核不额外增加样本数。

原始七份 CSV 采用与第一版相同的比赛数据公开副本，来源及校验记录见仓库 zero 目录。使用 Python 3.12，在仓库根目录安装 zero/requirements.txt 中的依赖并将比赛数据放入 data/。保留仓库中的第一版模型与进阶版压缩包，后者含原版 B3 权重。默认命令只重建预测并写入 round2/cache。完整重训建议在新检出的研究分支执行，部分历史对照直接读取此前归档的预测记录。

```bash
python -m pip install -r zero/requirements.txt
python round2/workflow.py
python round2/workflow.py --train
```""",
]
links = "[主预测](results/submission_v2.csv) · [首日对照](results/submission_day1.csv) · [Notebook](Zero_v2.ipynb) · [HTML](Zero_v2.html) · [逐窗指标](results/metrics.csv) · [核验记录](results/verification.json)"
(here / "README.md").write_text(
    ("\n\n".join(sections) + "\n").replace("## 一、", links + "\n\n## 一、"),
    encoding="utf-8",
)
md = nb.v4.new_markdown_cell
code = nb.v4.new_code_cell
cells = [
    md(sections[0]),
    code("""from pathlib import Path
import pandas as pd
import numpy as np
import json
from IPython.display import display, HTML
root=Path('round2') if Path('round2/results').exists() else Path('.')
r=root/'results'
scores=pd.read_csv(r/'metrics.csv')
hold=scores.loc[scores.group.eq('hold')].sort_values('first')
assert len(hold)==5
display(hold[['first','last','old','blend','won_days']].rename(columns={'first':'首日','last':'末日','old':'第一版','blend':'第二版','won_days':'改善天数'}).round(5))"""),
    code("""# Dots are placed on one common RMSLE scale. No truncated bar lengths.
import io
from matplotlib.figure import Figure
from IPython.display import Image
fig=Figure(figsize=(8.6,3.6),layout='constrained')
ax=fig.subplots()
for i,row in enumerate(hold.itertuples()):
    ax.plot([row.old,row.blend],[i,i],lw=3,c='#b9c9cd',zorder=1)
    for name,val,c,delta,align in [('V1',row.old,'#a84a21',9,'left'),('V2',row.blend,'#00736c',-9,'right')]:
        ax.scatter(val,i,color=c,s=70,label=name if i==0 else None,zorder=2)
        ax.annotate(f'{val:.4f}',(val,i),xytext=(delta,0),textcoords='offset points',ha=align,va='center',color=c,fontsize=10)
ax.set_yticks(range(5),hold['first'])
ax.set_ylim(4.6,-.75)
ax.set_xlim(.367,.462)
ax.set_xlabel('16-day RMSLE   /   lower is better')
ax.set_title('Additional validation windows   ·   sampled control',loc='left',pad=14)
ax.legend(ncol=2,frameon=False,bbox_to_anchor=(1,1.18),loc='upper right')
ax.grid(axis='x',alpha=.2)
ax.spines[['left','top','right']].set_visible(False)
stream=io.BytesIO()
fig.savefig(stream,format='png',dpi=145)
display(Image(data=stream.getvalue()))"""),
    md(sections[1]),
    code("""tests=pd.read_csv(r/'stress.csv')
print('模拟压力测试的首日 RMSLE')
print(np.sqrt(tests[['clean','corrupt','repaired']].pow(2).mean()).round(5))
compare=pd.read_csv(r/'test_changes.csv')
table=compare.pivot(index='family',columns='candidate',values='first')
display(table.loc[['LAWN AND GARDEN','SCHOOL AND OFFICE SUPPLIES','LINGERIE','BEAUTY'],['v1','v1_day1','v2']].rename(columns={'v1':'第一版首日预测合计','v1_day1':'首日对照','v2':'第二版首日预测合计'}).round(1))"""),
    md(sections[2]),
]
net = (here / "learn.py").read_text().split("class Market")[1].split("def dataset")[0]
cells.append(
    code(
        "import torch\nfrom torch import nn\nclass Market"
        + net
        + "\nprint('网络参数量',sum(x.numel() for x in Market(76).parameters()))"
    )
)
cells.append(
    code("""grid=pd.read_csv(r/'grid.csv')
assert len(grid)==286
display(grid.head(5).round(6))
errors=pd.read_csv(r/'family_errors.csv').query("group=='hold'").groupby('family')[['previous_mse','v2_mse']].mean()
print('误差下降的品类数',int((errors.v2_mse < errors.previous_mse).sum()))""")
)
cells.extend(
    [
        md(sections[3]),
        code("""check=json.loads((r/'verification.json').read_text())
import hashlib
for k in ['v2','day1']:
    path=r/f'submission_{k}.csv'
    p=pd.read_csv(path)
    assert hashlib.sha256(path.read_bytes()).hexdigest()==check[k]['sha256']
    assert len(p)==28512 and list(p)==['id','sales'] and p.id.is_unique
    assert np.isfinite(p.sales).all() and p.sales.ge(0).all()
    print(path.name,len(p),'行，校验通过')
print('主文件预测前五行')
display(pd.read_csv(r/'submission_v2.csv').head())"""),
        code("""# 在仓库中打开此 Notebook 时可按需启用。
RUN_INFERENCE=False
if RUN_INFERENCE:
    import subprocess,sys
    subprocess.run([sys.executable,'round2/workflow.py'],cwd=root.resolve().parent,check=True)"""),
    ]
)
book = nb.v4.new_notebook(cells=cells)
NotebookClient(book, timeout=180, kernel_name="python3").execute()
nb.validate(book)
nb.write(book, here / "Zero_v2.ipynb")
html, _ = HTMLExporter(
    template_name="lab",
    exclude_input=True,
    exclude_input_prompt=True,
    exclude_output_prompt=True,
).from_notebook_node(book)
html = re.sub(r"<script\b[^>]*>.*?</script>", "", html, flags=re.S | re.I)
html = html.replace(
    "<title>Notebook</title>", "<title>Project Zero · 第二轮实验</title>"
)
html = html.replace(
    "</head>",
    "<style>body{max-width:980px;margin:auto!important;padding:24px;line-height:1.7} h1,h2,h3{color:#075957} th{background:#ebf6f6} table{font-size:14px!important} p,li{font-size:16px!important} @media print{body{padding:0} table,img{break-inside:avoid}}</style></head>",
)
(here / "Zero_v2.html").write_text(html, encoding="utf-8")
print(len(cells), "cells executed")
