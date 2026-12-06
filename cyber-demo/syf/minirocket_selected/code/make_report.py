import os
for k in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']:os.environ.setdefault(k,'1')
import json,html,base64,sys
from pathlib import Path
import numpy as np,pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parents[1]
plt.rcParams['font.family']='Noto Sans CJK JP';plt.rcParams['axes.unicode_minus']=False
MEANINGS={'lin_acc_x':'x 轴线性加速度','lin_acc_y':'y 轴线性加速度','lin_acc_z':'z 轴线性加速度','lin_acc_mag':'线性加速度模长','gyro_x':'x 轴角速度','gyro_y':'y 轴角速度','gyro_z':'z 轴角速度','gyro_mag':'角速度模长','angle_rel_x':'x 轴相对姿态角','angle_rel_y':'y 轴相对姿态角','angle_rel_z':'z 轴相对姿态角','axis_proj':'主运动方向投影','jerk_x':'x 轴 jerk','jerk_y':'y 轴 jerk','jerk_z':'z 轴 jerk','jerk_mag':'jerk 模长','gyro_rate_x':'x 轴角加速度','gyro_rate_y':'y 轴角加速度','gyro_rate_z':'z 轴角加速度','gyro_rate_mag':'角加速度模长'}

def main():
 m=json.loads((ROOT/'results/metrics.json').read_text());sel=m['selected'];rank=pd.read_csv(ROOT/'results/single_channel_ranking.csv');trials=pd.read_csv(ROOT/'results/all_channel_trials.csv');greedy=pd.read_csv(ROOT/'results/greedy_path.csv')
 names=[json.loads(c)[0] for c in rank.channels];rec=np.array([json.loads(c) for c in rank.per_class_recall]);selection=[]
 for c in sel['channels']:
  row=rank.iloc[names.index(c)];selection.append({'channel':c,'meaning':MEANINGS[c],'single_channel_cv3_accuracy':row.cv_accuracy,'single_channel_cv3_macro_f1':row.cv_macro_f1})
 pd.DataFrame(selection).to_csv(ROOT/'results/selected_input_channels.csv',index=False,encoding='utf-8-sig')
 fig,ax=plt.subplots(figsize=(10,8));ax.barh(names,rank.cv_accuracy*100,color=['#0e9a77' if n in sel['channels'] else '#4079ac' for n in names]);ax.invert_yaxis();ax.set_xlim(0,100);ax.set_xlabel('单通道 MiniRocket：分组 3 折验证准确率（%）');ax.set_title('20 条候选信号的区分度：按宏平均 F1 排序，绿色为最终保留通道')
 for i,v in enumerate(rank.cv_accuracy*100):ax.text(v+1,i,f'{v:.1f}',va='center',fontsize=9)
 fig.tight_layout();fig.savefig(ROOT/'charts/single_channel_ranking.png',dpi=150);plt.close(fig)
 fig,ax=plt.subplots(figsize=(12,10));im=ax.imshow(rec,vmin=0,vmax=1,cmap='YlGnBu',aspect='auto');ax.set_xticks(range(10),range(1,11));ax.set_yticks(range(len(names)),names);ax.set_xlabel('真实手势 MovementId');ax.set_title('每条信号对不同手势的识别能力：开发集分组验证召回率')
 for i in range(len(names)):
  for j in range(10):ax.text(j,i,f'{rec[i,j]:.0%}',ha='center',va='center',fontsize=7,color='white' if rec[i,j]>.6 else '#18334d')
 fig.colorbar(im,ax=ax,fraction=.03);fig.tight_layout();fig.savefig(ROOT/'charts/channel_class_recall.png',dpi=150);plt.close(fig)
 cm=np.array(m['confusion_matrix']);fig,ax=plt.subplots(figsize=(8,7));ax.imshow(cm,cmap='Blues');ax.set_xticks(range(10),range(1,11));ax.set_yticks(range(10),range(1,11));ax.set_xlabel('预测 MovementId');ax.set_ylabel('真实 MovementId');ax.set_title(f"选定通道的单个 MiniRocket：对照留出集 {m['test_accuracy']:.2%}")
 for i in range(10):
  for j in range(10):ax.text(j,i,str(cm[i,j]),ha='center',va='center',fontsize=9,color='white' if cm[i,j]>cm.max()*.5 else '#243447')
 fig.tight_layout();fig.savefig(ROOT/'charts/confusion_matrix.png',dpi=160);plt.close(fig)
 def table(headers,rows):return '<table><tr>'+''.join('<th>'+html.escape(str(h))+'</th>' for h in headers)+'</tr>'+''.join('<tr>'+''.join('<td>'+html.escape(str(v))+'</td>' for v in row)+'</tr>' for row in rows)+'</table>'
 selected_table=table(['选定输入信号','含义','单独使用时的 3 折准确率'],[(r['channel'],r['meaning'],f"{r['single_channel_cv3_accuracy']:.2%}") for r in selection])
 rankings=table(['输入信号','含义','3 折准确率','宏平均 F1'],[(n,MEANINGS[n],f'{r.cv_accuracy:.2%}',f'{r.cv_macro_f1:.4f}') for n,(_,r) in zip(names,rank.iterrows())])
 greedy_table=table(['通道数','输入通道','3 折准确率','宏平均 F1'],[(r.n_channels,', '.join(json.loads(r.channels)),f'{r.cv_accuracy:.2%}',f'{r.cv_macro_f1:.4f}') for _,r in greedy.iterrows()])
 conf=pd.read_csv(ROOT/'results/finalists_5fold.csv');conf_table=table(['输入通道','5 折准确率 ± 标准差','宏平均 F1','alpha'],[(', '.join(json.loads(r.channels)),f'{r.cv_accuracy:.2%} ± {r.cv_std:.2%}',f'{r.cv_macro_f1:.4f}',r.alpha) for _,r in conf.iterrows()])
 cr=m['classification_report'];cls_table=table(['MovementId','样本数','精确率','召回率','F1'],[(c,int(cr[str(c)]['support']),f"{cr[str(c)]['precision']:.2%}",f"{cr[str(c)]['recall']:.2%}",f"{cr[str(c)]['f1-score']:.4f}") for c in range(1,11)])
 def img(name):return '<img src="data:image/png;base64,'+base64.b64encode((ROOT/'charts'/name).read_bytes()).decode()+'">'
 content=f'''<h1>单个 MiniRocket：少量输入信号筛选与训练</h1>
<p>从 20 条物理时序信号中选定 <b>{len(sel['channels'])} 条输入</b>，最终只有 <b>一个 MiniRocket 变换器 + 一个岭分类头</b>，没有模型投票、多个 MiniRocket 拼接或全特征输入。</p>
<div class="result">对照留出集准确率 <strong>{m['test_accuracy']:.2%}</strong>（{m['test_correct']}/{m['n_test']}），宏平均 F1 <strong>{m['test_macro_f1']:.4f}</strong></div>
<h2>最终选了哪些特征</h2>{selected_table}
<p>这里的“特征”是有明确时间顺序的物理信号通道，每条原始窗口有 400 点。最终模型读取上述通道及两个辅助掩码；掩码只用于定位有效活动范围，不作为分类信号。MiniRocket 内部仍产生 {sel['num_features']} 个 PPV 编码，这是算法自身的变换维度，不是把全部 CSV 特征送入模型。</p>
<h2>每条信号的区分能力不同</h2>{img('single_channel_ranking.png')}{rankings}
<p>单通道比较使用相同的 2016 维 MiniRocket 编码预算和同一组开发集分组验证折。每条通道都在 alpha=10、100、1000 中按宏平均 F1 选岭分类头的正则化强度。排名是特定预处理与模型预算下的实际分类表现，并非该物理量的理论区分上限。</p>
{img('channel_class_recall.png')}
<p>热力图进一步展示：同一条信号对不同手势的召回率会有差别。候选池包含整体宏平均 F1 排名前 8 的通道，以及在单个类别召回率上最强的通道；这样可补入对某些手势特别有效的信号。没有仅凭肉眼看图删去信号。</p>
<h2>互补筛选过程</h2>{greedy_table}
<p>从最佳单通道开始，每一步分别尝试加入候选池里的一个通道，按 3 折宏平均 F1 选择最互补的一条，最多保留 4 条。如果增加通道的宏平均 F1 不足 0.003，就停止继续扩展。上表包含已尝试的路径终点，全部候选组合的成绩在 all_channel_trials.csv。贪心筛选不保证找到所有通道子集中的全局最优解。</p>
<h2>用完整 MiniRocket 复核少量候选</h2>{conf_table}
<p>取筛选路径中表现最好的至多 3 个组合，用 9996 维 MiniRocket 编码做另一套 5 折分组复核。在距最佳宏平均 F1 不超过 1 个百分点的组合中，优先选择通道数最少的方案。最终 alpha={sel['alpha']:g}，输入通道数 {len(sel['channels'])}。这个选择在本轮查看对照留出集分数之前写入 frozen_selection.json。</p>
<h2>数据划分与结果含义</h2>
<p>实际 CSV 共 {m['n_samples']} 行、10 类；20 条时序信号来自加速度、角速度、相对姿态角、模长、投影、jerk、角加速度。排除 MovementId、行号和窗口模式等记录字段，不将无时间顺序的全局统计表按列当作时间序列。所有 CSV 的 MovementId 行序已核对。</p>
<p>按相邻同类别连续段构造 {m['n_proxy_groups']} 个代理组，沿用上一轮的 {m['n_dev']} 条开发集和 {m['n_test']} 条对照留出集。所有通道筛选、组合筛选、alpha 选择都只使用开发集分组验证。MiniRocket 的偏置分位数和标准化器仅拟合各折训练部分，未先对全数据拟合变换。</p>
<p><b>这份留出集已在上一轮使用，本轮结果是同一批数据上的对照评估，并非新采集的独立验证。</b> 没有 subject_id、session_id 或 source_gesture_id，因此代理连续段不能保证隔离真实采集批次或同源动作。选通道后的 5 折成绩也参与了方案选择，不能视为完全无选择偏差的最终泛化估计。</p>
<p>选定组合的 5 折验证准确率为 {sel['cv5_accuracy']:.2%} ± {sel['cv5_std']:.2%}；完整开发集训练准确率为 {m['development_train_accuracy']:.2%}，仍可能过拟合。下一次应使用新采集批次及真实采集 ID 验证。</p>
<h2>留出集逐类表现</h2>{img('confusion_matrix.png')}{cls_table}
<h2>实现与预处理</h2>
<p>使用作者仓库的原版 <a href="https://github.com/angus924/minirocket/blob/main/code/minirocket_multivariate.py">minirocket_multivariate.py</a>，源码未修改；来源 URL、源码 SHA-256 和依赖版本在 implementation_provenance.json，GPL-3.0 许可证一并提供。固定 84 种长度 9、权重为 −1 和 2 的卷积模板，配置不同膨胀率，从各训练折估计偏置并计算 PPV，再用单个岭分类头预测。它与上一轮自定义随机卷积编码是两种实现。</p>
<p>每行窗口先根据 loss_mask 和 active_mask 确定有效活动段的起止，保留起止之间的轨迹，插值为 128 点；每条输入通道按本窗口 RMS 归一化，保持符号及波形。该预处理降低幅度信息，因此本次排名只对该预处理口径成立。原窗口单位及清洗、去噪、去重力方法需与训练数据一致。</p>
<h2>推理速度与交付</h2>
<p>当前 CPU 环境，单线程预热后，单条窗口从上述预处理、MiniRocket 编码到分类的中位耗时为 <b>{m['single_window_preprocess_transform_predict_median_ms']:.3f} ms</b>，P95 为 {m['single_window_preprocess_transform_predict_p95_ms']:.3f} ms（50 条留出窗口）。不包含采集 2 秒信号、原始去噪/去重力、CSV 读写或模型加载。首次启动会触发 Numba 编译，需先 warmup；首次编译耗时不在此统计内。</p>
<p>models/minirocket.joblib 是唯一部署模型：评估结束后使用全部 {m['n_samples']} 条样本重新拟合。本报告的留出分数属于只用开发集训练的评估阶段，不能再用全数据重训模型在同一批数据上的准确率宣称新的独立评估。代码与 README 提供 CSV 和单窗口预测接口；原始 CSV 不重复打包。</p>'''
 page='<!DOCTYPE html><html lang="zh-CN"><meta charset="utf-8"><title>MiniRocket 特征筛选报告</title><style>body{max-width:1080px;margin:40px auto;padding:0 28px;font:16px/1.8 system-ui,sans-serif;color:#20364c;background:#fafcfe}h1,h2{color:#143e61}h2{margin-top:38px;border-bottom:1px solid #d6e2ed}table{border-collapse:collapse;display:block;overflow:auto;background:white;font-size:14px}th,td{border:1px solid #d6e0ea;padding:8px 12px;white-space:nowrap}th{background:#edf3fa}img{width:100%;max-width:950px;display:block;margin:28px auto}.result{background:#e5f5ef;padding:20px;border-radius:12px;font-size:21px}strong,b{color:#0b6d53}</style>'+content+'</html>'
 (ROOT/'report.html').write_text(page)
 summary=f"选定 {len(sel['channels'])} 条通道：{', '.join(sel['channels'])}。\n单个 MiniRocket + Ridge(alpha={sel['alpha']:g})，编码维度 {sel['num_features']}。\n分组5折：{sel['cv5_accuracy']:.2%} ± {sel['cv5_std']:.2%}；同一留出集对照：{m['test_accuracy']:.2%} ({m['test_correct']}/{m['n_test']})。\n宏平均F1：{m['test_macro_f1']:.4f}；单条预热后中位：{m['single_window_preprocess_transform_predict_median_ms']:.3f} ms。\n详见 report.html 和 results/。\n"
 (ROOT/'RESULTS.txt').write_text(summary);print(summary)
if __name__=='__main__':main()
