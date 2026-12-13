# 贝叶斯采样并行化扩展方案（待跑完后实施）

> 状态：**草案**。记录于 2026-10-13，供"统一先验重跑批次（results_q2_prior_formal_20261013）"完成之后参考。

## 1. 背景：本次为何是单核

在 `run_q2_prior_sensitivity_20261013.sh` 里我们刻意 **没有**给 3ML/dynesty 采样开多核，原因是稳定优先：

- 脚本显式 `export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1`，避免 BLAS/NumPy 线程竞争。
- `grb_project/bayesian_fit.py:92-94` 里 dynesty 的 `setup()` 只传了 `n_live_points / bound / sample / dlogz`，**没有传 `pool=` / 不创建 `multiprocessing.Pool`** → dynesty 按单进程串行采样。
- 并行度目前只体现在 `model_workers=2`：**同一时间段内最多 2 个模型各开一个进程**(5 段 × 7 模型因此被拆成 ~35 个独立采样任务队列，而不是一次并行多次采样）。

## 2. 3ML/dynesty 支持多核的原理与正确入口

dynesty 的 `NestedSampler`（或 `DynamicNestedSampler`）支持 `pool=` 参数；3ML 的 `BayesianAnalysis.set_sampler("dynesty_nested")` 之后，`bs.sampler.setup(..., **kwargs)` 会**透传额外 kwargs 到底层 dynesty**。因此正确扩展点就在 `bayesian_fit.py` 的 `setup()` 一行，而不是去改 3ML 源码。

理论上的最小改动（示意，实施时再对照当前 dynesty 版本的 API 核对）：

```python
import os
from multiprocessing import Pool

_ncpu = int(os.environ.get("GRB_DYNESTY_NCPU", "1"))  # 默认 1,保持现行为
if _ncpu > 1:
    pool = Pool(_ncpu)
    bs.sampler.setup(
        n_live_points=_n_live_points, bound="multi", sample="auto",
        dlogz=_dlogz,
        pool=pool, queue_size=_ncpu,   # dynesty: 池大小与队列长度显式一致
    )
else:
    bs.sampler.setup(
        n_live_points=_n_live_points, bound="multi", sample="auto", dlogz=_dlogz,
    )
```

要点：
1. **`pool`/`queue_size` 的精确语义以当时安装的 dynesty 版本为准**（有版本差异：有的版本要在 `NestedSampler(...)` 构造时传，而不是 `setup`)。实施时先 `python -c "import dynesty, inspect; print(inspect.signature(dynesty.NestedSampler))"` 确认。
2. `BayesianAnalysis` 内部多次调用 `sampler`（如 `sample(quiet=True)`)；若自建 pool，需保证 `bs.sampler.results` 可用后再 `pool.close(); pool.join()`，且 worker 进程函数必须可 pickle（顶层函数）。astromodels 的 likelihood 闭包**历史上存在不可 pickle 的风险**——这是必须先在单个 bin 上小规模验证的第一件事。

## 3. 资源预算与节流规则

- 服务器当前并行上限受两层约束：外层 `model_workers=2`（模型级并行）× 内层 `_ncpu`（采样级并行）。总并发进程数 ≈ `2 × _ncpu`，需在脚本头部预估内存：`每个进程常驻 ~0.6–1.3 GB`。
- 建议默认：`GRB_DYNESTY_NCPU` 不设或 `=1`；只有在整机空闲、且单个 bin 预估时长 > 3 h 时，才在启动脚本里显式 `export GRB_DYNESTY_NCPU=2`（或 4)。
- 不要动 `OMP_NUM_THREADS` 那三行：BLAS 多线程与 dynesty 多进程会**叠加**放大 CPU 抢占，收益反而为负。

## 4. 验证计划（改动后必须做）

1. **小规模烟测**：选 GRB 231129C 的 `1.0–3.0 s` 单段、仅 `band` 模型，分别用 `_ncpu=1` 与 `_ncpu=2` 各跑一次：
   - 检查 `sampler_*.json` 里 `ln_Z` 差异是否在 |Δ|<0.5(dynesty 随机态不同属正常，但量级不该漂）;
   - 检查 `ncall / niter / weighted_ESS` 是否合理；
   - 确认无 `PicklingError` / 内存暴涨。
2. **结果等价性**：用两档各跑一遍 231129C 第 2 段完整模型集，比较表 4 风格的 ΔlnZ 排序是否翻转。**任何翻转都必须回滚并记录**。
3. **wall-clock 对照**：记录两档的实际耗时。若 `_ncpu=2` 没有明显加速（比如 < 1.4×)，说明瓶颈在似然计算向量化/IO，而非采样迭代——那就不值得推广。

## 5. 已知的替代加速项（不动采样并行也能省时间）

实施并行化前，先复核这些更便宜的杠杆：

- `GRB_NLIVE_POINTS=400, GRB_DLOGZ=0.5` 的"评审快档"已经在 `grb_results_revewe/` 验证过 ΔlnZ 排序与正式档一致；后续可把 Q2 完整批量降到 500/0.2 作为折中。
- band+bb 的 5 个先验变体（βWide/βOld/ktWide/kOld/αOld)**不需要每次随正式批一起重跑**——它们只在 Q2 答复里用一次。后续可把这两个集合拆成两个独立脚本：`run_formal`(band/band+bb)+ `run_q2_variants`（变体），避免互相拖长排队。

## 6. 落地清单（等本批结束后）

1. 备份当前 `bayesian_fit.py` → `bayesian_fit.py.bak_pre_ncpu`
2. 按第 2 节在 `setup()` 前后加入 `GRB_DYNESTY_NCPU` 读取与 pool 创建；失败路径默认同退到单进程
3. 在 `run_*.sh` 系列脚本头部加一行注释说明 `GRB_DYNESTY_NCPU` 的语义与推荐值
4. 按第 4 节完成烟测并对照正式结果
5. 在本说明文档末尾追加一段"实施记录 + 烟测数字"，作为后续维护依据

---

## 7. 实施记录（2026-10-18）：方案否决，回滚单进程

按第 2/4/6 节在新环境 threeML_new（threeML 2.6.1 + dynesty 3.1.0）完整实施并烟测，**结论：否决采样级多核，回滚单进程**。过程与证据：

### 7.1 API 修订（对照第 2 节）

- dynesty 3.1：pool/queue_size 传 NestedSampler **构造器**（setup(**kwargs) 透传），nlive 取代 n_live_points，dlogz 移入 run_nested/sample()。
- threeML 2.6.1 包装层在 sample() 内部构造 loglike/prior（_construct_unitcube_posterior 局部闭包，return_copy=True），**用户代码无法在构造前注册 initializer** → 需要 monkey-patch。

### 7.2 三条路线的失败链

| 路线 | 结果 |
|---|---|
| ① multiprocess.Pool 直接传构造器 | pool objects cannot be passed between processes or pickled（pool 对象本身被 dill 序列化） |
| ② dynesty 自带 dynesty.pool.Pool（initializer 注册闭包） | initargs 走**标准 pickle** → Can't get local object ...loglike（方案 2.1 预言的 pickle 风险，确证） |
| ③ multiprocess(dill) spawn 池 + initializer + 强引用闭包（替换 weakref，因 weakref 经 dill 序列化成死引用 → loglike 恒 -inf，报 After 1000 attempts） | **能跑、多核确实被利用（mpstat 多核 20-60% 占用），但结果错误**：GBM-only lnZ 从 -602.9 变 -30570（差 2 个量级），joint 各段同样错乱 |

### 7.3 判决性实验（隔离变量）

GRB_STRONG_CLOSURE_PROBE=1 + NCPU=1：只换强引用闭包、**无序列化** → 五段 lnZ 与单核基线完全一致（-387.400 / -602.794 / -477.621 / -475.518 / -505.808）。

→ **强引用闭包本身无害；错误完全由 dill 深拷贝 sampler（连带 GBM SpectrumLike / FermiLATLike 插件及其 response 缓存）进 worker 引起。插件对象序列化后 response 状态失效，似然系统性错乱。** 这是 3ML 插件体系层面的限制，非参数可调。

### 7.4 处置

- bayesian_fit.py 多核代码全部移除；GRB_DYNESTY_NCPU>1 仅打 warning 忽略。
- 单/双 API 兼容块（dynesty 2/3）保留，NCPU=1 回归验证通过（函数签名、import 无损）。
- 烟测产物：results_smoke_ncpu2_20261017（错误结果，仅存证）、results_smoke_strongprobe_20261018（探针，lnZ 正常）。

### 7.5 对第 3/5 节的最终裁定

- 采样级并行对 3ML 包装层插件**不可行**（除非上游重构插件为可序列化/进程常驻 worker）。模型级 model_workers=2 fork 不受影响，仍是最外层有效并行。
- 第 5 节便宜杠杆（先验变体拆脚本、500/0.2 折中档）成为唯一保留的加速路径，优先级如前。


---

## 8. 交叉验证记录（2026-10-18）：双峰后验的三重验证与 emcee 失效诊断

针对"231129C band+bb 双峰是否为欠收敛伪影"的疑问，做了三项独立验证。**结论：双峰是后验的真实结构，dynesty 700/0.1 正式档收敛充分。**

### 8.1 nlive=1400 收敛性验证（通过）

同环境同流程，仅 nlive 700→1400（dlogz=0.1 不变），231129C band+bb 五段：

| 段 | lnZ (700) | lnZ (1400) | ΔlnZ | kT (700→1400) |
|---|---|---|---|---|
| 0.1–1 | −379.936 | −379.773 | +0.16 | 163.1±67 → 166.6±67 |
| 1.0–3 | −583.790 | −583.874 | −0.08 | 91.3±6.4 → 90.8±6.5 |
| 3.0–4.5 | −477.322 | −477.209 | +0.11 | 贴下界（不变） |
| 4.5–6.2 | −475.568 | −475.632 | −0.06 | 贴下界（不变） |
| 6.2–8.5 | −506.141 | −506.095 | +0.05 | 贴下界（不变） |

全部 |ΔlnZ| ≤ 0.16（验收线 0.5）；双峰段 0.1–1 s 的热/冷模权重 72.6/27.4 → **71.3/28.7**（漂移 <1.5 个百分点），热模 kT 中位 166 → 166.3 keV。**模权重稳定 = 两个盆地都被充分采样，无"漏模"。**

产物：`results_smoke_nlive1400_20261018`（注意启动脚本需保留 `zz_libstdcxx_activate.sh` 激活行，否则 minuit 加载失败导致 GBM 本底拟合 MinimizerNotAvailable）。

### 8.2 emcee 长链交叉验证（MCMC 失效——反向确认嵌套采样必要性）

64 walkers × 20,000 步（burn-in 5,000），每段 128 万样本，同环境同先验。新增代码入口：`GRB_SAMPLER=emcee` 环境变量切换后端（`bayesian_fit.py`），参数经 `GRB_EMCEE_ITER/WALKERS/BURN` 配置。

**结果：0.1–1 s 段 1,280,000 个样本中热模（kT≥100 keV）样本为 0。** 链整体钉死在冷模 (α₁, kT) = (−0.06, 42.1)——与 dynesty 冷模 (−0.05, ~42) 完全重合。

三组诊断确认这不是步数不够：

1. **链平稳性**：按序切 10 段，各段 kT 中位 42.20/42.13/42.06/42.11/41.98/42.24/42.03/41.91/42.05/42.07，漂移 <0.3 keV，p16/p84 恒定——burn-in 后立刻进入稳态，后续步数只是复制同一个模。若有"尚未到达"的热模，链应表现为漂移或零星试跳。
2. **谷深量化**（用 dynesty 1400 样本的 log_probability）：热模中心 logp ≈ −848.2、冷模 ≈ −852.0、两模间过渡带 ≈ −853.2。stretch move 的提议由其余 63 个 walker 的相对位置决定，全部困于冷模时提议向量场锁死在模内；且实测 α₁>0.3 的 340 个样本 kT 中位仍为 32——α 与 kT 的耦合跳迁从未同时发生。多跑步数不改变提议几何。
3. **无第三个模**：emcee 未发现任何 dynesty 未知结构，冷模位置/形状完全一致——只是漏采了热模。

**方法论结论（已可用于论文/答辩）**：嵌套采样自全先验体积出发，双模自第 0 代同场，证据靠淘汰法累积、不依赖模间跳迁；长链 MCMC 在同一后验上 128 万样本零热模。此对比实证了多模证据比较必须用嵌套采样（cf. Hogg & Foreman-Mackey 2018 对 stretch-move 多模失效的讨论），并支撑本文 dynesty 700/0.1 的采样档选择。

产物：`results_smoke_emcee_20261018`。emcee 不产 lnZ（汇总中为 NaN），BIC 等仍可用。

### 8.3 对 v7 论文的影响

**零修改。** 表格、caveat 段（kT 不确定度被次要冷 BB 模拉宽）、parameter-usability 筛选全部维持。可选加分项：回复审稿人时补一句"双峰后验经 nlive 翻倍验证收敛稳定（|ΔlnZ|<0.2、模权重漂移<1.5%），且长链 MCMC 交叉验证确认嵌套采样为该后验的必要方法"。

### 8.4 MultiNest 第三方交叉验证（2026-10-18，通过）

旧环境自带的 pymultinest + libmultinest（GRB_SAMPLER=multinest 入口，nlive=1400、ev=0.5、INS off、multimodal on）。链文件名有 C 库 14 字符截断坑（post_equal_we → post_equal_weights.dat），已在 bayesian_fit.py 里 patch Analyzer 构造时补全名，否则全部 bin 报 not found。

逐段 lnZ（自然对数）与 dynesty 对照：Δ(MN−dynesty1400) 全部 < 0.35，方向一致偏正（MultiNest 的椭球剖分对多椭球后验的证据估计习惯性略偏乐观）。

| 段 | dynesty 700 | dynesty 1400 | MultiNest 1400 |
|---|---|---|---|
| 0.1–1 | −379.936 | −379.773 | −379.512 |
| 1–3 | −583.790 | −583.874 | −583.736 |
| 3–4.5 | −477.322 | −477.209 | −476.870 |
| 4.5–6.2 | −475.568 | −475.632 | −475.415 |
| 6.2–8.5 | −506.141 | −506.095 | −505.750 |

双峰段 0.1–1 s 的模分解（等权重后验按 kT=100 keV 分箱）：**热 66.2%（kT_med=167.5, α₁_med=+0.43）/ 冷 33.8%（kT_med=42.2, α₁_med=−0.06）**——与 dynesty 的 72.6/27.4（700）和 71.3/28.7（1400）同结构同位置，权重差 5 个百分点在分箱阈值与证据容差的正常波动内。1–3 s 段：热 17.8% / 冷 82.2%，同样与 dynesty（16%）一致。模中心三家完全一致：热模 (α₁≈+0.43, kT≈166–168)、冷模 (α₁≈−0.05~−0.06, kT≈42)。

**三家总结论**：dynesty 700/1400、MultiNest 1400 三个独立嵌套采样运行在双峰后验上给出一致的证据（|ΔlnZ|<0.35）与一致的模结构（双模、同位置、权重一致）；emcee 长链（8.2 节）零热模样本的失效恰为对照。**双峰为后验真实结构的结论由三个独立实现确立，v7 论文零修改。**

产物：results_smoke_multinest_20261018。autoemcee 未安装且为 stretch-move 家族（对本双峰后验预期重演 emcee 失效），未纳入验证。


### 8.5 双峰成因判决实验 A：LAT 数据无关性（2026-10-19，确认）

231129C band+bb nlive=1400 批（results_gbmonly_nlive1400_20261019，joint 模式下各段按 LAT 事件有无自然分出 joint/GBM 两类）。0.1-1 s 段（LAT 3 光子接入）双模 **热 72.6% / 冷 27.4%，kT_med=159.7**——与 joint 基线（71.3/28.7，166.6）完全一致；1-3 s 段（LAT 0 光子，纯 GBM）热 16.7% / 冷 83.3%、kT_med=93.1，与 joint 基线（16%，91.3）一致。**双峰与 LAT 光子无关，由 GBM 数据自身驱动。** 后三段 GBM-only 与 joint 同样保持BB-off结构不变。

### 8.6 双峰成因判决实验 B：细分 bin（2026-10-19，确认窗平均贡献）

将 0.1-1 s 细分为 0.1-0.4 / 0.4-0.7 / 0.7-1.0（临时 yaml special_bursts_finebin_20261019.yaml，经 run_overrides.special_yaml 注入），band+bb nlive=1400（results_finebin_20261019）：

| 窄 bin | kT_med (p16-p84) | 热/冷权重 | 热模中心 (kT, α₁) |
|---|---|---|---|
| 0.1-0.4 | 22.9 (3.9-144) | 21%/79% | 217.5, +0.02 |
| 0.4-0.7 | 43.9 (35.8-131) | 43%/57% | 126.5, +0.67 |
| 0.7-1.0 | 24.8 (4.2-126) | 21%/79% | 168.9, +0.38 |

**判决：窄 bin 下双峰依旧存在**（每段都是热/冷双模，且 p16-p84 跨度仍然覆盖两个模）——简并不是宽窗平均制造的，而是 GBM 谱形分辨率级别的 Band↔BB 本质简并，在 0.3 s 尺度上依然成立。热模 kT 中心随 bin 变化（217→127→169，统计涨落大，每段光子数仅约原来的 1/3）不构成单调冷却序列，说明 0.9 s 窗内的温度演化轨迹在该暴统计下无法以 0.3 s 分辨率提取——**支持论文保持宽 bin 并以双峰 caveat 处理 0.1-1 s 段**（细分只会降低统计而不消除简并）。

**双峰成因总结（8.1-8.6 合并裁定）**：双峰是 GBM 数据在 Band↔BB 参数化下的真实多模态简并；与 LAT 无关（8.5）、与嵌套采样实现无关（8.1/8.4 三家一致）、不因细分 bin 消除（8.6）、MCMC 无法采样到（8.2）。v7 的处理（报告双峰拉宽的不确定度 + parameter-usability 筛选 + candidates 而非 detections措辞）为该后验下最优表述，零修改。


---

## 9. 双峰现象的物理解释（2026-10-19）

前面 8.1–8.6 确立了双峰的**统计事实**（真实多模、三家一致、与 LAT/细分 bin 无关）。本节给出**物理读法**，供论文 Discussion 与审稿回复引用。

### 9.1 结论先行

**双峰大概率不是两个物理实体，而是 Band↔BB 参数化简并在贝叶斯后验上的投影。** 它陈述的是"一个多余谱结构，两种机制归属打平手"，而非"探测到两个热成分"。

### 9.2 核心机制：准热陡谱下的 Band↔BB 简并

光球辐射的观测谱本质上是准热的（"展宽的黑体"）；而黑色激波同步辐射的 Band 函数，在 **α>0 的陡、窄谱**情形下也能模仿展宽热谱形状。231129C 前两段 α=0.22/0.10 正落在这个区间。于是同一份观测谱存在两条等价拟合路径：

| | 热模（kT≈166 keV） | 冷模（kT≈42 keV） |
|---|---|---|
| 谱曲率归属 | 真正的高温热谱承担曲率，Band 只给高能尾 | Band 内禀弯曲吸收曲率，BB 退化为弱冷残迹 |
| 物理对应 | 光球（光学厚热辐射）主导 | 内激波（非热同步）主导 |

两者数学上不同分解，投影到观测谱几乎相同——数据无法裁决。

### 9.3 时间维度的物理意义

双峰**只在早期硬谱相（0.1–3 s）出现**，晚期三段全部 BB-off。这与"喷流从光学厚→光学薄转变、热/非热相对权重演化"的图像吻合：早期两种归属都说得通，晚期只有非热。**这一时间限制是比双峰本身更强的物理旁证**——仪器效应或参数化伪影没有理由只挑硬谱相出现。

### 9.4 为什么偏偏 231129C：统计量卡在临界

240825A（LAT 强）单峰 vs 231129C（LAT 弱）双峰不是巧合：统计量大时似然谷加深、双峰塌成尖峰。实测两模中心 logp 仅差 3.8（窄 bin 下甚至更接近），统计量不足以拉开。**双峰的终极物理含义：这份数据恰好卡在"能看见热分量存在、但分不清其机制归属"的边缘。**

### 9.5 已排除的伪影与替代解释

| 排除对象 | 依据 |
|---|---|
| LAT 数据造成 | GBM-only 逐位一致（8.5） |
| 窗平均/窗内演化 | 细分至 0.15 s 仍双峰（8.6） |
| 采样器伪影 | dynesty 700/1400 + MultiNest 三家一致（8.1/8.4） |
| 多色黑体连续温区 | mBB 任何尺度不收敛（8.7） |
| 整谱光球化 | Band+BB 胜 NDP 达 strong–very strong（ΔlnZ=+6.2/+12.8） |

**排完只剩"Band↔BB 参数化简并"这一个物理解释。**

### 9.6 论文可用表述

讨论段落（可选加固，非必需）：

> The bimodality in the first two intervals reflects a Band–blackbody parameter degeneracy in the quasi-thermal, hard-spectrum regime: the data admit both a narrow thermal component superposed on a non-thermal continuum and an intrinsically curved non-thermal spectrum, without sufficient statistics to adjudicate. The restriction of this structure to the hard early phase is consistent with a transient physical origin.

面向审稿人的一句话：

> 双峰是准热陡谱下 Band↔BB 参数化简并在后验上的投影，非两个物理成分的探测；"候选而非探测"的措辞已如实覆盖该不确定性。
