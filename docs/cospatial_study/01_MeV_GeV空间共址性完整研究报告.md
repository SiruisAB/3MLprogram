# Constraining the Co-Spatiality of MeV and GeV Prompt Emission in Fermi GRBs ($q \equiv R_{\mathrm{GeV}}/R_{\mathrm{MeV}}$)

**主题：伽马射线暴瞬时辐射中 MeV 与 GeV 光子发射区空间共址性的理论建模、真实 IRF 转发检验与 `worksec` 全样本实证研究（定稿版）**

> [!IMPORTANT]
> **研究边界、审查修复与实时实证完成情况（2026-12-13）**：
> 1. **全套代码审查修复锁定**：基于独立技术审查（`R1`–`R15`，见 [04_审查意见逐条核实与修复对照表.md](./04_审查意见逐条核实与修复对照表.md)），本报告对应脚本 [01_cospatial_theory_and_cases.py](../../cospatial/theory.py)–[06_worksec_real_joint_analysis.py](../../cospatial/real_rsp_joint.py) 已完成全部算法、边界与统计严谨性整改，并在本地回归集（`05_run_regression_tests.py`）全 `7` 项通过。
> 2. **`worksec` 全样本与真实 IRF 转发分析已实测完成**：已直接连线 `worksec`（`100.68.150.1`）运行 `03` 与 `06` 脚本，读取了 **`N=265` 例样本（剔除 3 例官方 BTI 后净样本 `N=262`）** 的真实 GBM TTE、Fermi-LAT `FT1/PHA/RSP` 响应与 `3ML/dynesty` `my_results_*.fits` 联合后验 `SAMPLES` 链，产出逐暴特征总表、Spearman 相关性检验与 9 例干净 `BB+z+LAT` 暴 + `GRB 240905B` 2-bin 的 **真实 `OGIP RSP * EXPOSURE` 转发泊松似然结果**。
> 3. **物理解释严谨性声明**：尽管已完成全样本真实 IRF 转发计算，模型反演仍依赖指定物理前提（如理想化 `G1`/`G2_coll` 薄壳几何、Pe'er+2007 滑行桥梁条件 $\Gamma_{\mathrm{GeV}}=\Gamma_{\mathrm{ph}}$，以及区分“纯 $\gamma\gamma$ 不透明度约束”与“附加相同壳层 DCF 时延因果先验”）。报告已明确区分这两类约束及所有单光子/谱折断简并情况。

---

## 1. 核心物理问题的严格拆解：辐射机制、内外耗散与空间共址

研究 GeV（$>100\text{ MeV}$）与 keV–MeV 瞬时辐射的关系，必须首先避免把三个**物理不等价**的问题混为一谈：

1. **辐射机制同一性**：GeV 与 MeV 是否源自同一辐射过程（例如共同出自同步辐射，或同一电子分布的同步+SSC 双成分）？
2. **喷流内部 vs 外部激波起源**：GeV 光子究竟源于喷流内部耗散（内激波/磁重联），还是早期前向外激波减速区？快速脉冲同步与偏离光滑余辉衰减只能支持“内部耗散”，**不等于“与 MeV 同半径”**。
3. **空间共址性（Co-spatiality）**：即两能段特征发射半径之比
   $$q \equiv \frac{R_{\mathrm{GeV}}}{R_{\mathrm{MeV}}}, \qquad \eta_R \equiv \log_{10} q$$
   是否落在 $q \simeq 1$ 附近？

一旦谱拟合检出显著热光球成分，辐射区便可能呈现多层径向结构：
$$R_0 \xrightarrow{\text{喷流加速}} R_{\mathrm{ph}}\;(R_{\mathrm{MeV,th}}) \xrightarrow{\text{内耗散}} R_{\mathrm{MeV,non\text{-}th}} \xrightarrow{\,q_{\mathrm{nth}} = R_{\mathrm{GeV}}/R_{\mathrm{MeV,non\text{-}th}}\,} R_{\mathrm{GeV}} \longrightarrow R_{\mathrm{dec}}$$

因此必须区分两类半径比：**$q_{\mathrm{th}} = R_{\mathrm{GeV}}/R_{\mathrm{ph}}$**（热光球与 GeV 区的分层比例）与 **$q_{\mathrm{nth}} = R_{\mathrm{GeV}}/R_{\mathrm{MeV,non\text{-}th}}$**（非热主峰与 GeV 区的共址检验核心参数）。

---

## 2. 时域与运动学判据的数学退化：为何强相关不等于同区

设同一相对论壳层沿视线在 $R_{\mathrm{MeV}}$ 发射 MeV 光子，后在 $R_{\mathrm{GeV}} = q R_{\mathrm{MeV}}$ 发射 GeV 光子，体洛伦兹因子按 $\Gamma(R) = \Gamma_{\mathrm{MeV}}(R/R_{\mathrm{MeV}})^\mu$ 演化（$\mu=0$ 自由滑行；$\mu\approx 1/3$ 缓磁加速）：

$$\Delta t_{\mathrm{radial}} = \frac{1+z}{c}\int_{R_{\mathrm{MeV}}}^{q R_{\mathrm{MeV}}} \frac{\mathrm{d}R}{2\Gamma(R)^2} = \begin{cases} \dfrac{(1+z) R_{\mathrm{MeV}}}{2 c \Gamma_0^2}\,(q - 1), & \mu = 0, \\[10pt] \dfrac{(1+z) R_{\mathrm{MeV}}}{2(1-2\mu) c \Gamma_{\mathrm{MeV}}^2}\left(q^{1-2\mu} - 1\right), & \mu \neq \frac{1}{2}. \end{cases} \tag{1}$$

同时，单个均匀壳层脉冲的曲率角展宽（angular spreading）约束满足 $t_{\mathrm{ang}}(R) \simeq \frac{(1+z)R}{2 c \Gamma(R)^2} \lesssim \delta t_{\mathrm{obs}}$。由于存在 $2\Gamma^2$ 的相对论压缩因子，即使脉冲同步至 `50 ms`（Beloborodov 2010 算例：$\Gamma_0=300, z=2$），运动学上仍允许长达 $\Delta R = 8.99377\times 10^{13}\;\mathrm{cm}$ 的径向分离（见图 1a 与 `table1`）；若处于 $\mu=1/3$ 加速流中，相同观测时延内可隐藏的 $\Delta R$ 会进一步放大（需要补充注意：将普通观测 lag 全部直接归因于径向传播滞后仍依赖“同一壳层 + 零内禀谱 lag”假定）。

![运动学时延简并与双区理想化处方对比](./figures/fig1_causality_vs_gamma_opacity.png)

**图 1**：由程序 [01_cospatial_theory_and_cases.py](../../cospatial/theory.py) 计算绘制。**(a)** 恒定 $\Gamma$ 下观测时延 $\Delta t_{\mathrm{obs}}$ 与模型允许径向分离 $\Delta R$ 的关系；**(b)** 两种理想化双区 $\gamma\gamma$ 几何处方对比：`Model G1`（Scotton+2023 Eq. 7 / Hascoët+2012 Eq. 59 半解析薄壳公式）与本文自洽小角准直薄壳积分解 `Model G2_collimated`（注意二者均为简化近似处方，而非 Hascoët+2012 完整含时三维光子场数值辐射转移）。

---

## 3. $\gamma\gamma$ 不透明度近似处方与 Pe'er+2007 光球模型边界

### 3.1 `Model G1` vs 自洽准直薄壳处方 `Model G2_collimated`

在自洽相对论小角伴随变换下，外流发射区 $r = x R_{\mathrm{LE}}$（$x \ge q \ge 1$）处受限于 $\theta_{\mathrm{lab}} \simeq 1/(\Gamma x)$，必须严格满足：
$$1 - \cos\theta'(x) \simeq \frac{2}{1 + x^2} \;\Longleftrightarrow\; 1 - \cos\theta_{\mathrm{lab}}(x) \simeq \frac{1}{2\Gamma^2 x^2} \tag{2}$$

在实验室系沿视线对靶光子高能幂律谱 $\mathrm{d}N/\mathrm{d}E_t \propto E_t^{\beta_{\mathrm{hi}}}$（$\beta_{\mathrm{hi}} < -1.5$）与准确 Breit-Wheeler 截面 $\sigma_{\gamma\gamma}(s)$ 积分（详推见 [02_物理分析与数学推理全过程.md](./02_物理分析与数学推理全过程.md)），得到薄壳窄束近似处的光学深度标度律与两类理想化处方对比（数据见 [table2_model_G1_vs_G2.csv](./table2_model_G1_vs_G2.csv)）：

| 理想化处方名称 | 表达式 / 标度律 | $q=10$ 时 $\Gamma_{\gamma\gamma}(q)/\Gamma_{\gamma\gamma}(1)$ | 物理前提与适用边界 |
|---|---|---:|---|
| **`Model G1`**（Scotton+2023 Eq. 7） | $\left[\dfrac{q(1+q)}{2}\right]^{-1/2}$ | **`0.1348`** | 对应 Hascoët+2012 Eq. (59) 半解析几何处方，可闭式反演 $q_{\mathrm{G1}} = \dfrac{\sqrt{1+8(\Gamma_{\gamma\gamma}(1)/\Gamma_{\mathrm{ind}})^2}-1}{2}$ |
| **`Model G2_collimated`**（自洽小角幂律积分） | $q^{-\frac{1-2\beta_{\mathrm{hi}}}{2(1-\beta_{\mathrm{hi}})}}$ | **`0.1365–0.1450`**（$\beta\in[-2.7,-2.1]$） | 纯径向 $\theta_{\mathrm{lab}}\simeq 1/(\Gamma x)$ 无限延伸幂律薄壳解析/数值积分；与 G1 在 $q=10$ 处约差 `1.2%–7.0%` |

> [!WARNING]
> **严谨边界声明**：`G1` 与 `G2_collimated` 均未实现 Hascoët et al. (2012) 全时空、全方向与有限发射历史数值光子场积分，二者的差异反映的是**不同简化几何处方之间的敏感性**，不应将其当成“已标定的无偏全理论系统误差带”。

### 3.2 `Pe'er+2007` 光球反演的使用条件与 `Lithwick–Sari` 时标标度一致性

1. **光球条件校验（Pe'er et al. 2007）**：式 (5)–(6)（$\mathcal{R} \to \Gamma_{\mathrm{ph}} \to r_{\mathrm{ph}} \to r_0$）仅在经典重子火球假设下成立，且反演滑行分支要求光球位于饱和半径外（$r_{\mathrm{ph}} > r_s \sim \Gamma_{\mathrm{ph}} r_0$）。此外，公式不含 $\delta t_v$ 仅避免代数公式循环，**若要代入 GeV 共址判断，仍需外加物理桥梁假设**：热光球与 GeV 辐射来自同一壳层且中间无剧烈加/减速（$\Gamma_{\mathrm{ph}} = \Gamma_{\mathrm{GeV}}$）。
2. **统一 `Lithwick & Sari (2001)` 时标指数**：对于幂律靶谱 $N(E) \propto E^{\beta_{\mathrm{hi}}}$，由 $\tau_{\gamma\gamma}(E_{\max}) \propto \frac{f_0}{\delta t_v} E_{\max}^{-\beta_{\mathrm{hi}}-1}\Gamma^{2\beta_{\mathrm{hi}}-2} = 1$ 可知，其余参数固定时单区紧凑度下限标度律为：
   $$\Gamma_{\gamma\gamma}(1) \propto \delta t_v^{-\frac{1}{2(1-\beta_{\mathrm{hi}})}} \tag{3}$$
   对 $\beta=-2.2$ 指数为 $-1/6.4$（而非 `-1/4`），并且必须采用与能谱拟合一致的靶光子通量归一化（而非未经换算的总能量光度 $L_{\mathrm{tot}}^{1/4}$ 经验公式）。

![光球模型兼容性平面与尺标对比](./figures/fig2_photosphere_cospatial_map.png)

**图 2**：**(a)** 在 `Model G1` 下由 $(\Gamma_{\gamma\gamma}(1), \Gamma_{\mathrm{ph}})$ 构成的模型兼容性平面，标出从前期表导入的 `GRB 090510` 基准点（$\Gamma_{\min}=500.5$ vs $\Gamma_{\mathrm{ph}}=1558\text{–}1959$）；**(b)** 各物理模型的特征尺度比较（光球模型 $r_{\mathrm{ph}}$ vs 角展宽特征尺度 $R_{\mathrm{ang}} \lesssim 2\Gamma^2 c\delta t_v/(1+z)$ ——注意该尺度并非独立几何测量下限）。

---

## 4. `worksec` 全样本实证检验与重点案例结果（真实 `SAMPLES` + `OGIP RSP`）

### 4.1 全样本时钟对齐、BTI 筛选、时域统计与时间窗偏差（`N=265 -> 262`）

基于 [03_worksec_fullsample_pipeline.py](../../cospatial/fullsample.py) 与 [06_worksec_real_joint_analysis.py](../../cospatial/real_rsp_joint.py) 对 `results_pop_joint_v8_20261114`（`N=265`）及配套 `GBM_data` / `LAT` 数据执行全自动化清洗、时钟校对与特征提取（详表见 [cospatial_clean_sample.csv](./cospatial_clean_sample.csv) 与 [population_empirical_summary.csv](./population_empirical_summary.csv)）：

1. **官方 BTI 隔离与样本漏斗**：全样本 `265` 例中包含 `3` 例已知坏时间区间（BTI）受污染暴（`bn130427324`、`bn221009553`、`bn230812790`），统一标记隔离后得到 **干净无 BTI 样本 `N=262`**。其中：已知光谱红移 `z` 共 `42` 例；通过严格热成分重筛且干净无 BTI 的 `strong_bb_rescreen_clean` 共 `37` 例；同时具备干净 `BB + z` 为 `13` 例，其中兼具非零瞬时 LAT `PHA` 计数的核心样本 **`9` 例**（含 `8` 例 `PSF95` 内有 GeV/百 MeV 光子从而可定义 Lithwick–Sari $\Gamma_{\gamma\gamma}(1)$ 的样本，第 `9` 例 `bn211023546` 因 `PSF95` 内为 `0` 计数而 `PHA ROI` 含 `2` 颗计数，全部 `9` 例均已纳入完整真实 `RSP` 转发检验）。
2. **FT1 时钟契约与严格截窗实测（`R14` 实证验证）**：审计发现 `251` 个原始 FT1 中 `224` 个缺失 `TRIGTIME` 头关键词；按同暴 `GBM TTE TRIGTIME` 基准精确回溯比对，全样本 `265` 例中有 **`32` 例**（净样本 `262` 例中 `31` 例）满足 `|FT1_TSTART - (GBM_TRIGTIME + t0)| > 0.05 s`，甚至包含关键案例 `bn190114873`（`+0.520 s` 偏移）及若干千秒至数万秒偏移文件。经 `GBM_TTE_TRIGTIME_ALIGNED` 对齐与 `[t0, t1)` 严格截窗后，干净样本内共有 `149` 例检出 PSF95 内瞬时 LAT 光子（`n_lat_psf > 0`）、`188` 例有非零瞬时 `PHA` 计数、`114` 例成功完成同窗单幂律 `PHA+RSP C-stat` 拟合；在 GBM 端则获得 **`214` 例可分辨 MVT**（`44` 例因平滑无显变安全标为 `UNRESOLVED_NO_VARIABILITY`，`4` 例无可用探测器）。
3. **瞬时相关性与 DCF 时延（图 5a）**：在满足 GBM 显著脉冲峰值且 `PSF95` 内至少 `8` 颗瞬时 LAT 光子的 **`n=48` 例干净暴** 中，零延迟 Pearson 相关系数 $r_0$ 中位数为 **`+0.2481`**（均值 `+0.2620`，Wilcoxon 检验 $p = 9.03\times 10^{-10}$）；离散相关函数（DCF）峰值时延 $\Delta t_{\mathrm{lag}} = t_{\mathrm{LAT}} - t_{\mathrm{GBM}}$ 中位数为 **`+0.6704 s`**（均值 `+2.0804 s`，`66.7%` 呈现正延迟，Wilcoxon $p = 1.40\times 10^{-3}$）。Spearman 等级相关检出 5 组显著关系（[hierarchical_correlations.csv](./hierarchical_correlations.csv)）：
   - `dcf_lag_s` 与瞬时窗时长 `duration` 正相关（`n=48, rho=+0.4234, p=0.00271`）；
   - `pearson_r0` 与 LAT 计数 `pha_cnts` 正相关（`n=48, rho=+0.4459, p=0.00149`）；
   - `dt_mvt_s` 与 `duration` 正相关（`n=214, rho=+0.2650, p=8.71e-5`）而与热显著性 `dlnZ_v8` 负相关（`n=201, rho=-0.1817, p=0.00982`）。
4. **`R11` 时间窗错配偏差的实证揭露（图 5b）**：若将瞬时 Band 高能斜率 $\beta_{\mathrm{Band}}$ 直接与扩展时间窗表 `merged_grb_fit_results.xlsx`（多延续至 `50–6100 s` 余辉时段）比对，在 `n=25` 例交叉暴中呈现出极端硬化的斜率差中位数 **$\delta\beta \equiv \beta_{\mathrm{Band}} - \Gamma_{\mathrm{LAT}} = \mathbf{-0.5872}$**（`80.0%` 小于零，$p=3.76\times 10^{-4}$）；当强制在同一 `[t0, t1)` 瞬时窗口内用真实 `LAT PHA+RSP` 拟合 $\Gamma_{\mathrm{LAT,prompt}}$ 后（`n=112` 例干净配对），斜率差中位数显着收敛至 **$\delta\beta_{\mathrm{prompt}} = \mathbf{-0.2321}$**（`65.2%` 小于零，$p=2.82\times 10^{-2}$），且 $\delta\beta_{\mathrm{prompt}}$ 随红移 $z$ 呈现正相关趋缓（`n=23, rho=+0.4338, p=0.0386`）。这证明过去文献统计到的“极强 GeV 硬成分偏移”中有相当比例系瞬时窗与早期余辉窗错配造成。

![全样本时延与瞬时vs余辉斜率对比](./figures/fig5_real_population_timing_and_slope.png)

**图 5**：`worksec` 净样本实测统计图（由 `06` 生成）。**(a)** `n=48` 例干净暴零延迟相关 $r_0$ 与 DCF 峰时延 $\Delta t_{\mathrm{lag}}$；**(b)** 同瞬时窗口 `LAT PHA+RSP` 重拟合斜率差（`n=112`, 中位数 `-0.23`）与错配扩展余辉表（`n=25`, 中位数 `-0.59`）对比。

### 4.2 案例 A：`GRB 240905B` (`bn240905186`) 真实 2-Bin 链 + `LAT RSP` 转发检验

详细信息、能谱/残差图及完整 2-bin 论述见 [bn240905186_2bin_results.md](./bn240905186_2bin_results.md) 及图 3a、图 8：
- **`seg1_main`（`0.00–0.50 s`, `LAT expo = 0.463 s`, 实测 `0` 颗计数）**：真实 `0.0-0.5.fits` `SAMPLES` 链经真实 `LAT RSP * EXPOSURE` 前向折叠后，`Band`（$\beta_{\mathrm{med}} = -3.027$）仅预测 `1.30 [0.54, 2.43]` 颗 LAT 计数（`P(0)=27.33%`），与 `0` 计数相容；而 `Band+BB`（$\Delta\ln Z=+13.06, kT=234.9\text{ keV}, f_{\mathrm{BB}}(8\text{–}1000\text{ keV})=0.7840$）若将 $\beta_{\mathrm{med}}=-1.933$ 的非热幂律 **无折断地延续至 `>100 MeV`**，则预测高达 **`52.51 [19.96, 110.55]`** 颗 LAT 计数（`P(0)=1.571e-23`），被零计数观测极端排除！因此 `seg1_main` 的强硬尾在进入百 MeV 能段前必定存在高能滚降/截断或严重不透明抑制。
- **`seg2`（`0.50–1.28 s`, `LAT expo = 0.723 s`, 实测 `8` 颗计数）**：读取真实 `0.5-1.28.fits` 后，`Band`（$\beta_{\mathrm{med}}=-2.389$）与 `Band+BB`（$\beta_{\mathrm{med}}=-2.383, f_{\mathrm{BB}}\approx 0.01\%$）分别预测 **`11.62 [7.54, 16.26]`** 与 **`11.69 [7.56, 16.40]`** 颗计数，与实测 `8` 颗计数吻合。正如 R10 校准说明指出，两段间虽呈现明确的热-非热切换与高能行为演化，但仅凭分 bin 仍不能唯一将其归因为发射半径 $q(t)$ 单调外推。

![GRB 240905B 2-Bin 真实 RSP 校验](./figures/fig8_real_240905b_seg1_rsp_exclusion.png)

### 4.3 案例 B & C：真实 `SAMPLES` 光球检验与 `9` 例 Clean `BB+z+LAT` 暴 `OGIP RSP` 转发似然（图 6–7）

利用 [03_worksec_fullsample_pipeline.py](../../cospatial/fullsample.py) 与 [06_worksec_real_joint_analysis.py](../../cospatial/real_rsp_joint.py) 直接逐行抽取 `my_results_*.fits` 中真实相关后验 `SAMPLES`（完整保留 `kT, F_BB, F_tot, alpha, Ep, beta` 协方差并叠加辐射效率先验 $Y \sim \mathrm{LogU}[2,10]$）：

1. **Pe'er+2007 滑行自洽与 `GRB 090510` 实测值对照（图 6）**：全数 `13` 例干净 `BB+z` 暴均严格满足滑行分支前提 $r_{\mathrm{ph}}/(\Gamma_{\mathrm{ph}} r_0) \in [31.9,\,9311] > 1$（图 6b）。针对 `GRB 090510` (`bn090510016`)：
   - 真实 `SAMPLES` 给出的 Pe'er+2007 洛伦兹因子中位值为 $\Gamma_{\mathrm{ph}} = \mathbf{1731.3}$（`06` 独立子抽样）或 **`1748.8 [1503.8, 1999.7]`**（`03` 全样抽样，$r_{\mathrm{ph}}/r_s \approx 31.9\text{–}33.6$），对应的真实样本自洽 `Lithwick–Sari` 值为 $\Gamma_{\gamma\gamma}(1) = \mathbf{1215.7\;[1172.2,\,1250.9]}$（实测 `PSF E_max = 29.91 GeV`, resolved MVT `8.07 ms`）；
   - 注意将此真实 `SAMPLES` 统计结果与第 `01` 节基准表 `table3` 中的外部导入静态基准对比：静态算例（`500.46 @ 10 ms` 经修正标度 $\delta t_v^{-1/6.4}$ 缩至 `717.17 @ 1 ms`，以及假定静态参考谱算得的 `989.72 / 1418.28`）仅用于验证标度公式代数正确性，真暴推断一切以完整 `SAMPLES` + `RSP` 结果为准。

![真实 SAMPLES 光球校验与尺度检验](./figures/fig6_real_samples_photosphere_vs_gg.png)

2. **`9` 例干净 `BB+z+LAT` 暴 `OGIP RSP` 转发泊松约束矩阵（图 7 & `real_rsp_joint_cospatial_results.csv`）**：
   我们在完整 `LAT PHA` 能道与 `EXPOSURE` 上直接以 Pe'er+2007 后验 $\Gamma_{\mathrm{ph}}$ 驱动 $\exp[-\tau_{\gamma\gamma}(E, q)]$ 进行前向折叠泊松似然分析，**严格分离“纯 RSP 不透明度约束”与“叠加同壳匀速 DCF 时延条件”**：

| `bnname` | $z$ | $\Gamma_{\mathrm{ph}}$ | $\tau_{1\mathrm{GeV}}(q=1)$ | `obs/pred(>100MeV)` | `obs/pred(>1GeV)` | 谱态分类 | **纯 `RSP` $\ln B_{10}$ / `2σ` $q_{\mathrm{LR}}$ (`G1`｜`G2_coll`)** | **附加 `DCF` 时延后 (`with_lag`) `ln B` / $q_{\mathrm{LR}}$** |
|---|---:|---:|---:|---:|---:|---|---|---|
| `bn090510016` | `0.903` | `1731.3` | `0.00228` | `53 / 46.67` | `10 / 4.58` | `LAT_HE_EXCESS` | `+0.095` / `[1.000, inf]`（平顶） | `20.88` / `[23.88, 42.66]`（强条件） |
| `bn091127976` | `0.490` | `101.1` | `105.2` | `2 / 3.97` | `1 / 0.17` | `CONSISTENT_BAND` | **`+3.23` (`+3.24`) / `[1.288, inf]` (`[1.254, inf]`)** | —（无充足 DCF 峰） |
| `bn100728095` | `1.567` | `367.2` | `0.602` | `5 / 16.16` | `0 / 0.26` | `CONSISTENT_BAND` | `-0.153` / `[1.000, inf]`（平顶） | — |
| `bn130518580` | `2.490` | `816.0` | `0.0493` | `12 / 42.86` | `0 / 0.87` | `LAT_DEFICIT` | `-0.265` / `[1.000, 316.2]` | — |
| `bn131231198` | `0.642` | `320.9` | `0.0154` | `5 / 6.71` | `0 / 0.13` | `CONSISTENT_BAND` | `-0.003` / `[1.000, inf]`（平顶） | — |
| `bn141028455` | `2.332` | `545.1` | `0.0939` | `20 / 21.42` | `0 / 0.91` | `CONSISTENT_BAND` | `-0.336` / `[1.000, 316.2]` | `0.34` / `[1.000, 27.65]` |
| `bn180720598` | `0.654` | `346.6` | `0.617` | `22 / 37.41` | `0 / 0.92` | `CONSISTENT_BAND` | `-0.499` / `[1.000, 316.2]` | `0.13` / `[1.000, inf]` |
| `bn190114873` | `0.420` | `440.4` | `0.0903` | `204 / 177.28` | `34 / 20.15` | `LAT_HE_EXCESS` | `+3.40` (`+3.41`) / `[1.155, inf]` (`[1.140, inf]`) | `6.21` / `[64.77, 316.2]`（强条件） |
| `bn211023546` | `0.390` | `97.0` | `101.5` | `2 / 22.87` | `0 / 0.34` | `LAT_DEFICIT` | **`-3.32` (`-3.46`) / `[1.000, 1.340]` (`[1.000, 1.293]`)** | — |

![9 例干净 BB+z+LAT 暴真实 RSP 转发泊松约束](./figures/fig7_real_rsp_poisson_9bursts.png)

**核心物理解读与必须保留的科研边界**：
- **高能超额 / 高 $\Gamma$ 透明类（`bn090510016`、`bn190114873`）**：`bn090510016` 在纯 `RSP` $\gamma\gamma$ 下由于 $\Gamma_{\mathrm{ph}}\approx 1731$ 已使 $1\text{ GeV}$ 完全透明（$\tau_{1\mathrm{GeV}}\sim 2.3\times 10^{-3}$），故**无法单凭吸收排除 `q=1`**；仅当额外假定观测 DCF 时延（`0.261 s`）全来自同一滑行壳层径向传播时才推至 $q \in [23.9, 42.7]$（与外激波较晚启动明显简并）。`bn190114873` 的 $>1\text{ GeV}$ 显著超额（`34` vs `20.15`）导致 `q < 1.15` 被轻微抑制，物理上实际源自已知额外高能 SSC / 早期余辉成分而非单靠外移就能变出更高通量。
- **低 $\Gamma_{\mathrm{ph}}$ 下真实单区光球不透明度张力（`bn091127976`）**：在 Pe'er+2007 给出较低 $\Gamma_{\mathrm{ph}}=101.1$ 时，$\tau_{1\mathrm{GeV}}(q=1)=105.2$；而原始 `FT1` 核查证实该暴在 `t-TSTART=8.613 s`（窗口 `[0.003, 8.704) s` 末端）确有一颗角距仅 **`0.114°`（远小于 `PSF95=0.636°`）、前部转换 `CONV=0`、天顶角 `ZEN=53.76°`** 的 **`1646.1 MeV`** 真实关联光子（PSF 内漫射背景期望仅 `0.0525` 颗）。在 $\Gamma_{\mathrm{GeV}}=\Gamma_{\mathrm{ph}}$ 假设下这直接导出 **$q > 1.29$ (`2σ`, $\ln B_{10}=+3.23$)**；但必须指出 `8.61 s` 临近瞬时尾端，不排除“较高 $\Gamma$ 的次发壳层或早期前向激波已开启”替代“纯半径 $q$ 外推”。
- **低能/高能亏损与内禀折断简并（`bn211023546`、`bn130518580`）**：`bn211023546` 虽在 ROI 边缘（`2.33°` 与 `7.69°`）落入 `2` 颗计数，PSF95 内 `0` 计数，相对无截断预测 `22.87` 颗呈现强压低（`ln B10 = -3.32`），在纯 $\gamma\gamma$ 图像下偏好同区/紧凑 $q \in [1.00, 1.34]$（但与“粒子加速内禀百 MeV 截止”高度简并）；而 `bn130518580` 即使 $q=1$ 时 $\tau_{1\mathrm{GeV}}$ 仅 `0.049` 仍出现 `12 vs 42.86` 亏损，说明其高能抑制不能归因于对产生吸收，而源于内禀能谱软化/截断（部分暴受 `xp=2000 keV` 先验墙影响）。

### 4.4 案例 D：BTI 防线与边界隔离重构

![短暴成分切换与 BTI 堆积对照图](./figures/fig3_short_grb_decoupling_and_bti_control.png)

**图 3**：**(a)** `GRB 240905B` 2-bin 成分演化对比；**(b)** `GRB 230812B` BTI (`0.50–1.70 s`) 内外对比摘要。此外，依据代码审查发现的原边界溢出与小数位舍入漏洞，修订后的 [04_slice_pulses_bti_workflow.py](../../pulse_slicing.py) 已同步部署至 `worksec`，改用预过滤事件、精确 `np.linspace` 窗内分箱与全精度端点判定，并在合成 BTI 边界测试中实现坏区光子零泄漏；全样本流程中 `bn130427324`、`bn221009553`、`bn230812790` 三暴亦已按 BTI 名单隔离输出至洁净子集。

---

## 5. 联合贝叶斯与真实 `OGIP RSP` 转发泊松似然框架

![Case I 合成与 Case II 代理似然演示](./figures/fig4_bayesian_posterior_examples.png)

**图 4**：本地理论基准程序 [02_bayesian_cospatial_inference.py](../../cospatial/bayesian.py) 直接输出的方法论基准图（对应 `table4`），演示强截断 `Case I` 与平顶平台 `Case II` 的先验无关 `q_LR_2sig_min` 及 `ln B10`。

全项目从原型到实证共形成五项可核查的技术闭环：
1. **严格共享 $\Gamma$ 联合边缘化（`R1` 修复）**：在同一实测抽样行 $\Gamma^{(s)}$ 上先相加对数似然再用 `logsumexp` 边缘化，杜绝跨模型 $\Gamma$ 错配导致的伪异区下限。
2. **先验平台识别与似然比诊断（`R7` 落实）**：对似然动态范围接近零的高 $\Gamma$ 透明暴（如 `bn090510016`、`bn100728095`、`bn131231198` 纯 RSP 剖面）自动标注 `prior_dominated = True`，拒绝把 $U(0, 2.5)$ 的中位值 `17.8` 当成半径测量，统一输出先验无关 `q_LR_2sig` 与 Bayes 因子 $\ln B_{10}$。
3. **相关后验链全协方差传入（`R9` 在 `worksec` 落实）**：`03` 与 `06` 均直接遍历每暴 `my_results_*.fits` 真实 `SAMPLES` 表中同一后验采样行的 `(alpha, beta, Ep, K_Band, kT, K_BB)` 并自检 `r_ph / (Gamma r_0) > 1`。
4. **从阈值代理跃迁至真实 `LAT OGIP RSP` 转发泊松似然（`R8` 在 `06` 落实）**：通过纯 `numpy/astromodels` 精确对齐 `3ML OGIPLike`（已验证通道残差相对精度 `0.9999988`），在真实 `RSP * EXPOSURE` 矩阵上逐真实能道计算 $\exp[-\tau_{\gamma\gamma}(E, q)] \cdot N_{\mathrm{Band}}(E)$ 期望计数并与 `PHA` 逐道计数做精确泊松似然积分。
5. **条件时延隔离报告**：明确分别记录纯 $\gamma\gamma$ 转发 `RSP` 结果与附加同壳匀速假设的 `with_lag` 强条件界限。

---

## 6. 竞争科学假说综合判决与核心结论

| 假说 | 物理实质 | 本次 `worksec` 全样本 + 真实 `RSP` 检验实测结论 |
|---|---|---|
| **$H_0$：Co-spatial One-Zone** | MeV 非热与 GeV 均源自同一空间壳层（$q_{\mathrm{nth}} \simeq 1$），包含同区单 Band、同区同步+SSC 与光深局部压低 | 剔除时间窗错配后，同窗 $\delta\beta$ 中位仅 `-0.232`；在 `9` 例干净 `BB+z+LAT` 暴中，**`4/9`（`bn100728`, `bn131231`, `bn141028`, `bn180720`）及透明度下未排除的 `bn090510` 均与纯 `RSP` 下的 $q=1$ 相容**，`bn211023` 更显著倾向低 $q \in [1.00, 1.34]$（与内禀折断简并） |
| **$H_1$：Static Two-Zone** | GeV 显著产于外侧（$q_{\mathrm{nth}} > 1$），通常与外激波或大半径耗散对应 | 纯 `RSP` 下唯一呈现出明确低 $\Gamma_{\mathrm{ph}}$ 光球张力的是 **`bn091127976`**（$q > 1.29$, $\ln B_{10}=+3.23$，`1.65 GeV` 光子紧贴暴源 `0.114°`，仍不排除尾端外激波开启）；此外样本普遍存在 `+0.670 s` DCF 时延（$p=1.40\times 10^{-3}$）且 `bn190114873`/`bn090510016` 若强行同壳运动学归因才会推得 $q \sim 24\text{–}316$ |
| **$H_2$：Radial / Spectral Transition** | 单暴内部辐射成分、光深或发射半径随时间演化切换 | 在 **`GRB 240905B` (`bn240905186`)** 中得到真实 IRF 定量确认：前段 `seg1_main` 若 $\beta=-1.933$ 无折断将超出 `0` 计数达 $P(0)=1.57\times 10^{-23}$，后段 `seg2` 则实测稳定 `8` 颗与 `11.6–11.7` 预测契合 |

**总结论**：Fermi 瞬时暴 **不支持单一的“全样本同区”或“全样本绝对异区”二元论**。真正严谨的观测图像呈现出分群共存：(i) 大量暴的真实瞬时窗 GeV 能谱和计数其实远比错配后表更接近 MeV 延展或同区高光深状态（中位 $\delta\beta = -0.232$）；(ii) 短暴与强高亮暴中普遍存在瞬时内禀谱折断/截断与向早期外激波或次发区（如 `bn091127976` 尾端 `1.65 GeV` 光子、`bn190114873` $>1\text{ GeV}$ 超额、`bn240905B` 前后段切换）的动态演进。

---

## 参考文献

1. Ackermann, M., et al. 2011, ApJ, 729, 114 (`arXiv:1101.2082`)
2. Tang, Q.-W., Wang, X.-Y., & Liu, R.-Y. 2017, ApJ, 844, 56 (`arXiv:1706.06092`)
3. Yassine, M., et al. 2017, A&A, 606, A93 (`arXiv:1705.03384`)
4. Castignani, G., et al. 2014, A&A, 565, A60 (`arXiv:1403.1199`)
5. Macera, S., et al. 2025, A&A, 700, A88 (`arXiv:2501.10507`)
6. Beloborodov, A. M. 2010, MNRAS, 407, 1033
7. Hascoët, R., Daigne, F., Mochkovitch, R., & Vennin, V. 2012, MNRAS, 421, 525 (`arXiv:1107.5737`)
8. Zou, Y.-C., Fan, Y.-Z., & Piran, T. 2011, ApJL, 726, L2 (`arXiv:1008.2253`)
9. Scotton, L., et al. 2023, ApJ, 956, 101 (`arXiv:2309.01308`)
10. Ajello, M., et al. 2019, ApJ, 878, 52 (`arXiv:1906.11403`)
11. Pe'er, A., et al. 2007, ApJL, 664, L1 (`arXiv:astro-ph/0703734`)
12. Lithwick, Y., & Sari, R. 2001, ApJ, 555, 540 (`arXiv:astro-ph/0011508`)
