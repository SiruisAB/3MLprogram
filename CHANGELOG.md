# 修改记录 / CHANGELOG

## 2026-12-14 — GBM 选能与本底检查

- GBM 拟合与诊断重绘统一为 NaI 8–30、40–900 keV，BGO 250–30000 keV。保留 CSPEC 自动定阶和 TTE 提取源谱；旧结果重绘不会重拟合，比较时请注意选能变化。
- 活动能道出现非有限值、负本底/误差、有计数却零本底或正本底零误差时，当前时间片标记为失败并记录探测器、时间和能道。请复核背景窗和多项式阶数后重跑；不自动删道或降阶。

## 2026-12-13 — GRB 230812B 基准审计缺陷与科学先验/交叉定标全面修复

**工程与开箱可用性修复**：
- `gbm_selector.py` + `gbm_detector_selection.py`：随仓库内联探测器几何选择模块并做相对导入回退，移除外部隐藏依赖；
- `lat_extended_three_ml.py`：将 `GtBurst.dataHandling` 与 `threeML` 延后至运行期导入，无 Fermitools 环境也可导入并与核心数学单测协同工作；
- `pulse_slicing.py`：兼容按 `grb_name`（如 `GRB230812B/`）或 `bnname` 查找 `run_metadata.json`，并支持目录表/`special_bursts.yaml` 回退与 `--meta-file`/`--background-interval` 参数；修复被 BTI 截断壁误标为伪峰的问题；
- `gbm_download.py`：新增 HEASARC HTTPS 下载（`--protocol auto|https|ftp`，默认 HTTPS 优先回退 FTPS），统一兼容 `GBMcatolog.xls`/`GBMcatalog.xls` 路径；
- `config.py` / `session.py` / `pipeline.py`：环境变量可配路径（`GRB_DATA_DIR`/`GRB_RESULT_ROOT`/`GRB_CATALOG_XLS`）；补全 `run_overrides_from_config()` 漏透传 `model_fit_timeout_s` 及 `effective_area_*`；补齐 `--models`、`--model-timeout-s`、`--effective-area-correction`、`--dry-run`、`--check-env`、`--show-config` 并同步 `说明文档.md`；
- `gbm_core.py`：多分段写 `gbm_tte_{det}_{tag}.pha` 防覆写；已从 `h5` 还原多项式时跳过冗余 TTE 本底重拟合。

**物理先验、交叉定标、统计告警与 BTI 可视化修复（经 GRB 230812B `bn230812790` 实测验证）**：
- `modelbuild.py`：`Band.xp` 先验从 `(100, 2000)` 放宽至 `(10, 5000)` keV（`gbm+lat` 扩展至 `(10, 10000)` keV）；修正 `band+bb+pl` 黑体 `K` 先验为 `Log_uniform_prior(1e-9, 1e1)`；
- `gbm_core.py` + `project.py` + `bayesian_fit.py`：多探测器默认开启非参考探测器 `use_effective_area_correction(0.8, 1.2, use_gaussian_prior=True, mu=1.0, sigma=0.05)`（最高净计数 NaI 固定 1.0），并在 `discrete_spectr` 与逐样本 `fBB` 中过滤 `GRB.spectrum.*` 以隔离 `cons_*` 扰动；
- `project.py` + `bayesian_fit.py`：拆分采样超时与后处理宽限期（采样完成后 `Propagating errors`/绘图不再被误杀）；摘要新增 `DIC`、`dic_anomaly`、`boundary_warnings`（已解包 `astromodels.Parameter.value`）与 `effective_area_factors`；
- `lightcurves.py`：主流程光变曲线扣除官方 BTI 区域内的浅绿底色并复用斜线灰底标注 `BTI excluded`，分段字母避让面板右上角图例框。

## 2026-11-18 — FBB/fBB 改为后验样本估计（修复 fBB>1 伪影）

**改动文件**：`grb_project/bayesian_fit.py`（备份：`bayesian_fit.py.bak_fbb_posterior_20261118`）

**问题**：summary 里 `FBB(erg/cm2/s)` 旧实现是在"逐参数边际中位点"（`bs.restore_median_fit()` 后写入 FITS 的 K_2/kT_2）上手工积分 Blackbody；而 `FTot(erg/cm2/s)` 来自 3ML `get_flux`，即**后验样本通量分布的中位数**（`threeML/io/calculate_flux.py`：`best_fit = samples.median`）。两处口径不一致：

1. BB/Band 强简并后验里，边际中位点可偏离后验脊线，FBB(该点) 可大于 FTot(样本中位) → fBB>1 伪影。实测：bn171011810 (gbm 2.59 / joint 1.33)、bn220228438 (1.35/1.25)、bn200803149 (1.21)、bn160314929 (1.02)。
2. 查验中还发现：病态双峰后验下 `restore_median_fit` 的记录点可以落在非脊线角落（bn171011810 joint：VALUE K_1=1.2e-9、xc=29 keV，而后验样本中位 K_1≈0.007、xc≈3100 keV，差 5 个量级）——旧口径的 FBB 在这类事件上完全失真。

**修复**（管线，`bayesian_fit.py`）：
- `FBB(erg/cm2/s)` = **后验 BB 通量中位数**（与 FTot 同法同点集）。利用 BB 通量对 K 的线性性 flux(K,kT)=K·Φ(kT)，Φ(kT)=∫_{emin}^{emax} E·BB(K=1,kT)dE 以 log 网格预计算插值（模块级缓存按 (emin,emax) 键）；
- 新增 `FBB_q16(erg/cm2/s)`、`FBB_q84(erg/cm2/s)` 分位列；
- 新增 **`fBB` 列 = 逐样本 BB_i/Total_i 的中位数**（≤3000 固定种子子样本；BB_i 与 Total_i 用同一批样本、同一积分网格，**点式保证 BB_i≤Total_i，杜绝 fBB>1**）。下游一律用此列，不要再做 FBB/FTot 相除；
- 样本不可用时退回旧口径（记录点积分），打 warning；
- 能段与 FTot 严格一致：emin=8 keV，emax=1e8 keV（gbm+lat）或 3e4 keV（gbm）。

**实现备注**：FITS `ANALYSIS_RESULTS` 表**每参数一行**，`field("SAMPLES")` 直接给出 len=n_par 的数组（第 i 个元素 = 第 i 个参数的样本序列）；且 VALUE 列 ≠ 样本边际中位数（`restore_median_fit` 的语义），后处理时不要用 VALUE 校验 SAMPLES。

**历史数据迁移**：`~/lee/gbmtest/recompute_fbb_v8.py` 离线重算 v8 群体两批全部 BB 模型拟合（读 FITS SAMPLES，不重跑拟合；逐样本 Total_i 用重建的 Band+Blackbody / Cutoff_powerlaw+Blackbody 复合模型积分），备份原 merged CSV 为 `*_merged.pre_fbbfix.bak`，就地更新 `FBB` 并新增 `FBB_q16/q84`、`fBB` 列。

**验证结果**（joint/gbm 两批 515+517 个 BB 拟合，中位 15,766 样本）：
- fBB>1：4 → **0**（max = 1.000，点式封顶）；原 fBB>1 四例现状：bn160314929 → 0.9995（BB 主导拟合，Band 成分可忽略，物理自洽）、其余三例回到 1 以下；
- **strong 候选（真实 BB 检出）新旧 FBB 相对差中位仅 1.6%**（IQR −7.2%~+1.0%）——新估计量对真实检出与旧口径一致，巨大相对变化只发生在简并事件（旧口径在记录点上 BB≈0，系统性低估弱 BB 贡献）；
- Q2 发生率（ΔlnZ>5 + kT 可用 + K2 非退化 + fBB≥1.2%）：joint/band 23.7%（不变）、gbm/band 18.9%→18.1%、joint/comp 35.1%→34.4%、gbm/comp 35.0%→34.2%、双基线同时判强 21.3%→20.9%——结论稳健，仅边界事件进出；
- fBB 分布（joint band+bb，n=253）：中位 1.36%，p84 22.4%。

查验全过程见 `~/lee/gbmtest/p0_v8/FBB_verification.md`。

## 2026-11-15 — gbm_core 硬编码分 bin 段仅在自适应模式下生效

**改动文件**：`grb_project/gbm_core.py`（备份：`gbm_core.py.bak_special_bins_20261115`）

**问题**：`_build_time_bins_list` 中 bn231129799（5 bin：0.1-1-3-4.5-6.2-8.5）与 bn250313607（两 block 共 9 bin）的分段被硬编码，无视 `fixed_num_time_bins` 参数，导致群体统一 1-bin 批次中这两个暴仍按旧分段跑（special yaml 删除 time_segments 也无效）。

**修复**：两处硬编码分支加 `and fixed_num_time_bins is None` 条件——显式指定固定 bin 数时走通用逻辑（catalog t90 窗口单 bin）；自适应模式（fixed_num_time_bins=None）保持旧硬编码行为；论文线的特殊分段运行走 special yaml 的 time_segments 路径（project.py 分支，不经此函数），不受影响。

**验证**：群体 v8 批 1-bin 重跑 4 个特殊暴（bn231129799/bn250313607/bn240825662/bn240118075，双模式），全部单 bin 完成；断言 269×1076 通过。

## 2026-11-21 — P2 零分布标定完成：ΔlnZ>5 硬阈值在亮端 FPR 12%，strong 重筛 48/60

- null 样本：975 个 ΔlnZ 模拟（40 个分层事件 × 20–180 sims；真谱 = 各事件 v8 band 拟合参数；管线同源插件 get_simulated_dataset；band/band+bb 同先验重拟合）
- 全局零分布中位 −0.30，但重右尾（skew=18.2）：99% 分位 +31.3
- **分层失效**：faint 99%=+4.4 / mid +0.9 / **bright +81.7；ΔlnZ>5 经验 FPR 全局 2.89%、亮端 12%**
- 机理：band 先验截断 + 高计数 → 先验不对称系统性偏移（bn101123952 null 中位 +38.8 案例）与 kT=1 MeV 角解
- **strong 重筛（判据 ΔlnZ > max(5, 逐事件/最近亮度 null q99)）：48/60 幸存**；剔除 12 个含病态 bn101123952；全部名暴幸存（BOAT 3376、090323 937、130504978 458、190114C 104、231129C 17.8 勉强过线）
- 更新 Q2：strong 48/253=19.0%；叠加 kT 贴界筛 → 物理干净 41/253=16.2%
- 明细：p2_v8/null_dlnz_sims.csv、p0_v8/strong_rescreen_null_v2.csv、p0_v8/P2_null_report.md

## 2026-11-23 SN/ULGRB 热成分研究（S2–S5）完成

- 样本：12 个 SN/ULGRB 目标（7 个新拟合 + 5 个 v8 HL-SN 升格）vs 248 匹配对照
- 新拟合：bn200826187 / bn130925173（显式窗 100-500s）/ bn160625945（188-641s）/ bn121027038（20-160s）/ bn090618353 / bn130215063 / bn140606133，统一 1 bin、4 模型、timeout 1800s（results_sn_20261122/）
- 零分布（p4_sn_null/, p4_sn_null_b/）：6 事件完成 10–20 sims；bn130925173 sims 全失败（先验贴界，排除）；bn160625945 null 中位 +361 vs 真实 +400 → 非强
- 新增脚本：s4_null_sn.py / s4b_null_sn.py（S4_TARGETS/S4_OUT_CSV 环境变量分片并行）、s5_stageA_controls.py、s5_stageB_stats.py、build_truth_from_stage.py
- 结果：strong 6/12；HL-SN 6/7（Fisher OR=27.8, p=3e-4）；聚合 OR=4.6–5.6, p=0.008–0.014；报告见桌面 GRB统计分析/SN_超长暴热成分研究报告.md
