# GRB 241105A：GBM 瞬时辐射与 EP-FXT 晚期余辉

这是**单暴、分阶段、可选**的 CLI。不是把相隔数天的观测拼成一条同时能谱。固定 `bn241105671`、T0 = 2024-11-05 16:06:04.657898 UTC、z = 2.681；三期 ObsID 作为字符串保留前导零。默认 GBM、LAT、Web 工作台不引入 FXTSoft 依赖。HEASoft/FXTSoft 及 CALDB 不随仓库分发。

## 运行顺序

安装项目（仓库根目录 `python -m pip install -e '.[science]'`）。同一 `--root` 可以在不同科学环境间共享。每个已完成阶段的目录不覆盖；改变筛选或标定时用新目录重跑，原始压缩包可复用。命令示例使用 Bash：

```bash
ROOT="$PWD/results_ep241105a"
python -m grb_project ep-fxt prepare --root "$ROOT" --cache "$PWD/ep_cache"
# 另一路：需 threeML、astromodels、dynesty，已有 GBM 文件可跳过下载
python -m grb_project download-gbm --bnname bn241105671 --protocol https --save-dir "$PWD/gbm"
python -m grb_project ep-fxt prompt --root "$ROOT" --gbm-dir "$PWD/gbm"
```

- `prepare` 使用 [NHEPSDC 公开门户](https://www.nhepsdc.cn/resource/astro/epfxt/EPFXT) 的三条已核实 ObsID 直接下载，缓存 `<obsid>.tar.gz`（共约 438 MB）。校验 SHA-256，保留 Level 1、`fxt/hk` 和辅助文件，不重复创建 ObsID 目录。换版导致哈希不一致时应人工核查差异，不自动信任新包。
- `prepare/counts.json` 仅供检查：归档 0.5–10 keV，40″ 圆 / 90–210″ 环，未做额外筛选、坏像元或响应校正。三期原始 A+B 源区/背景计数应为 **61/119、45/284、24/224**。局部单侧条件二项检验假设背景均匀、固定孔径、无试验数修正。不是通量、正式探测或堆积结论。`field_100s.csv` 按每段 GTI 分箱，末箱使用实际有效时长。`regions.png` 显示六个孔径及附近点源，图像颜色截断只供目检。
- `prompt` 仅在自己的输出目录内创建单暴目录表和 YAML。背景窗 −50 至 −10 s、110 至 160 s，需结合实际光变核查。按 Dimple et al. 表 4 使用 `[-0.256,1.280]`、`[1.280,64.961]` 和全程，后者与前两段**不独立**。沿用探测器选择、有效面积修正与模型超时策略。三模型 Band/CPL/PL 各自保留证据，不以硬编码选首行。任一失败或探测器缺失则停止汇总，查看 `prompt/summary_results.csv`，不要以低采样测试作为论文结果。
- `Eiso.npz` 使用每个模型的联合后验，评估项目实际谱形，积分观测系 `[1,10000]/(1+z)` keV，乘时长与 `4πD_L²/(1+z)`；平直 ΛCDM (70, 0.3)。这是包含低能外推的模型量，尤其 PL 不宜作为可靠的宽带峰值模型。`Ep_z_keV_conditional` 只统计有物理峰的样本，同时给出比例；数组为 16/50/84 分位数。

## 重处理、审查和拟合

在 Linux 的同一 shell 按本机安装说明初始化 **HEASoft（含 XSELECT/GRPPHA/PyXspec）、FXTSoft v2.0 和匹配的 CALDB v2.0**。检查 `HEADAS`、`CALDB`、`CALDBCONFIG`、`CALDBALIAS`，使用独立可写 PFILES 和无空格的工作路径。`python -c 'import xspec'` 应成功。不要安装同名非 HEASoft 包。

```bash
python -m grb_project ep-fxt reduce --root "$ROOT"
cp "$ROOT/reduce/review.json" "$ROOT/decisions.json"
# 逐模块检查后编辑 decisions.json，见下文。未批准会停止。
python -m grb_project ep-fxt spectra --root "$ROOT" --review "$ROOT/decisions.json"
# 检查全部 grade.png、PSF、背景、PHA、响应及曝光图后，指定独立核实的银河系 NH。
python -m grb_project ep-fxt fit --root "$ROOT" --nh-gal "${NH_GAL_1E22:?set verified NH}" --grades-checked
python -m grb_project ep-fxt joint --root "$ROOT"
```

1. `reduce` 从 Level 1 跑 `fxtchain`，重新生成六份仪器事件，记录环境。检查 `reduce/field_100s.csv` 中残余高背景、`regions.png` 和 DS9 原图中的条带、邻源与坏像元。每一组 `modules` 保持原 SHA，`exclude_met` 填需要剔除的 `[[start, stop], ...]`，单位为该文件 **TIME 秒**，不是触发后秒；无剔除才用空数组。`background_masks` 可填六份共用的 `[[RA_deg, Dec_deg, radius_arcsec], ...]`，只支持完全位于背景环内且互不相交的圆。发现需其他几何、源中心挖孔或复杂污染时不要批准。确认后逐项将 `approved` 改为 `true`。
2. `spectra` 剔除区间后检查 GTI，同一筛选文件用于源/背景 PI 谱、Grade、曝光和响应；不对谱做 ENG 截断。一次 `fxtexpogen` 生成两图，检查无暗角图 `VIGNAPP=F`，使用 `extend=0 psfcor=1`。检查每个模块的 `grade.png`、源区 PSF、曝光、BACKSCAL、响应与 `tasks.log`，不能仅凭计数率判定无堆积。必要时从新工作目录重算。
3. `fit` 用三组、每组 A+B，模块相对常数固定为 1。共用宿主吸收和 Γ，固定银河系 NH（单位 10²² cm⁻²）和红移。未扣背景的泊松谱附背景后 `cstat` 使用 W 统计；最少 1 个源计数分组不是低偏差保证，需对背景稀疏性及分组作敏感性检查。`cflux` 分别在吸收项外、内重参数化，冻结幂律 norm 以测量吸收后、去吸收的 0.5–10 keV 通量（erg cm⁻² s⁻¹）；检查两次最优统计量。再把各谱归一化约束为同一幂律衰减在各自 GTI 上的时间均值，以六谱计数似然估计 α，而非对低计数净通量取对数。假设同一期响应在各 GTI 内适用、无谱演化。`fit/fit.json` 记录 W、自由度、输入哈希和 ΔW=1 单参数剖面区间，**不是贝叶斯后验**。区间失败为 `null`，不能当成检出或上限，需另做专门的上限分析。
4. `joint` 读取两个实际结果输出 `joint/joint.json` 和 `joint/joint.png`，不以 GCN 反标通量。β=Γ−1 来自时间模型；闭合关系只列理论预测，不自动宣告喷流折断。可在首次调用时加 `--afterglow-samples external.csv`，列名 `Ekin_iso_erg,theta_deg`，每行是一对等权外部后验样本；保持两列相关性，假设独立于瞬时辐射。仅使用全程 Eiso 推导效率和双边束流修正能量，没有外部样本则省略。

**验证范围**：归档六事件文件与真实 GBM 三时段低采样回归已验证。自动测试用合成 OGIP 文件和替身接口验证 PyXspec 编排，不替代真实标定与六谱拟合验收。

参照：[FXT Users Guide v2.0](https://epfxt.ihep.ac.cn/docs/fxtsoft/v2.0/index.html) §5、§7、附录 B；[XSPEC 低计数](https://heasarc.gsfc.nasa.gov/docs/software/xspec/manual/node395.html)、[cflux](https://heasarc.gsfc.nasa.gov/docs/software/xspec/manual/XSmodelCflux.html)；[GCN 38124](https://gcn.nasa.gov/circulars/38124)、[38167](https://gcn.nasa.gov/circulars/38167)；[Dimple et al.](https://arxiv.org/abs/2507.15940)。
