# 3MLprogram (`grb_project`)

Fermi GBM + LAT 伽马射线暴瞬时辐射能谱拟合、BTI 坏时间排除脉冲切分，以及 MeV–GeV 发射区空间共址性（$q \equiv R_{\mathrm{GeV}}/R_{\mathrm{MeV}}$）联合分析代码库。

**GRB 241105A：** 新增可选的 `python -m grb_project ep-fxt --help`，从 EP-FXT 双模块清洗、三期联合谱拟合到 GBM 瞬时谱后验的跨时段诊断。见 [操作与质控说明](docs/ep_fxt.md)。不改变默认 GBM / GBM+LAT 流程。

## 核心模块布局

- `grb_project/`（主工作流）：
  - `pipeline.py` / `project.py` / `bayesian_fit.py` / `modelbuild.py` / `gbm_core.py` / `lat_processing.py` / `separate_spectr.py`：基于 `3ML + dynesty` 的贝叶斯嵌套采样（含后验 `FBB/fBB` 统计与 $\nu F_\nu$ 残差绘图 `nufnu_model_resid.py`）。
  - `special_bursts.py` / `special_bursts.yaml` / `bti_registry.yaml`：官方 Bad Time Interval (BTI) 登记与分析分段自动剔除。
  - `pulse_slicing.py`：脉冲峰谷自动剪切工作流（支持 `bti_registry.yaml` 预过滤、严格边界隔离与单脉冲峰值分割）。
- `grb_project/cospatial/`（MeV–GeV 空间共址性专题子包）：
  - `theory.py`：因果时延简并、自洽窄束薄壳 `Model G1` / `Model G2_collimated`、`Breit–Wheeler` 积分及统一 `Lithwick–Sari` 标度求解器。
  - `bayesian.py`：严格共享 $\Gamma$ 联合贝叶斯边缘化、先验平台诊断与似然比界。
  - `fullsample.py`：Fermi `FT1/GBM_TRIGTIME` 同步对齐、非检出安全 MVT、DCF 时延、同窗 `LAT PHA+RSP` 拟合与真实 `SAMPLES` 传播（`N=265 -> 262`）。
  - `real_rsp_joint.py`：真实 `OGIP RSP * EXPOSURE` 前向折叠泊松似然、`9` 例 `BB+z+LAT` 联合检验及 `GRB 240905B` 2-bin 检验。
  - `runner.py`：统一 CLI 分发入口。
- `docs/cospatial_study/`：研究报告、物理推理、审查整改对照表、`worksec` 全样本实证 CSV 与核心诊断图（`fig1`–`fig8`）。

## 安装与数据目录

在已激活的科学环境中，从仓库根目录执行 `python -m pip install -e '.[science,test]'`。
仓库名为 `3MLprogram`，安装后的 Python 包名为 `grb_project`。可用
`python -c "import grb_project; print(grb_project.__file__)"` 确认没有导入其他副本。
`GRB_DATA_DIR`、`GRB_CATALOG_XLS`、`GRB_RESULT_ROOT` 分别指定 GBM 数据、目录表和结果位置。

## 常用命令行入口

```bash
# 运行标准单暴（支持模型筛选、采样超时拆分与交叉定标开关）
python -m grb_project --grbs bn240905186 --analysis-mode gbm+lat \
  --models band comp band+bb --model-timeout-s 300 --effective-area-correction

# 默认 auto 优先 HTTPS，失败回退 FTPS；指定 https 则只使用 HTTPS
python -m grb_project download-gbm --bnname bn230812790 --protocol https
python -m grb_project --check-env

# 运行 BTI 安全脉冲峰谷自动切分
python -m grb_project slice-pulses bn230812790 bn180720598

# 运行 MeV-GeV 空间共址性理论 / 贝叶斯 / 实测全样本任务
python -m grb_project cospatial --task theory --out-dir ./cospatial_outputs
python -m grb_project cospatial --task bayesian --out-dir ./cospatial_outputs
```

## 测试运行

```bash
# 在仓库根目录运行；避免把以数字开头的仓库目录当作 Python 包导入
python -m pytest -q --confcutdir=tests tests
```
