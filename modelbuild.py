# ==========================
# 模型定义
# ==========================
from astromodels import (
    Band as _AstroBand,
    DoubleSmoothlyBrokenPowerlaw as _Astro2SBPL,
    Blackbody as _AstroBlackbody,
    Cutoff_powerlaw as _AstroCPL,
    Function1D,
    FunctionMeta,
    Log_uniform_prior,
    Model,
    NonDissipativePhotosphere as _AstroNDP,
    PointSource,
    Powerlaw,
    Uniform_prior,
)
import astropy.units as astropy_units
import os
import numpy as np
from scipy.integrate import quad
from threeML import *

GBM_ENERGY_BOUNDS_KEV = (8.0, 3.0e4)
GBM_LAT_ENERGY_BOUNDS_KEV = (8.0, 1.0e8)
# 热成分温度的独立先验边界（keV）。
#
# 注意不要把它与探测器能段边界混为一谈：能段下界（8 keV）是仪器响应的
# 边界，温度下界是黑体谱形的参数边界，两者物理含义不同。此前直接借用了
# 能段下界，实测有 6 行 kT 贴在该 8 keV 上，属被边界截断。
#
# 下界取 2 keV：kT = 2 keV 的黑体峰值在 2.82*kT ≈ 5.6 keV，已落到 8 keV
# 能段下界之下，再软就只剩瑞利-金斯尾，与 Band 低能斜率完全退化。
# 上限设为 1 MeV：对应黑体能量谱峰值 E_peak ≈ 2.82 kT，即约 2.8 MeV，
# 仍处在 GBM 能段内；温度不是探测器能段边界，显式收窄可减少高温退化尾部。
THERMAL_TEMPERATURE_MIN_KEV = 2.0
THERMAL_TEMPERATURE_MAX_KEV = float(os.environ.get("GRB_THERMAL_MAX_KEV", "1.0e3"))

# Informative Band shape priors used for the Band and Band+BB comparison.
BAND_ALPHA_PRIOR_MU = -1.0
BAND_ALPHA_PRIOR_SIGMA = 0.5
BAND_BETA_PRIOR_MU = -2.0
BAND_BETA_PRIOR_SIGMA = 0.5
BAND_SHAPE_PRIOR_KIND = os.environ.get("GRB_BAND_SHAPE_PRIOR", "gaussian").strip().lower()

# Literature-informed ranges for nonthermal shape parameters.
# CPL cutoff: Yu et al. 2019 (arXiv:1905.02340), Burgess et al. 2020
# (arXiv:2002.06408), and Ahlgren et al. 2019 (arXiv:1906.01318) use
# E_c = 1-10^4 keV; the latter two also use 10-10^4 keV.
CPL_CUTOFF_PRIOR_BOUNDS_KEV = (10.0, 1.0e4)
# NDP characteristic energy: Burgess et al. 2020 (arXiv:2003.06223) uses
# logU(0.1, 500) keV for the non-dissipative photosphere.
NDP_EC_PRIOR_BOUNDS_KEV = (0.1, 500.0)
# 2SBPL peak energy: Ravasio et al. 2018/2019 find E_peak ~ 0.5-6 MeV
# in GRB 160625B and a population centered at hundreds of keV.
DOUBLE_BREAK_PEAK_PRIOR_BOUNDS_KEV = (100.0, 1.0e4)
# Power-law photon index: common GRB priors are bounded to [-5, 1],
# with a weakly informative center near -2.
PL_INDEX_PRIOR_BOUNDS = (-5.0, 1.0)
PL_INDEX_PRIOR_MU = -2.0
PL_INDEX_PRIOR_SIGMA = 1.0
# Band peak energy used in Band-containing models (relaxed from 100 keV
# to 10 keV so soft bursts and decay phases are not pinned at the lower bound;
# expanded up to 1e4 keV when LAT joint data is active).
BAND_PEAK_PRIOR_MIN_KEV = float(os.environ.get("GRB_BAND_PEAK_MIN_KEV", "10.0"))
BAND_PEAK_PRIOR_MAX_KEV = float(os.environ.get("GRB_BAND_PEAK_MAX_KEV", "5.0e3"))
BAND_PEAK_LAT_MAX_KEV = float(os.environ.get("GRB_BAND_PEAK_LAT_MAX_KEV", "1.0e4"))
BAND_PEAK_PRIOR_BOUNDS_KEV = (BAND_PEAK_PRIOR_MIN_KEV, BAND_PEAK_PRIOR_MAX_KEV)


def _band_peak_bounds_for_mode(analysis_mode):
    if "lat" in str(analysis_mode or "").lower():
        return (
            BAND_PEAK_PRIOR_MIN_KEV,
            max(BAND_PEAK_PRIOR_MAX_KEV, BAND_PEAK_LAT_MAX_KEV),
        )
    return BAND_PEAK_PRIOR_BOUNDS_KEV

# The normalizations of Band/CPL/PL are already differential fluxes at their
# fixed 100 keV pivot.  BB and NDP use a different native normalization, so in
# the new analysis they are reparameterized to the same quantity.  The switch
# keeps historical result directories reproducible.
REFERENCE_ENERGY_KEV = 100.0
REFERENCE_FLUX_PRIOR_LOWER = 1.0e-8
REFERENCE_FLUX_PRIOR_UPPER = 1.0e1
REFERENCE_FLUX_PRIOR_ENABLED = os.environ.get("GRB_REFERENCE_FLUX_PRIOR", "0") == "1"


def _set_reference_flux_prior(parameter):
    if REFERENCE_FLUX_PRIOR_ENABLED:
        parameter.min_value = REFERENCE_FLUX_PRIOR_LOWER
        parameter.max_value = REFERENCE_FLUX_PRIOR_UPPER
        parameter.prior = Log_uniform_prior(
            lower_bound=REFERENCE_FLUX_PRIOR_LOWER,
            upper_bound=REFERENCE_FLUX_PRIOR_UPPER,
        )


def _set_official_band_shape_priors(alpha, beta):
    if REFERENCE_FLUX_PRIOR_ENABLED:
        # Default is the informative truncated-Gaussian prior.  The controlled
        # comparison can select the historical uniform prior with
        # GRB_BAND_SHAPE_PRIOR=uniform while keeping every other setting fixed.
        if BAND_SHAPE_PRIOR_KIND == "uniform":
            if alpha is not None:
                alpha.min_value, alpha.max_value = -1.5, 1.0
                alpha.prior = Uniform_prior(lower_bound=-1.5, upper_bound=1.0)
            if beta is not None:
                beta.min_value, beta.max_value = -5.0, -1.6
                beta.prior = Uniform_prior(lower_bound=-5.0, upper_bound=-1.6)
        else:
            # Informative truncated-Gaussian shape priors.  The disjoint
            # supports still guarantee alpha > beta.
            if alpha is not None:
                alpha.min_value, alpha.max_value = -1.5, 1.0
                alpha.prior = Truncated_gaussian(
                    lower_bound=-1.5,
                    upper_bound=1.0,
                    mu=BAND_ALPHA_PRIOR_MU,
                    sigma=BAND_ALPHA_PRIOR_SIGMA,
                )
            if beta is not None:
                beta.min_value, beta.max_value = -5.0, -1.6
                beta.prior = Truncated_gaussian(
                    lower_bound=-5.0,
                    upper_bound=-1.6,
                    mu=BAND_BETA_PRIOR_MU,
                    sigma=BAND_BETA_PRIOR_SIGMA,
                )

class Blackbody(_AstroBlackbody):
    __doc__ = _AstroBlackbody.__doc__

    def _set_units(self, x_unit, y_unit):
        return _AstroBlackbody._set_units(self, x_unit, y_unit)

    def evaluate(self, x, K, kT):
        if not REFERENCE_FLUX_PRIOR_ENABLED:
            return super().evaluate(x, K, kT)
        if isinstance(x, astropy_units.Quantity):
            x_value = x.value
            kT_value = kT.value
            K_value = K.value
            unit = self.y_unit
        else:
            x_value = x
            kT_value = kT
            K_value = K
            unit = 1.0
        shape = super().evaluate(x_value, 1.0, kT_value)
        pivot_shape = super().evaluate(REFERENCE_ENERGY_KEV, 1.0, kT_value)
        return K_value * shape / pivot_shape * unit


class Band(_AstroBand):
    __doc__ = _AstroBand.__doc__

    def _set_units(self, x_unit, y_unit):
        return _AstroBand._set_units(self, x_unit, y_unit)

    def evaluate(self, x, K, alpha, xp, beta, piv):
        if not REFERENCE_FLUX_PRIOR_ENABLED:
            return super().evaluate(x, K, alpha, xp, beta, piv)
        scalar_input = np.ndim(x) == 0
        if isinstance(x, astropy_units.Quantity):
            x, alpha, xp, beta, piv, K = x.value, alpha.value, xp.value, beta.value, piv.value, K.value
            unit = self.y_unit
        else:
            unit = 1.0
        x_eval = np.asarray(x, dtype=float) if scalar_input else x
        shape = super().evaluate(x_eval, 1.0, alpha, xp, beta, piv)
        pivot_shape = super().evaluate(np.asarray([REFERENCE_ENERGY_KEV]), 1.0, alpha, xp, beta, piv)[0]
        out = K * shape / pivot_shape * unit
        return out[0] if scalar_input else out


class Cutoff_powerlaw(_AstroCPL):
    __doc__ = _AstroCPL.__doc__

    def _set_units(self, x_unit, y_unit):
        return _AstroCPL._set_units(self, x_unit, y_unit)

    def evaluate(self, x, K, piv, index, xc):
        if not REFERENCE_FLUX_PRIOR_ENABLED:
            return super().evaluate(x, K, piv, index, xc)
        scalar_input = np.ndim(x) == 0
        if isinstance(x, astropy_units.Quantity):
            x, K, piv, index, xc = x.value, K.value, piv.value, index.value, xc.value
            unit = self.y_unit
        else:
            unit = 1.0
        x_eval = np.asarray(x, dtype=float) if scalar_input else x
        shape = super().evaluate(x_eval, 1.0, piv, index, xc)
        pivot_shape = super().evaluate(np.asarray([REFERENCE_ENERGY_KEV]), 1.0, piv, index, xc)[0]
        out = K * shape / pivot_shape * unit
        return out[0] if scalar_input else out


class NonDissipativePhotosphere(_AstroNDP):
    __doc__ = _AstroNDP.__doc__

    def _set_units(self, x_unit, y_unit):
        return _AstroNDP._set_units(self, x_unit, y_unit)

    def evaluate(self, x, K, ec, piv):
        if not REFERENCE_FLUX_PRIOR_ENABLED:
            return super().evaluate(x, K, ec, piv)
        if isinstance(x, astropy_units.Quantity):
            x_value = x.value
            ec_value = ec.value
            piv_value = piv.value
            K_value = K.value
            unit = self.y_unit
        else:
            x_value = x
            ec_value = ec
            piv_value = piv
            K_value = K
            unit = 1.0
        scalar_input = np.ndim(x_value) == 0
        x_eval = np.asarray(x_value, dtype=float) if scalar_input else x_value
        shape = super().evaluate(x_eval, 1.0, ec_value, piv_value)
        pivot_shape = super().evaluate(np.asarray([REFERENCE_ENERGY_KEV]), 1.0, ec_value, piv_value)[0]
        out = K_value * shape / pivot_shape * unit
        return out[0] if scalar_input else out


class DoubleSmoothlyBrokenPowerlaw(_Astro2SBPL):
    __doc__ = _Astro2SBPL.__doc__

    def _set_units(self, x_unit, y_unit):
        return _Astro2SBPL._set_units(self, x_unit, y_unit)

    def evaluate(self, x, K, alpha1, xb, n1, alpha2, xp, n2, beta, piv):
        if not REFERENCE_FLUX_PRIOR_ENABLED:
            return super().evaluate(x, K, alpha1, xb, n1, alpha2, xp, n2, beta, piv)
        if isinstance(x, astropy_units.Quantity):
            x_value, unit = x.value, self.y_unit
            values = [p.value if isinstance(p, astropy_units.Quantity) else p
                      for p in (alpha1, xb, n1, alpha2, xp, n2, beta, piv)]
            K_value = K.value
        else:
            x_value, unit = x, 1.0
            values = [alpha1, xb, n1, alpha2, xp, n2, beta, piv]
            K_value = K
        scalar_input = np.ndim(x_value) == 0
        x_eval = np.asarray(x_value, dtype=float) if scalar_input else x_value
        shape = super().evaluate(x_eval, 1.0, *values)
        pivot_shape = super().evaluate(np.asarray([REFERENCE_ENERGY_KEV]), 1.0, *values)[0]
        out = K_value * shape / pivot_shape * unit
        return out[0] if scalar_input else out


def _energy_bounds_for_mode(analysis_mode):
    if "lat" in str(analysis_mode or "").lower():
        return GBM_LAT_ENERGY_BOUNDS_KEV
    return GBM_ENERGY_BOUNDS_KEV


def _thermal_bounds_for_mode(analysis_mode):
    """黑体/多色黑体的温度边界：两种模式一律封顶在 GBM 波段上限。

    热成分的温度只能由 GBM 波段的谱形约束——LAT（>100 MeV）对 kT 没有
    任何约束力。若让 kT 跟着 gbm+lat 的能量边界放宽到 1e8 keV，多出的
    3.4 个数量级全是与 Band/Comp 连续谱退化的平坦似然区；dynesty 的嵌套
    采样没有迭代上限（跑到 dlogz 才停），在这种退化区里效率会塌掉。
    实测 band+bb 曾因此在单个 bin 上满核空转 3.5 小时仍未收敛，而同暴
    同 bin 的 band 只要 2 分钟。

    温度边界与探测器边界分开设置：当前默认 kT 为 2–1000 keV，
    具体动机见温度常量处的注释。
    """
    return (THERMAL_TEMPERATURE_MIN_KEV, THERMAL_TEMPERATURE_MAX_KEV)


def _set_energy_prior(parameter, bounds):
    lower = float(bounds[0])
    upper = float(bounds[1])
    current_value = getattr(parameter, "value", None)
    if current_value is not None:
        if current_value < lower:
            parameter.value = lower
        elif current_value > upper:
            parameter.value = upper
    parameter.min_value = lower
    parameter.max_value = upper
    parameter.prior = Log_uniform_prior(lower_bound=lower, upper_bound=upper)


def _set_pl_index_prior(parameter):
    lower, upper = PL_INDEX_PRIOR_BOUNDS
    parameter.min_value = lower
    parameter.max_value = upper
    parameter.prior = Truncated_gaussian(
        lower_bound=lower,
        upper_bound=upper,
        mu=PL_INDEX_PRIOR_MU,
        sigma=PL_INDEX_PRIOR_SIGMA,
    )


class MultiColorBlackBody(Function1D, metaclass=FunctionMeta):
    r"""
    description :
        A multi-color blackbody (mBB) model assuming a power-law distribution 
        of thermal luminosities with temperature. 
        Based on Hou et al. (2018) for GRB prompt emission.

    latex : $ N(E)=\frac{8.0525(m+1)K}{[ ( \frac{T_{max}}{T_{min}} )^{m+1}-1 ]} ( \frac{kT_{min}}{\text{keV}} )^{-2} I(E) $

    parameters :
        K :
            desc : Normalization (related to total luminosity L_mBB)
            initial value : 1.0
            is_normalization : True
            transformation : log10
            min : 1e-30
            max : 1e5
        kT_min :
            desc : Minimum temperature
            initial value : 5.0
            min : 0.1
            max : 100.0
            unit : keV
        kT_max :
            desc : Maximum temperature
            initial value : 50.0
            min : 1.0
            max : 500.0
            unit : keV
        m :
            desc : Power law index of the temperature distribution
            initial value : -0.5
            min : -5.0
            max : 1.9  # Physical constraint: m < 2
    """

    def _set_units(self, x_unit, y_unit):
        # Temperatures have the same units as x (typically keV)
        self.kT_min.unit = x_unit
        self.kT_max.unit = x_unit

        # m is dimensionless
        self.m.unit = astropy_units.dimensionless_unscaled

        # Normalization unit
        self.K.unit = y_unit

    def evaluate(self, x, K, kT_min, kT_max, m):
        # Handle units if present
        if isinstance(x, astropy_units.Quantity):
            x_ = x.value
            K_ = K.value
            kT_min_ = kT_min.value
            kT_max_ = kT_max.value
            m_ = m.value
            unit_ = self.y_unit
        else:
            x_, K_, kT_min_, kT_max_, m_ = x, K, kT_min, kT_max, m
            unit_ = 1.0

        # Constants from the paper
        const = 8.0525
        
        # Pre-factor calculation
        # [ (Tmax/Tmin)^(m+1) - 1 ]
        # m = -1 时分子 (m+1) 与分母 ratio_term 同时为 0，直接相除得到 nan。
        # m 的先验是 Uniform_prior(-2.5, 1)，采样器必然会走到这一点，因此这里
        # 取解析极限：(m+1) / [ R^(m+1) - 1 ] -> 1 / ln(R)，R = kT_max/kT_min。
        # 其余情形的表达式与取值保持不变。
        ratio_ = kT_max_ / kT_min_
        exponent_ = m_ + 1.0
        if abs(exponent_) < 1e-8:
            slope_term = 1.0 / np.log(ratio_)
        else:
            slope_term = exponent_ / (np.power(ratio_, exponent_) - 1.0)

        prefactor = (const * slope_term) / np.power(kT_min_, 2)

        # Define the integrand for I(E)
        # x_int = E / kT
        def integrand(x_int, m_val):
            # Avoid overflow in exp
            if x_int > 700:
                return 0.0
            return np.power(x_int, 2.0 - m_val) / (np.exp(x_int) - 1.0)

        # Vectorized integration for I(E)
        def compute_I(energy):
            lower = energy / kT_max_
            upper = energy / kT_min_
            
            # Numerical integration of equation (5)
            res, _ = quad(integrand, lower, upper, args=(m_,))
            
            return np.power(energy / kT_min_, m_ - 1.0) * res

        # Apply to all energy values
        if isinstance(x_, np.ndarray):
            i_e = np.array([compute_I(e) for e in x_])
        else:
            i_e = compute_I(x_)

        shape = prefactor * i_e
        if REFERENCE_FLUX_PRIOR_ENABLED:
            pivot_shape = prefactor * compute_I(REFERENCE_ENERGY_KEV)
            return K_ * shape / pivot_shape * unit_
        return K_ * shape * unit_


def build_model(mstr, parameters=None, analysis_mode="gbm"):
    """
    支持单模型或双模型组合：
    例：
        'band'
        'comp'
        'blackbody'
        'band+blackbody'
        'comp+pl'

    能量量纲参数的先验和硬边界按实际拟合模式设置：
        GBM: 8-30000 keV
        GBM+LAT: 8-1e8 keV
    """
    energy_bounds = _energy_bounds_for_mode(analysis_mode)
    thermal_bounds = _thermal_bounds_for_mode(analysis_mode)
    band_peak_bounds = _band_peak_bounds_for_mode(analysis_mode)
    # def make_one(mstr):
    if mstr == "band":
        m = Band(piv=1E2)
        parameters = [1E-4,-1.0,500.0,-2.0]
        # Keep the Band-only comparison on exactly the same Band prior as
        # band+bb: truncated Gaussians for alpha/beta and xp log-U(10, 5000/10000) keV.
        m.K.prior = Log_uniform_prior(lower_bound=parameters[0]*1E-3, upper_bound=1E1)
        m.alpha.prior = Truncated_gaussian(
            lower_bound=-1.5,
            upper_bound=1.0,
            mu=BAND_ALPHA_PRIOR_MU,
            sigma=BAND_ALPHA_PRIOR_SIGMA,
        )
        m.beta.prior = Truncated_gaussian(
            lower_bound=-5.0,
            upper_bound=-1.6,
            mu=BAND_BETA_PRIOR_MU,
            sigma=BAND_BETA_PRIOR_SIGMA,
        )

        m.K, m.alpha, m.xp, m.beta = parameters[0], parameters[1], parameters[2], parameters[3]
        m.K.min_value, m.K.max_value = 1e-7, 1e1
        m.alpha.min_value, m.alpha.max_value = -1.5, 1.0
        m.beta.min_value, m.beta.max_value = -5.0, -1.6
        _set_energy_prior(m.xp, band_peak_bounds)

    elif mstr == "band_wide":
        # 与 "band" 同一个 Band 函数，只放宽 alpha/beta 的先验和硬边界。
        #
        # 起因：GRB260616A 的 beta 落在 -1.600044 +- 0.0013，GRB260708A 落在
        # -4.999788 +- 0.0144，GRB260411B 落在 -4.995800 +- 0.0727——正好是上面
        # "band" 分支里写死的 [-5, -1.6] 两端，误差还小到 1e-3 量级。那不是数据
        # 给出的值，是被边界截断的值。GRB260616A 的 Flux 因此虚高约 40 倍
        # (beta=-1.6 时 nuFnu 高能端不回落，8 keV-100 GeV 的积分被外推撑大)。
        #
        # 新边界的取法：
        #   beta 下限 -10  —— 与本文件 SBPL 分支 (m.beta.min_value = -10) 一致，
        #                     不另造一个数；
        #   beta 上限 -1.2 —— 只放到 -1.5 的话 GRB260616A 极可能直接重新顶在
        #                     -1.5 上，等于没测出东西；-1.2 留出真实余量，且该暴
        #                     alpha≈-0.34，beta<alpha 仍然成立。
        #   alpha [-2, 2]  —— 顺带修掉原 "band" 分支的一处不一致：那里
        #                     alpha.prior 上界是 1.0 而 alpha.max_value 是 2.0，
        #                     贝叶斯拟合下生效的是先验，所以 2.0 从来没起过作用。
        #                     这里先验与硬边界写成同一组值。
        #
        # xp 不动：它走 _set_energy_prior，gbm+lat 下已经是 8 keV-1e8 keV，
        # GRB260708A 的 11.6 MeV、GRB260411B 的 17.3 MeV 是没被约束住而不是被截断，
        # 收紧或放宽 xp 都不是这里要回答的问题。
        m = Band(piv=1E2)
        parameters = [1E-4, -1.0, 500.0, -2.0]
        m.K.prior = Log_uniform_prior(lower_bound=parameters[0]*1E-3, upper_bound=1E1)
        m.alpha.prior = Uniform_prior(lower_bound=-2.0, upper_bound=2.0)
        m.beta.prior = Uniform_prior(lower_bound=-10.0, upper_bound=-1.2)

        m.K, m.alpha, m.xp, m.beta = parameters[0], parameters[1], parameters[2], parameters[3]
        m.alpha.min_value, m.alpha.max_value = -2.0, 2.0
        m.beta.min_value, m.beta.max_value = -10.0, -1.2
        _set_energy_prior(m.xp, band_peak_bounds)

    elif mstr == "comp":
        m = Cutoff_powerlaw(piv=1E2)
        parameters = [1E-4, -2.0, 10.0]
        m.K.prior = Log_uniform_prior(lower_bound=1E-9, upper_bound=1E3)
        m.index.prior = Uniform_prior(lower_bound=-2.5, upper_bound=0.0)
        m.K, m.index, m.xc = parameters[0], parameters[1], parameters[2]
        # 设置参数边界以避免采样问题
        m.index.min_value, m.index.max_value = -2.5, 0.0
        m.K.min_value, m.K.max_value = 1e-12, 1e6
        _set_energy_prior(m.xc, CPL_CUTOFF_PRIOR_BOUNDS_KEV)

    elif mstr == "blackbody" or mstr == 'bb':
        
        m = Blackbody()
        parameters = [1E-4, 30.0]
        m.K.prior = Log_uniform_prior(lower_bound=1e-10, upper_bound=1e3)
        # 设置参数边界
        m.K, m.kT = parameters[0], parameters[1]
        m.K.min_value, m.K.max_value = 1e-12, 1e3
        _set_energy_prior(m.kT, thermal_bounds)

    elif mstr == 'NDP':
        m = NonDissipativePhotosphere(piv=1E2)
        parameters = [1E-4, 200.0]
        m.K.prior = Log_uniform_prior(lower_bound=1E-9, upper_bound=1E1)
        m.K, m.ec = parameters[0], parameters[1]
        _set_energy_prior(m.ec, NDP_EC_PRIOR_BOUNDS_KEV)

    elif mstr == "pl":
        m = Powerlaw(piv=1E2)             #Powerlaw()
        parameters = [1E-4, -2.0]
        # m.piv.free = True
        m.K.prior = Log_uniform_prior(lower_bound=1E-7, upper_bound=1)
        # m.piv.prior = Uniform_prior(lower_bound=1, upper_bound=1e6)
        m.index.prior = Uniform_prior(lower_bound=-5.0, upper_bound=0.0)
        m.K,  m.index = parameters[:2]
        m.K.min_value, m.K.max_value = 1e-8, 1e4
        # m.piv.min_value, m.piv.max_value = 1.0, 1e6

    elif mstr == "SBPL":
        m = SmoothlyBrokenPowerLaw()
        parameters = [1E-4, -1.0, 500.0, -2.0, 0.5]  # 新增一个参数控制“平滑度”或“转折锐度”
        m.K.prior = Log_uniform_prior(lower_bound=parameters[0]*1E-3, upper_bound=parameters[0]*1E3)
        m.beta.prior = Truncated_gaussian(lower_bound=-5.0, upper_bound=-1.6, mu=parameters[3], sigma=0.5)
        m.alpha.prior = Truncated_gaussian(lower_bound=-1.5, upper_bound=3.0, mu=parameters[1], sigma=0.5)
        # 初始化参数值
        m.K, m.alpha, m.break_energy, m.beta, m.break_scale = (
            parameters[0],
            parameters[1],
            parameters[2],
            parameters[3],
            parameters[4],
        )
        m.alpha.min_value, m.alpha.max_value = -2, 5.0
        m.beta.min_value, m.beta.max_value = -10, -1.5
        _set_energy_prior(m.break_energy, energy_bounds)

    elif mstr == "band+bb":
        parameters = [1E-3, -1.0, 500.0, -2.0,# Band: K, alpha, xp, beta，piv
                      1E-4, 30.0]                 # BB: K_bb(keV), T_bb(keV)
        # m.K, m.alpha, m.xp, m.beta = parameters[0], parameters[1], parameters[2], parameters[3]
        # m.K_bb, m.T_bb = parameters[4], parameters[5]

        band = Band(piv=1E2)
        bb = Blackbody()

        # band.piv.free = True
        band.K.prior = Log_uniform_prior(lower_bound=1e-7, upper_bound=1E1)
        # Informative truncated-Gaussian shape priors; disjoint supports
        # guarantee alpha > beta.
        band.alpha.prior = Truncated_gaussian(
            lower_bound=-1.5,
            upper_bound=1.0,
            mu=BAND_ALPHA_PRIOR_MU,
            sigma=BAND_ALPHA_PRIOR_SIGMA,
        )
        band.beta.prior = Truncated_gaussian(
            lower_bound=-5.0,
            upper_bound=-1.6,
            mu=BAND_BETA_PRIOR_MU,
            sigma=BAND_BETA_PRIOR_SIGMA,
        )
        # band.piv.prior = Uniform_prior(lower_bound=1, upper_bound=1e8)
        # 必须显式设 min/max：给参数赋 .prior 不会同步更新取值边界，
        # 新先验放宽后（beta 到 -5、K 到 1e-7）若不设，采样器会撞
        # astromodels 的 SettingOutOfBounds。
        band.K.min_value, band.K.max_value = 1e-7, 1E1
        band.alpha.min_value, band.alpha.max_value = -1.5, 1.0
        band.beta.min_value, band.beta.max_value = -5.0, -1.6
        
        # band.piv.min_value, band.piv.max_value = 1.0, 1e6
        band.K, band.alpha, band.xp, band.beta  = parameters[0], parameters[1], parameters[2], parameters[3]
        # Narrow the Band Epeak prior for Band+BB.
        _set_energy_prior(band.xp, band_peak_bounds)
        

        # Blackbody部分参数设置
        bb.K.prior = Log_uniform_prior(lower_bound=1e-10, upper_bound=1)
        bb.K, bb.kT = parameters[4], parameters[5]
        _set_energy_prior(bb.kT, thermal_bounds)
        bb.K.min_value, bb.K.max_value = 1e-10, 1
        
        m = band + bb

    elif mstr == "band+bb_betaWide":
        # Q2 先验敏感性：beta 由 U(-5,-1.6) 放宽为 U(-10,-1.2)，其余与 band+bb 完全一致。
        parameters = [1E-3, -1.0, 500.0, -2.0, 1E-4, 30.0]
        band = Band(piv=1E2)
        bb = Blackbody()
        band.K.prior = Log_uniform_prior(lower_bound=1e-7, upper_bound=1E1)
        band.alpha.prior = Uniform_prior(lower_bound=-2.0, upper_bound=2.0)
        band.beta.prior = Uniform_prior(lower_bound=-10.0, upper_bound=-1.2)
        band.K.min_value, band.K.max_value = 1e-7, 1E1
        band.alpha.min_value, band.alpha.max_value = -2.0, 2.0
        band.beta.min_value, band.beta.max_value = -10.0, -1.2
        band.K, band.alpha, band.xp, band.beta = parameters[0], parameters[1], parameters[2], parameters[3]
        _set_energy_prior(band.xp, band_peak_bounds)
        bb.K.prior = Log_uniform_prior(lower_bound=1e-10, upper_bound=1)
        bb.K, bb.kT = parameters[4], parameters[5]
        _set_energy_prior(bb.kT, thermal_bounds)
        bb.K.min_value, bb.K.max_value = 1e-10, 1
        m = band + bb

    elif mstr == "band+bb_betaOld":
        # Q2 先验敏感性：复现旧版信息性截断高斯 beta ~ Truncated_gaussian(mu=-2, sigma=0.5)。
        parameters = [1E-3, -1.0, 500.0, -2.0, 1E-4, 30.0]
        band = Band(piv=1E2)
        bb = Blackbody()
        band.K.prior = Log_uniform_prior(lower_bound=1e-7, upper_bound=1E1)
        band.alpha.prior = Uniform_prior(lower_bound=-2.0, upper_bound=2.0)
        band.beta.prior = Truncated_gaussian(lower_bound=-5.0, upper_bound=-1.6, mu=-2.0, sigma=0.5)
        band.K.min_value, band.K.max_value = 1e-7, 1E1
        band.alpha.min_value, band.alpha.max_value = -2.0, 2.0
        band.beta.min_value, band.beta.max_value = -5.0, -1.6
        band.K, band.alpha, band.xp, band.beta = parameters[0], parameters[1], parameters[2], parameters[3]
        _set_energy_prior(band.xp, band_peak_bounds)
        bb.K.prior = Log_uniform_prior(lower_bound=1e-10, upper_bound=1)
        bb.K, bb.kT = parameters[4], parameters[5]
        _set_energy_prior(bb.kT, thermal_bounds)
        bb.K.min_value, bb.K.max_value = 1e-10, 1
        m = band + bb

    elif mstr == "band+bb_ktWide":
        # Q2 先验敏感性：黑体温度先验由 log-uniform(2, 4e4) 放宽为 log-uniform(2, 1e6)。
        parameters = [1E-3, -1.0, 500.0, -2.0, 1E-4, 30.0]
        band = Band(piv=1E2)
        bb = Blackbody()
        band.K.prior = Log_uniform_prior(lower_bound=1e-7, upper_bound=1E1)
        band.alpha.prior = Uniform_prior(lower_bound=-2.0, upper_bound=2.0)
        band.beta.prior = Uniform_prior(lower_bound=-5.0, upper_bound=-1.6)
        band.K.min_value, band.K.max_value = 1e-7, 1E1
        band.alpha.min_value, band.alpha.max_value = -2.0, 2.0
        band.beta.min_value, band.beta.max_value = -5.0, -1.6
        band.K, band.alpha, band.xp, band.beta = parameters[0], parameters[1], parameters[2], parameters[3]
        _set_energy_prior(band.xp, band_peak_bounds)
        bb.K.prior = Log_uniform_prior(lower_bound=1e-10, upper_bound=1)
        bb.K, bb.kT = parameters[4], parameters[5]
        bb.kT.min_value, bb.kT.max_value = 2.0, 1e6
        bb.kT.prior = Log_uniform_prior(lower_bound=2.0, upper_bound=1e6)
        bb.K.min_value, bb.K.max_value = 1e-10, 1
        m = band + bb

    elif mstr == "band+bb_kOld":
        # Q2 先验敏感性：黑体归一化下界复现旧版 log-uniform(1e-7, 1)。
        parameters = [1E-3, -1.0, 500.0, -2.0, 1E-4, 30.0]
        band = Band(piv=1E2)
        bb = Blackbody()
        band.K.prior = Log_uniform_prior(lower_bound=1e-7, upper_bound=1E1)
        band.alpha.prior = Uniform_prior(lower_bound=-2.0, upper_bound=2.0)
        band.beta.prior = Uniform_prior(lower_bound=-5.0, upper_bound=-1.6)
        band.K.min_value, band.K.max_value = 1e-7, 1E1
        band.alpha.min_value, band.alpha.max_value = -2.0, 2.0
        band.beta.min_value, band.beta.max_value = -5.0, -1.6
        band.K, band.alpha, band.xp, band.beta = parameters[0], parameters[1], parameters[2], parameters[3]
        _set_energy_prior(band.xp, band_peak_bounds)
        bb.K.prior = Log_uniform_prior(lower_bound=1e-7, upper_bound=1)
        bb.K, bb.kT = parameters[4], parameters[5]
        _set_energy_prior(bb.kT, thermal_bounds)
        bb.K.min_value, bb.K.max_value = 1e-7, 1
        m = band + bb

    elif mstr == "band+bb_alphaOld":
        # Q2 先验敏感性：alpha 由 U(-2, 2) 收紧为 U(-1.5, 1.0)。
        parameters = [1E-3, -1.0, 500.0, -2.0, 1E-4, 30.0]
        band = Band(piv=1E2)
        bb = Blackbody()
        band.K.prior = Log_uniform_prior(lower_bound=1e-7, upper_bound=1E1)
        band.alpha.prior = Uniform_prior(lower_bound=-1.5, upper_bound=1.0)
        band.beta.prior = Uniform_prior(lower_bound=-5.0, upper_bound=-1.6)
        band.K.min_value, band.K.max_value = 1e-7, 1E1
        band.alpha.min_value, band.alpha.max_value = -1.5, 1.0
        band.beta.min_value, band.beta.max_value = -5.0, -1.6
        band.K, band.alpha, band.xp, band.beta = parameters[0], parameters[1], parameters[2], parameters[3]
        _set_energy_prior(band.xp, band_peak_bounds)
        bb.K.prior = Log_uniform_prior(lower_bound=1e-10, upper_bound=1)
        bb.K, bb.kT = parameters[4], parameters[5]
        _set_energy_prior(bb.kT, thermal_bounds)
        bb.K.min_value, bb.K.max_value = 1e-10, 1
        m = band + bb

    elif mstr == 'mbb':
        m = MultiColorBlackBody()
        parameters = [1E-6, 8, 100 ,0.0]             # MBB: K_mbb, kmin, kmax, m
        m.K.prior = Log_uniform_prior(lower_bound=1e-10, upper_bound=1e3)
        m.m.prior = Uniform_prior(lower_bound=-2.5, upper_bound=1)
        m.K, m.kT_min, m.kT_max, m.m = parameters[0], parameters[1], parameters[2], parameters[3]
        _set_energy_prior(m.kT_min, thermal_bounds)
        _set_energy_prior(m.kT_max, thermal_bounds)

    elif mstr == 'band+mbb':
        band = Band(piv=1E2)
        mbb = MultiColorBlackBody()

        parameters = [1E-5, -1.0, 1000.0, -2.0,  # Band: K, alpha, xp, beta
                      1E-6, 8, 200 ,0.0]             # MBB: K_mbb, kmin, kmax, m

        band.K.prior = Log_uniform_prior(lower_bound=1e-10, upper_bound=1e3)
        band.alpha.prior = Uniform_prior(lower_bound=parameters[1]-0.5, upper_bound=parameters[1]+2)
        band.beta.prior =  Uniform_prior(lower_bound=parameters[3]-2, upper_bound=parameters[3]+0.4)
        # band.piv.prior = Uniform_prior(lower_bound=1, upper_bound=1e8)
        band.K.min_value, band.K.max_value = 1e-50, 1e3
        band.alpha.min_value, band.alpha.max_value = -1.5, 3.0
        band.beta.min_value, band.beta.max_value = -5, -1.6
        
        # band.piv.min_value, band.piv.max_value = 1.0, 1e6
        band.K, band.alpha, band.xp, band.beta  = parameters[0], parameters[1], parameters[2], parameters[3]
        _set_energy_prior(band.xp, band_peak_bounds)

        mbb.K.prior = Log_uniform_prior(lower_bound=1e-10, upper_bound=1e3)
        mbb.m.prior = Uniform_prior(lower_bound=-2.5, upper_bound=1)
        mbb.K, mbb.kT_min, mbb.kT_max, mbb.m = parameters[4], parameters[5], parameters[6], parameters[7]
        _set_energy_prior(mbb.kT_min, thermal_bounds)
        _set_energy_prior(mbb.kT_max, thermal_bounds)

        m = band + mbb


    elif mstr == "mbb+pl":
        mbb = MultiColorBlackBody()
        pl = Powerlaw(piv=1E2)
        parameters = [1E-6, 8, 500, 0.0, 1e-4, -2.0]
        mbb.K.prior = Log_uniform_prior(lower_bound=1e-10, upper_bound=1e3)
        mbb.m.prior = Uniform_prior(lower_bound=-2.5, upper_bound=1)
        mbb.K, mbb.kT_min, mbb.kT_max, mbb.m = (
            parameters[0],
            parameters[1],
            parameters[2],
            parameters[3],
        )
        _set_energy_prior(mbb.kT_min, thermal_bounds)
        _set_energy_prior(mbb.kT_max, thermal_bounds)
        pl.K.prior = Log_uniform_prior(lower_bound=1e-8, upper_bound=1e1)
        _set_pl_index_prior(pl.index)
        pl.K.min_value, pl.K.max_value = 1e-8, 1e1
        pl.index.min_value, pl.index.max_value = PL_INDEX_PRIOR_BOUNDS
        pl.K, pl.index = parameters[4], parameters[5]
        m = mbb + pl

    elif mstr == "band+pl":
        # 组合模型：Band + Powerlaw
        band = Band(piv=1e2)
        pl = Powerlaw(piv=1e2)
        parameters = [1E-2,-1.0,500.0,-2.0, 1e-4, -2.0]
        # m.piv_1 = 1E2
        # m.piv_1.free = True
        band.K.prior = Log_uniform_prior(lower_bound=1e-7, upper_bound=1e3)
        band.alpha.prior = Uniform_prior(lower_bound=parameters[1]-0.5, upper_bound=parameters[1]+2)
        band.beta.prior =  Uniform_prior(lower_bound=parameters[3]-2, upper_bound=parameters[3]+0.4)
        # band.piv.prior = Uniform_prior(lower_bound=1, upper_bound=1e8)
        band.K.min_value, band.K.max_value = 1e-50, 1e3
        band.alpha.min_value, band.alpha.max_value = -1.5, 3.0
        band.beta.min_value, band.beta.max_value = -5, -1.6

        pl.K.prior = Log_uniform_prior(lower_bound=1e-8, upper_bound=1e1)
        _set_pl_index_prior(pl.index)

        pl.K.min_value,pl.K.max_value = 1e-8 ,1e1
        pl.index.min_value, pl.index.max_value = PL_INDEX_PRIOR_BOUNDS
        band.K, band.alpha, band.xp, band.beta, pl.K, pl.index = parameters[:6]
        _set_energy_prior(band.xp, band_peak_bounds)
        m = band + pl

        
    elif mstr == "comp+bb":
        # 组合模型：Cutoff_powerlaw + Blackbody
        comp = Cutoff_powerlaw(piv=1E2)
        bb = Blackbody()
        parameters = [1E-4, -2.0, 10.0, 1E-3, 30.0]
        # Cutoff_powerlaw部分参数设置
        comp.K.prior = Log_uniform_prior(lower_bound=1E-9, upper_bound=1E3)
        comp.index.prior = Uniform_prior(lower_bound=-2.5, upper_bound=0.0)
        comp.K.min_value, comp.K.max_value = 1e-12, 1e6
        comp.index.min_value, comp.index.max_value = -2.5, 0.0
        comp.K, comp.index, comp.xc = parameters[0], parameters[1], parameters[2]
        _set_energy_prior(comp.xc, CPL_CUTOFF_PRIOR_BOUNDS_KEV)

        # Blackbody部分参数设置
        bb.K.prior = Log_uniform_prior(lower_bound=1e-10, upper_bound=1)
        bb.K, bb.kT = parameters[3], parameters[4]
        bb.K.min_value, bb.K.max_value = 1e-10, 1
        _set_energy_prior(bb.kT, thermal_bounds)
        
        m = comp + bb
    elif mstr == "comp+pl":
        # 组合模型：Cutoff_powerlaw + Powerlaw
        m = Cutoff_powerlaw(piv=1E2)+Powerlaw(piv=1E2)
        # 根据贝叶斯结果调整初始参数值和先验设置
        parameters = [1E-4,  -1.0, 100.0 ,1E-4, -2.0]

        # m.piv_1.free = True
        m.K_1.prior = Log_uniform_prior(lower_bound=1e-7, upper_bound=1e1)
        # m.piv_1.prior = Uniform_prior(lower_bound=1, upper_bound=1e6)
        m.index_1.prior = Uniform_prior(lower_bound=parameters[1]-0.5, upper_bound=parameters[1]+0.5)
        m.K_2.prior = Log_uniform_prior(lower_bound=1e-8, upper_bound=1e1)
        _set_pl_index_prior(m.index_2)
 

        # 参数边界设置
        m.K_1.min_value, m.K_1.max_value = 1e-8, 1e1
        # m.piv_1.min_value, m.piv_1.max_value = 1, 1E6
        m.K_2.min_value, m.K_2.max_value = 1e-8, 1e1
        m.index_2.min_value, m.index_2.max_value = PL_INDEX_PRIOR_BOUNDS


        m.K_1,  m.index_1, m.xc_1, m.K_2, m.index_2  = parameters[:5]
        m.index_1.min_value, m.index_1.max_value = -1.5, -0.5
        _set_energy_prior(m.xc_1, CPL_CUTOFF_PRIOR_BOUNDS_KEV)

    elif mstr == "pl+bb":
        # 组合模型：Powerlaw + Blackbody
        m = Blackbody()+Powerlaw(piv=1E2)
        parameter_values = [1E-4, 30.0, 1E-4, -2.0]
        parameters = parameter_values
        m.K_1.prior = Log_uniform_prior(lower_bound=1E-9, upper_bound=1E1)
        # if GRBname == '140402A':
        #     m.K_1.prior = Log_uniform_prior(lower_bound=parameters[0]*1E-5, upper_bound=parameters[0]*1E5)   ## Only for 140402A BB+PL

        m.K_2.prior = Log_uniform_prior(lower_bound=1E-9, upper_bound=1E1)
        _set_pl_index_prior(m.index_2)

        m.K_1,m.kT_1,m.K_2,m.index_2 = parameters[0], parameters[1], parameters[2], parameters[3]
        _set_energy_prior(m.kT_1, thermal_bounds)

    elif mstr == "comp+bb+pl":
        # 组合模型：Cutoff_powerlaw + Blackbody + Powerlaw
        # 先验完全沿用单成分与既有复合模型的口径：
        #   CPL: K logU(1e-9,1e3)、index U(-2.5,0)、xc logU(10,1e4) keV（comp+bb 同款）
        #   BB : K logU(1e-10,1)、kT logU(2,1000) keV（thermal_bounds，comp+bb 同款）
        #   PL : K logU(1e-8,1e1)、index TruncGauss(-5,1; mu=-2, sigma=1)（comp+pl 的 index_2 同款）
        comp = Cutoff_powerlaw(piv=1E2)
        bb = Blackbody()
        pl = Powerlaw(piv=1E2)
        parameters = [1E-4, -2.0, 10.0,      # CPL: K, index, xc
                      1E-3, 30.0,            # BB : K, kT
                      1E-4, -2.0]            # PL : K, index
        comp.K.prior = Log_uniform_prior(lower_bound=1E-9, upper_bound=1E3)
        comp.index.prior = Uniform_prior(lower_bound=-2.5, upper_bound=0.0)
        comp.K.min_value, comp.K.max_value = 1e-12, 1e6
        comp.index.min_value, comp.index.max_value = -2.5, 0.0
        comp.K, comp.index, comp.xc = parameters[0], parameters[1], parameters[2]
        _set_energy_prior(comp.xc, CPL_CUTOFF_PRIOR_BOUNDS_KEV)

        bb.K.prior = Log_uniform_prior(lower_bound=1e-10, upper_bound=1)
        bb.K, bb.kT = parameters[3], parameters[4]
        bb.K.min_value, bb.K.max_value = 1e-10, 1
        _set_energy_prior(bb.kT, thermal_bounds)

        pl.K.prior = Log_uniform_prior(lower_bound=1e-8, upper_bound=1e1)
        _set_pl_index_prior(pl.index)
        pl.K.min_value, pl.K.max_value = 1e-8, 1e1
        pl.index.min_value, pl.index.max_value = PL_INDEX_PRIOR_BOUNDS
        pl.K, pl.index = parameters[5], parameters[6]

        m = comp + bb + pl

    elif mstr == "band+bb+pl":
        band = Band(piv=1E2)
        bb = Blackbody()
        pl = Powerlaw(piv=1E2)
        parameters = [1E-5, -1.0, 1000.0, -2.0,  # Band: K, alpha, xp, beta
                      1E-6, 30.0,              # BB: K_bb(keV), T_bb(keV)
                      1E-4, -2.0]               # PL: K_pl, index
        band.K.prior = Log_uniform_prior(lower_bound=1e-10, upper_bound=1e3)
        band.alpha.prior = Truncated_gaussian(lower_bound=parameters[1]-0.5, upper_bound=parameters[1]+0.5, mu=-1, sigma=0.5)
        band.beta.prior =  Uniform_prior(lower_bound=parameters[3]-2, upper_bound=parameters[3]+0.4)       
        band.K.min_value, band.K.max_value = 1e-10, 1e3
        band.alpha.min_value, band.alpha.max_value = -1.5, 0.0
        band.beta.min_value, band.beta.max_value = -5, -1.6
        band.K,band.alpha,band.xp,band.beta = parameters[:4]
        _set_energy_prior(band.xp, band_peak_bounds)

        bb.K.prior = Log_uniform_prior(lower_bound=1e-9, upper_bound=1e1)
        bb.K, bb.kT = parameters[4], parameters[5]
        bb.K.min_value, bb.K.max_value = 1e-9, 1e1
        _set_energy_prior(bb.kT, thermal_bounds)


        pl.K.prior = Log_uniform_prior(lower_bound=1e-10, upper_bound=1e3)
        pl.index.prior =  Truncated_gaussian(lower_bound=parameters[7]-0.5, upper_bound=parameters[7]+0.5, mu=-2, sigma=0.5)           
        pl.K.min_value, pl.K.max_value = 1e-10, 1e3
        pl.index.min_value, pl.index.max_value = (-2.5, -1.5)
        pl.K, pl.index = parameters[6], parameters[7]
        m = band + bb + pl


    elif mstr == "band+gauss":
        band = Band(piv=1E2)
        gauss = Gaussian()
        parameters = [1E-5, -1.0, 1000.0, -2.0, 1 , 1E4, 200.0]
        band.K.prior = Log_uniform_prior(lower_bound=1e-7, upper_bound=1)
        band.alpha.prior = Uniform_prior(lower_bound=parameters[1]-0.5, upper_bound=parameters[1]+1)
        band.beta.prior =  Uniform_prior(lower_bound=parameters[3]-2, upper_bound=parameters[3]+0.4)           
        band.K.min_value, band.K.max_value = 1e-10, 1e3
        band.alpha.min_value, band.alpha.max_value = -1.5, 0.0
        band.beta.min_value, band.beta.max_value = -5, -1.6
        band.K,band.alpha,band.xp,band.beta = parameters[:4]
        _set_energy_prior(band.xp, band_peak_bounds)
        gauss.F.prior = Log_uniform_prior(lower_bound=1e-8, upper_bound=1)
        # gauss.F.min_value, gauss.F.max_value = 1e-10, 1e4
        gauss.F,gauss.mu, gauss.sigma = parameters[4], parameters[5], parameters[6]
        _set_energy_prior(gauss.mu, energy_bounds)
        _set_energy_prior(gauss.sigma, energy_bounds)
        m = band + gauss
    # elif mstr == "band+bb+pl":
    # elif mstr == "csbpl":
    #     csbpl = CSBPL()
    #     csbpl.K.value = 1e-2
    #     csbpl.E_b.value = 300          # keV
    #     csbpl.alpha.value = -0.5
    #     csbpl.beta.value = 2.0
    #     csbpl.gamma.value = -2.3
    

    elif mstr in ("2SBPL", "2SBPL_syn"):
        # Doubly smoothly broken power law (Ravasio et al. 2018, A&A 613, A16).
        # alpha1 applies below the cooling break xb, alpha2 between xb and the
        # nuFnu peak xp, and beta above xp. The two curvature parameters n1 and
        # n2 stay fixed at their defaults, as in the reference implementation.
        m = DoubleSmoothlyBrokenPowerlaw(piv=1E2)
        synchrotron = (mstr == "2SBPL_syn")

        m.K.prior = Log_uniform_prior(lower_bound=1E-7, upper_bound=1E1)
        m.K.value = 1E-2
        m.K.min_value, m.K.max_value = 1e-12, 1e3

        # xb is the cooling break and is expected well below the peak; keeping
        # its prior below the xp prior avoids the label-swapping degeneracy that
        # arises if both breaks may occupy the same range.
        _set_energy_prior(m.xp, DOUBLE_BREAK_PEAK_PRIOR_BOUNDS_KEV)
        m.xp.value = 300.0
        xb_upper = min(1.0e3, float(energy_bounds[1]))
        m.xb.min_value, m.xb.max_value = float(energy_bounds[0]), xb_upper
        m.xb.prior = Log_uniform_prior(
            lower_bound=float(energy_bounds[0]), upper_bound=xb_upper
        )
        m.xb.value = 100.0

        m.beta.prior = Uniform_prior(lower_bound=-5.0, upper_bound=-1.6)
        m.beta.min_value, m.beta.max_value = -5.0, -1.6
        m.beta.value = -2.5

        if synchrotron:
            # fast-cooling synchrotron: alpha1 = -2/3 below the cooling break,
            # alpha2 = -3/2 above it. Both held fixed, leaving four free
            # parameters (K, xb, xp, beta), the same number as Band.
            m.alpha1.value = -2.0 / 3.0
            m.alpha2.value = -1.5
            m.alpha1.fix = True
            m.alpha2.fix = True
        else:
            m.alpha1.prior = Uniform_prior(lower_bound=-1.5, upper_bound=1.0)
            m.alpha1.min_value, m.alpha1.max_value = -1.5, 1.0
            m.alpha1.value = -2.0 / 3.0
            m.alpha2.prior = Uniform_prior(lower_bound=-3.0, upper_bound=-0.5)
            m.alpha2.min_value, m.alpha2.max_value = -3.0, -0.5
            m.alpha2.value = -1.5

    else:
        raise ValueError(f"未知模型类型: {mstr}")
    # return m

    # parts = model_str.split("+")
    # if len(parts) > 1:
    #     # 处理组合模型
    #     combined = make_one(parts[0])
    #     for sub in parts[1:]:
    #         combined = combined + make_one(sub)
    #     m = combined
    # else:
    #     # 处理单一模型
    #     m = make_one(model_str)

    if REFERENCE_FLUX_PRIOR_ENABLED:
        # Every additive component uses the same physical normalization:
        # N_E(100 keV), with the fixed pivot already used by Band/CPL/PL.
        # Custom BB/NDP/mBB/2SBPL classes above convert their native shape to
        # this normalization in evaluate().
        for name, parameter in getattr(m, "free_parameters", {}).items():
            if name == "K" or name.startswith("K_"):
                _set_reference_flux_prior(parameter)
            if mstr.startswith("band") and (name == "alpha" or name.startswith("alpha_")):
                _set_official_band_shape_priors(parameter, None)
            if mstr.startswith("band") and (name == "beta" or name.startswith("beta_")):
                _set_official_band_shape_priors(None, parameter)

    # print(f'加载模型: {str(m)}')

    # source = PointSource(f"GRB{name}", ra, dec, spectral_shape=m)   
    return m

# from astromodels import Function1D, FunctionMeta, Parameter
# import numpy as np

# class CSBPL(Function1D, metaclass=FunctionMeta):
#     def _set_units(self, x_unit, y_unit):
#         self.x_unit = x_unit
#         self.y_unit = y_unit

#     # 正确写法：value 放第一位，不用 default=
#     pl_index = Parameter(-2.0, min_value=-10, max_value=10, delta=0.1)
#     pl_K     = Parameter(1e-2, min_value=1e-10, max_value=1e10, delta=1e-3)
#     bb_T     = Parameter(30.0, min_value=0.1, max_value=1000, delta=1.0)
#     bb_K     = Parameter(1e-2, min_value=1e-10, max_value=1e10, delta=1e-3)
#     norm1    = Parameter(1.0,  min_value=0,     max_value=1e10, delta=0.1)
#     norm2    = Parameter(1.0,  min_value=0,     max_value=1e10, delta=0.1)

#     def evaluate(self, x, pl_index, pl_K, bb_T, bb_K, norm1, norm2):
#         f1 = pl_K * (x ** pl_index)
#         bb = bb_K * x**3 / (np.exp(x / bb_T) - 1.0)
#         return norm1 * f1 + norm2 * bb

#     def _fix_units(self, x, y):
#         return x * self.x_unit, y * self.y_unit
