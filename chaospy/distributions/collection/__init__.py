"""Collection of distributions."""

from .alpha import Alpha
from .anglit import Anglit
from .beta import Beta, ArcSinus, PowerLaw, Wigner, PERT
from .binomial import Binomial
from .bradford import Bradford
from .burr import Burr
from .cauchy import Cauchy
from .chi import Chi, Maxwell, Rayleigh
from .chi_squared import ChiSquared
from .discrete_uniform import DiscreteUniform
from .double_gamma import DoubleGamma
from .double_weibull import DoubleWeibull
from .exponential_power import ExponentialPower
from .exponential_weibull import ExponentialWeibull
from .f import F
from .fatigue_life import FatigueLife
from .fisk import Fisk
from .folded_cauchy import FoldedCauchy
from .folded_normal import FoldedNormal
from .frechet import Frechet
from .gamma import Gamma, Exponential
from .generalized_exponential import GeneralizedExponential
from .generalized_extreme import GeneralizedExtreme
from .generalized_gamma import GeneralizedGamma
from .generalized_half_logistic import GeneralizedHalfLogistic
from .gompertz import Gompertz
from .hyperbolic_secant import HyperbolicSecant
from .inverse_gamma import InverseGamma
from .kumaraswamy import Kumaraswamy
from .laplace import Laplace
from .levy import Levy
from .log_gamma import LogGamma
from .log_laplace import LogLaplace
from .log_normal import LogNormal, Gilbrat
from .log_uniform import LogUniform
from .log_weibull import LogWeibull
from .logistic import Logistic
from .mielke import Mielke
from .mv_log_normal import MvLogNormal
from .mv_normal import MvNormal
from .mv_student_t import MvStudentT
from .nakagami import Nakagami
from .normal import Normal
from .pareto1 import Pareto1
from .pareto2 import Pareto2
from .power_log_normal import PowerLogNormal
from .power_normal import PowerNormal
from .reciprocal import Reciprocal
from .student_t import StudentT
from .triangle import Triangle
from .trunc_exponential import TruncExponential
from .trunc_normal import TruncNormal
from .tukey_lambda import TukeyLambda
from .uniform import Uniform
from .wald import Wald
from .weibull import Weibull
from .wrapped_cauchy import WrappedCauchy
