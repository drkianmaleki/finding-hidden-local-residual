"""Model zoo (D10): the diagnostic pipeline consumes only (X, residuals),
so agnosticism is demonstrated by swapping the model that produces them.

All models return TRAINING residuals, as everywhere in this study. Notes per
family:
  gbm1  - depth-1 GBM (the reference model): structurally additive, cannot
          represent the region indicator x interaction; the archetypal
          oversmoother the method targets.
  xgb   - regularized XGBoost, depth 4: CAN localize the region mean but
          cannot learn the hidden +/- factor (independent of X); may absorb
          part of it pointwise via overfitting - the diagnostics columns
          measure how much evidence survives.
  rf    - random forest: bagged deep trees, mild pointwise overfitting.
  ridge - linear: cannot fit the sin term in the base function; tests that
          smooth MISFIT (variance inflation, unimodal) does not trigger the
          structure alarm.
"""

from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge
import config as C

try:
    from xgboost import XGBRegressor
    HAVE_XGB = True
except ImportError:
    HAVE_XGB = False


def fit_residuals(name, X, y, seed):
    if name == "gbm1":
        m = GradientBoostingRegressor(random_state=seed, **C.GBM1)
    elif name == "xgb":
        if not HAVE_XGB:
            raise ImportError("xgboost is required: pip install xgboost")
        m = XGBRegressor(random_state=seed, **C.XGB)
    elif name == "rf":
        m = RandomForestRegressor(random_state=seed, **C.RF)
    elif name == "ridge":
        m = Ridge(**C.RIDGE)
    else:
        raise ValueError(name)
    m.fit(X, y)
    return y - m.predict(X)
