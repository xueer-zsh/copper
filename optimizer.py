import numpy as np
import torch

class NSGAIIOptimizer:
    def __init__(self, model=None, target_thickness=None, pop_size=50, generations=10):
        self.model = model
        self.target = target_thickness
        self.pop_size = pop_size
        self.generations = generations
        self.current_bounds = [2.0, 5.0]
        self.time_bounds = [10.0, 40.0]

    def initialize_population(self):
        current = np.random.uniform(*self.current_bounds, self.pop_size)
        time = np.random.uniform(*self.time_bounds, self.pop_size)
        return np.column_stack([current, time])

    def optimize(self, static_feats, seq_feats):
        """Evaluate a random population and return simple best candidates.

        Logic:
        - If self.model is provided and can be called with a candidate, attempt to use it to predict via-thickness.
        - Otherwise fall back to a Faraday surrogate: thickness ≈ current * time * 0.02394 * efficiency (efficiency=0.5).
        - Objectives: minimize absolute thickness error and minimize time.
        - Returns a dict with three representative choices:
            'precision' -> candidate that minimizes thickness error
            'efficiency' -> candidate that minimizes time
            'balance' -> candidate that minimizes a simple combination (error + time/100)
        """
        pops = self.initialize_population()
        pop_size = pops.shape[0]

        errors = np.zeros(pop_size, dtype=float)
        times = pops[:, 1].copy()

        # target thickness to compare against
        target = self.target if self.target is not None else None

        for i, (cur, t) in enumerate(pops):
            pred_thick = None
            # try to use provided model as an evaluator if possible
            if self.model is not None:
                try:
                    # prefer a dedicated helper if available
                    if hasattr(self.model, 'predict_thickness'):
                        pred_thick = float(self.model.predict_thickness(static_feats, cur, t))
                    else:
                        # attempt to call model with concatenated input: static + [cur, t]
                        self.model.eval()
                        with torch.no_grad():
                            s = static_feats
                            # convert static_feats to tensor batch (1, N)
                            if isinstance(s, np.ndarray):
                                s_t = torch.tensor(s, dtype=torch.float32).unsqueeze(0)
                            elif isinstance(s, torch.Tensor):
                                if s.dim() == 1:
                                    s_t = s.unsqueeze(0).float()
                                else:
                                    s_t = s.float()
                            else:
                                # unknown type, try to coerce
                                s_t = torch.tensor(np.asarray(s), dtype=torch.float32).unsqueeze(0)

                            # try candidate-aware forward: concat cur/time to static
                            try:
                                ct = torch.tensor([[cur, t]], dtype=torch.float32)
                                inp = torch.cat([s_t, ct], dim=1)
                                out = self.model(inp)
                            except Exception:
                                # fall back to calling model(s_t) (model may be static->preds)
                                out = self.model(s_t)

                            # interpret model output heuristically
                            if isinstance(out, (tuple, list)):
                                # prefer an output where via thickness is present (3rd value in our SimpleDMRI_Former)
                                if len(out) >= 3:
                                    pred_thick = float(out[2].squeeze().cpu().numpy())
                                else:
                                    # take first tensor as scalar prediction
                                    try:
                                        pred_thick = float(out[0].squeeze().cpu().numpy())
                                    except Exception:
                                        pred_thick = None
                            else:
                                try:
                                    pred_thick = float(out.squeeze().cpu().numpy())
                                except Exception:
                                    pred_thick = None
                except Exception:
                    pred_thick = None

            # fallback surrogate (Faraday approximation) if model didn't provide a thickness
            if pred_thick is None:
                efficiency = 0.5
                pred_thick = cur * t * efficiency * 0.02394

            if target is None:
                # if no explicit target provided, compute error relative to model baseline via-thickness
                if self.model is not None:
                    # try to get baseline via prediction
                    try:
                        with torch.no_grad():
                            s = static_feats
                            if isinstance(s, np.ndarray):
                                s_t = torch.tensor(s, dtype=torch.float32).unsqueeze(0)
                            else:
                                s_t = s.unsqueeze(0)
                            out = self.model(s_t)
                            if isinstance(out, (tuple, list)) and len(out) >= 3:
                                target_val = float(out[2].squeeze().cpu().numpy())
                            else:
                                target_val = pred_thick
                    except Exception:
                        target_val = pred_thick
                else:
                    target_val = pred_thick
            else:
                target_val = target

            errors[i] = float(abs(pred_thick - target_val))

        # objectives: (error, time) -- smaller is better
        objs = np.column_stack([errors, times])

        # choose representatives
        idx_precision = int(np.argmin(errors))
        idx_efficiency = int(np.argmin(times))
        # simple balance objective: normalize and sum
        norm_err = (errors - errors.min()) / (errors.ptp() + 1e-9)
        norm_time = (times - times.min()) / (times.ptp() + 1e-9)
        balance_score = norm_err + norm_time
        idx_balance = int(np.argmin(balance_score))

        best_prec = tuple(list(pops[idx_precision]) + [float(errors[idx_precision])])
        best_eff = tuple(list(pops[idx_efficiency]) + [float(errors[idx_efficiency])])
        best_bal = tuple(list(pops[idx_balance]) + [float(errors[idx_balance])])

        return {
            'precision': best_prec,
            'efficiency': best_eff,
            'balance': best_bal,
            'population': pops,
            'objectives': objs
        }
