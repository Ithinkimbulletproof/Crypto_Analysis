import optuna


class EarlyStopCallback:
    def __init__(self, patience: int, improvement_threshold: float):
        self.patience = patience
        self.improvement_threshold = improvement_threshold
        self.best_value = None
        self.no_improvement_count = 0

    def __call__(self, study: optuna.Study, trial: optuna.trial.FrozenTrial):
        if trial.state != optuna.trial.TrialState.COMPLETE:
            return

        current_best = study.best_value
        if self.best_value is None:
            self.best_value = current_best
            return

        improvement = self.best_value - current_best
        if improvement < self.improvement_threshold:
            self.no_improvement_count += 1
        else:
            self.no_improvement_count = 0
            self.best_value = current_best

        if self.no_improvement_count >= self.patience:
            print(
                f"❗️ Прекращение оптимизации: улучшение менее {self.improvement_threshold} "
                f"за последние {self.patience} итераций."
            )
            study.stop()
