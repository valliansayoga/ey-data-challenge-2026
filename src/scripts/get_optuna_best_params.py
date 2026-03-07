import optuna


def get_best_params(study_name, storage):
    study = optuna.load_study(study_name=study_name, storage=storage)
    return study.best_params