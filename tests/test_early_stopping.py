import torch

from karhu.addon_stopping import EarlyStopping


def _run(losses, patience, delta):
    model = torch.nn.Linear(1, 1)
    stopper = EarlyStopping(patience=patience, delta=delta)
    for epoch, loss in enumerate(losses):
        with torch.no_grad():
            model.weight.fill_(float(epoch))
        stopper(loss, model, epoch=epoch)
        if stopper.early_stop:
            break
    return model, stopper


def test_restores_best_weights():
    model, stopper = _run([1.0, 0.5, 0.6, 0.7], patience=2, delta=0.0)
    assert stopper.early_stop
    assert stopper.best_model_epoch == 1
    stopper.load_best_model(model)
    assert model.weight.item() == 1.0


def test_improvement_within_delta_counts_as_no_improvement():
    _, stopper = _run([1.0, 0.5, 0.495, 0.494], patience=2, delta=0.01)
    assert stopper.early_stop
    assert stopper.best_score == 0.5
    assert stopper.best_model_epoch == 1


def test_worse_within_delta_does_not_replace_best():
    _, stopper = _run([0.5, 0.505], patience=5, delta=0.01)
    assert stopper.best_score == 0.5
    assert stopper.counter == 1


def test_first_epoch_recorded_as_best():
    _, stopper = _run([0.5, 0.6], patience=5, delta=0.0)
    assert stopper.best_model_epoch == 0


def test_best_weights_checkpointed_on_disk(tmp_path):
    path = str(tmp_path / "best.pt")
    model = torch.nn.Linear(1, 1)
    stopper = EarlyStopping(patience=5, checkpoint_path=path)
    for epoch, loss in enumerate([1.0, 0.5, 0.6]):
        with torch.no_grad():
            model.weight.fill_(float(epoch))
        stopper(loss, model, epoch=epoch)
    saved = torch.load(path)
    assert saved["weight"].item() == 1.0
